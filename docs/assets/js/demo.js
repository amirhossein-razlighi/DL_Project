/* In-browser used-car price demo.
 * A frozen CLIP ViT-B/32 image tower (ONNX) + two small MLP heads (ONNX) run with onnxruntime-web (WebAssembly).
 * Nothing is uploaded: the photo is decoded, resized and embedded on this device.
 * The pure functions (preprocessing, number cleaning, pipeline) are exported for the node check in demo_web/node_check. */
(function (root) {
  "use strict";

  /* ---------------------------------------------------------------- config (edit here) */
  var ORT_VERSION = "1.31.1";
  var CONFIG = {
    ORT_BASE: "https://cdn.jsdelivr.net/npm/onnxruntime-web@" + ORT_VERSION + "/dist/",
    MODEL_BASE: "https://huggingface.co/AmirHossein-razlighi/used-car-price-onnx/resolve/main/",
    LOCAL_BASE: "./assets/models/", // used with ?models=local (gitignored folder, for local testing)
    FILES: {
      encoder: "clip_b32_visual_fp16.onnx", // fp16 weights, fp32 compute (~176 MB). ?enc=w8 -> int8 weights (~89 MB, less exact)
      encoder_w8: "clip_b32_visual_w8.onnx",
      head_photo_only: "head_photo_only.onnx",
      head_my: "head_photo_mileage_year.onnx",
      meta: "meta.json"
    },
    SIZES_MB: { encoder: 176, encoder_w8: 89, head_photo_only: 1.6, head_my: 1.6 }, // fallback when no content-length
    CACHE_NAME: "car-price-onnx-v1"
  };
  var DEFAULT_META = {
    clip_mean: [0.48145466, 0.4578275, 0.40821073], clip_std: [0.26862954, 0.26130258, 0.27577711], input_size: 224,
    mape: { photo_only: 20.513, photo_mileage_year: 13.187 },
    limits: { mileage: [0, 300000], year: [2000, 2018] }
  };

  /* ---------------------------------------------------------------- preprocessing (mirrors demo/app.py + open_clip) */
  // PIL's bicubic resize (a = -0.5, antialiased when shrinking), separable, horizontal pass first, uint8 in between.
  function bicubic(x) {
    x = Math.abs(x);
    if (x < 1) return ((1.5 * x - 2.5) * x) * x + 1;
    if (x < 2) return (((-0.5 * x + 2.5) * x - 4) * x + 2);
    return 0;
  }
  function pilCoeffs(inSize, outSize) {
    var scale = inSize / outSize, fscale = Math.max(scale, 1), support = 2 * fscale;
    var ksize = Math.ceil(support) * 2 + 1;
    var bounds = new Int32Array(outSize * 2), coefs = new Float64Array(outSize * ksize);
    for (var xx = 0; xx < outSize; xx++) {
      var center = (xx + 0.5) * scale;
      var xmin = Math.max(Math.trunc(center - support + 0.5), 0);
      var xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
      var ww = 0, k = xx * ksize, x;
      for (x = 0; x < xmax; x++) { var w = bicubic((x + xmin - center + 0.5) / fscale); coefs[k + x] = w; ww += w; }
      if (ww !== 0) for (x = 0; x < xmax; x++) coefs[k + x] /= ww;
      bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
    }
    return { bounds: bounds, coefs: coefs, ksize: ksize };
  }
  function clamp8(v) { v = Math.round(v); return v < 0 ? 0 : v > 255 ? 255 : v; }
  /** rgb: Uint8Array/ClampedArray of w*h*3 -> Uint8Array nw*nh*3 */
  function resizeRGB(rgb, w, h, nw, nh) {
    if (w === nw && h === nh) return Uint8Array.from(rgb);
    var c, x, y, k, tmp = rgb, tw = w;
    if (nw !== w) {
      var ch = pilCoeffs(w, nw); tmp = new Uint8Array(nw * h * 3); tw = nw;
      for (y = 0; y < h; y++) for (x = 0; x < nw; x++) {
        var x0 = ch.bounds[x * 2], n = ch.bounds[x * 2 + 1], o = x * ch.ksize;
        for (c = 0; c < 3; c++) {
          var s = 0; for (k = 0; k < n; k++) s += ch.coefs[o + k] * rgb[(y * w + x0 + k) * 3 + c];
          tmp[(y * nw + x) * 3 + c] = clamp8(s);
        }
      }
    }
    if (nh === h) return tmp;
    var cv = pilCoeffs(h, nh), out = new Uint8Array(tw * nh * 3);
    for (y = 0; y < nh; y++) {
      var y0 = cv.bounds[y * 2], m = cv.bounds[y * 2 + 1], oo = y * cv.ksize;
      for (x = 0; x < tw; x++) for (c = 0; c < 3; c++) {
        var t = 0; for (k = 0; k < m; k++) t += cv.coefs[oo + k] * tmp[((y0 + k) * tw + x) * 3 + c];
        out[(y * tw + x) * 3 + c] = clamp8(t);
      }
    }
    return out;
  }
  /** Pad to a centred white square (shrinking first if the long side is > 1600, like to_square_rgb). */
  function squareRGB(rgb, w, h) {
    var s = Math.max(w, h);
    if (s > 1600) {
      var nw = Math.max(1, Math.round(w * 1600 / s)), nh = Math.max(1, Math.round(h * 1600 / s));
      rgb = resizeRGB(rgb, w, h, nw, nh); w = nw; h = nh; s = Math.max(w, h);
    }
    var out = new Uint8Array(s * s * 3).fill(255), ox = Math.floor((s - w) / 2), oy = Math.floor((s - h) / 2);
    for (var y = 0; y < h; y++) out.set(rgb.subarray(y * w * 3, (y + 1) * w * 3), ((y + oy) * s + ox) * 3);
    return { data: out, size: s };
  }
  /** RGB (w*h*3 uint8) -> Float32Array [1,3,224,224] normalised with the CLIP mean/std. */
  function preprocess(rgb, w, h, meta) {
    meta = meta || DEFAULT_META;
    var sq = squareRGB(rgb, w, h), S = meta.input_size;
    var px = resizeRGB(sq.data, sq.size, sq.size, S, S), out = new Float32Array(3 * S * S);
    for (var c = 0; c < 3; c++) for (var i = 0; i < S * S; i++) out[c * S * S + i] = (px[i * 3 + c] / 255 - meta.clip_mean[c]) / meta.clip_std[c];
    return out;
  }

  /* ---------------------------------------------------------------- inputs / outputs */
  /** Optional number -> {v: number|null, note}. Blank / non-numeric -> null; out of range -> clipped (as in demo/app.py). */
  function cleanNumber(raw, lo, hi) {
    if (raw === null || raw === undefined || String(raw).trim() === "") return { v: null, note: "" };
    var v = Number(String(raw).replace(/[,\s_]/g, ""));
    if (!isFinite(v)) return { v: null, note: "ignored a non-numeric value" };
    if (v < lo) return { v: lo, note: "clipped to " + lo };
    if (v > hi) return { v: hi, note: "clipped to " + hi };
    return { v: v, note: "" };
  }
  function fmtGBP(x) {
    var step = x < 5000 ? 50 : 100;
    return "£" + (Math.round(x / step) * step).toLocaleString("en-GB");
  }
  /** One forward pass: image tensor -> embedding, then the right head. `s` = {encoder, photoOnly, my}, `ort` = runtime. */
  async function embed(ort, s, tensor) {
    var out = await s.encoder.run({ image: new ort.Tensor("float32", tensor, [1, 3, 224, 224]) });
    return out[s.encoder.outputNames[0]].data;
  }
  async function predictFromEmbedding(ort, s, z, mileage, year, meta) {
    var emb = new ort.Tensor("float32", Float32Array.from(z), [1, 512]), name, res;
    if (mileage !== null && year !== null) {
      name = "photo_mileage_year";
      var my = new ort.Tensor("float32", Float32Array.from([Math.log1p(mileage), year]), [1, 2]);
      res = await s.my.run({ emb: emb, my: my });
      res = res[s.my.outputNames[0]].data[0];
    } else {
      name = "photo_only";
      res = await s.photoOnly.run({ emb: emb });
      res = res[s.photoOnly.outputNames[0]].data[0];
    }
    var price = Math.exp(res), mape = meta.mape[name];
    return { model: name, price: price, mape: mape, lo: price * (1 - mape / 100), hi: price * (1 + mape / 100) };
  }

  var api = { CONFIG: CONFIG, DEFAULT_META: DEFAULT_META, resizeRGB: resizeRGB, squareRGB: squareRGB, preprocess: preprocess,
    cleanNumber: cleanNumber, fmtGBP: fmtGBP, embed: embed, predictFromEmbedding: predictFromEmbedding };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document === "undefined") return;
  root.CarDemo = api;

  /* ================================================================ browser UI */
  var $ = function (id) { return document.getElementById(id); };
  var params = new URLSearchParams(location.search);
  var local = params.get("models") === "local";
  var BASE = local ? CONFIG.LOCAL_BASE : CONFIG.MODEL_BASE;
  var encKey = params.get("enc") === "w8" ? "encoder_w8" : "encoder";
  var state = { meta: DEFAULT_META, sessions: null, loading: null, ort: null, img: null, example: null, z: null, token: 0 };

  // theme toggle (remembered when storage is available)
  (function () {
    var rootEl = document.documentElement, btn = $("theme");
    try { var saved = localStorage.getItem("theme"); if (saved) rootEl.dataset.theme = saved; } catch (e) { /* ignore */ }
    if (btn) btn.addEventListener("click", function () {
      var dark = rootEl.dataset.theme ? rootEl.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
      rootEl.dataset.theme = dark ? "light" : "dark";
      try { localStorage.setItem("theme", rootEl.dataset.theme); } catch (e) { /* ignore */ }
    });
  })();

  function loadScript(src) {
    return new Promise(function (res, rej) {
      var s = document.createElement("script"); s.src = src; s.onload = res; s.onerror = function () { rej(new Error("could not load " + src)); };
      document.head.appendChild(s);
    });
  }
  function mb(n) { return (n / 1e6).toFixed(n > 1e7 ? 0 : 1) + " MB"; }

  var cachePromise = null;
  function openCache() {
    if (local || !("caches" in window)) return Promise.resolve(null);
    if (!cachePromise) cachePromise = caches.open(CONFIG.CACHE_NAME).catch(function () { return null; });
    return cachePromise;
  }
  /** Fetch a model file as bytes (Cache Storage first). onProgress(loadedBytes, totalBytes) while downloading. */
  async function getBytes(file, sizeMB, onProgress) {
    var url = BASE + file, cache = await openCache(), hit = null;
    try { hit = cache && await cache.match(url); } catch (e) { /* ignore */ }
    if (hit) return { bytes: new Uint8Array(await hit.arrayBuffer()), cached: true };
    var resp = await fetch(url, { mode: "cors" });
    if (!resp.ok) throw new Error("download failed (" + resp.status + ") for " + file);
    var total = Number(resp.headers.get("content-length")) || sizeMB * 1e6, chunks = [], got = 0, reader = resp.body.getReader();
    for (;;) {
      var r = await reader.read();
      if (r.done) break;
      chunks.push(r.value); got += r.value.length; onProgress(got, Math.max(total, got));
    }
    var bytes = new Uint8Array(got), off = 0;
    chunks.forEach(function (c) { bytes.set(c, off); off += c.length; });
    try { if (cache) await cache.put(url, new Response(bytes, { headers: { "content-type": "application/octet-stream" } })); } catch (e) { /* quota: just not cached */ }
    return { bytes: bytes, cached: false };
  }
  async function isCached() {
    try { var c = await openCache(); return !!(c && await c.match(BASE + CONFIG.FILES[encKey])); } catch (e) { return false; }
  }

  function setProgress(frac, label) {
    $("progress").hidden = false; $("bar").style.width = Math.round(frac * 100) + "%"; $("progress-label").textContent = label;
  }
  function setStatus(msg, bad) { var el = $("status"); el.textContent = msg; el.classList.toggle("bad", !!bad); }

  function loadModels() {
    if (state.sessions) return Promise.resolve(state.sessions);
    if (state.loading) return state.loading;
    state.loading = (async function () {
      $("load-btn").hidden = true;
      setStatus("Loading the model runtime...");
      if (!root.ort) await loadScript(CONFIG.ORT_BASE + "ort.wasm.min.js");
      var ort = root.ort; state.ort = ort;
      ort.env.wasm.wasmPaths = CONFIG.ORT_BASE;
      ort.env.wasm.numThreads = Math.max(1, Math.min(4, navigator.hardwareConcurrency || 1)); // >1 only when cross-origin isolated
      var plan = [["encoder", CONFIG.FILES[encKey], CONFIG.SIZES_MB[encKey]], ["head_photo_only", CONFIG.FILES.head_photo_only, CONFIG.SIZES_MB.head_photo_only],
        ["head_my", CONFIG.FILES.head_my, CONFIG.SIZES_MB.head_my]];
      var done = 0, totalGuess = plan.reduce(function (a, p) { return a + p[2] * 1e6; }, 0), files = {}, anyDownload = false;
      try { // meta.json is optional: defaults are embedded above
        var m = await fetch(BASE + CONFIG.FILES.meta, { mode: "cors" }); if (m.ok) state.meta = Object.assign({}, DEFAULT_META, await m.json());
      } catch (e) { /* keep defaults */ }
      for (var i = 0; i < plan.length; i++) {
        var p = plan[i], base = done;
        setStatus("Downloading the model (first visit only, then it is cached in your browser)...");
        var got = await getBytes(p[1], p[2], function (l, t) { setProgress((base + l) / totalGuess, mb(base + l) + " of ~" + mb(totalGuess)); });
        if (!got.cached) anyDownload = true;
        files[p[0]] = got.bytes; done += got.bytes.length;
        // later files' sizes are small; keep the bar honest by shrinking the guess to the real size of finished files
        totalGuess = totalGuess - p[2] * 1e6 + got.bytes.length;
      }
      setProgress(1, anyDownload ? "Downloaded " + mb(done) : "Loaded from your browser cache (" + mb(done) + ")");
      setStatus("Starting the model...");
      var opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
      var s = {};
      s.encoder = await ort.InferenceSession.create(files.encoder, opts); files.encoder = null;
      s.photoOnly = await ort.InferenceSession.create(files.head_photo_only, opts);
      s.my = await ort.InferenceSession.create(files.head_my, opts);
      state.sessions = s;
      setStatus("Model ready. Everything runs on this device.");
      setTimeout(function () { $("progress").hidden = true; }, 1500);
      return s;
    })().catch(function (e) {
      state.loading = null; $("load-btn").hidden = false; $("load-btn").textContent = "Retry loading the model";
      setStatus("Could not load the model: " + (e && e.message || e), true); $("progress").hidden = true;
      throw e;
    });
    return state.loading;
  }

  /* ---- image decoding */
  async function decodeToRGB(blob) {
    var bmp = await createImageBitmap(blob), w = bmp.width, h = bmp.height, k = Math.min(1, 1600 / Math.max(w, h));
    var cw = Math.max(1, Math.round(w * k)), ch = Math.max(1, Math.round(h * k));
    var cv = document.createElement("canvas"); cv.width = cw; cv.height = ch;
    var ctx = cv.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, cw, ch); // transparent PNGs end up on white, like to_square_rgb
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bmp, 0, 0, cw, ch);
    var rgba = ctx.getImageData(0, 0, cw, ch).data, rgb = new Uint8Array(cw * ch * 3);
    for (var i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; }
    if (bmp.close) bmp.close();
    return { rgb: rgb, w: cw, h: ch };
  }

  /* ---- UI state -> prediction */
  function showPhoto(url) {
    var img = $("photo"); img.src = url; img.hidden = false; $("drop-hint").hidden = true;
  }
  function renderCam() {
    var ex = state.example;
    $("cam-box").hidden = false;
    if (ex) { $("cam-img").src = "assets/demo/" + ex.cam; $("cam-img").hidden = false; $("cam-cap").hidden = false; $("cam-none").hidden = true; }
    else { $("cam-img").hidden = true; $("cam-cap").hidden = true; $("cam-none").hidden = false; }
  }
  function renderResult(r, notes) {
    $("result").hidden = false;
    $("price").textContent = "≈ " + CarDemo.fmtGBP(r.price);
    $("range").textContent = "typical error ±" + r.mape.toFixed(0) + "%, roughly " + CarDemo.fmtGBP(r.lo) + " to " + CarDemo.fmtGBP(r.hi);
    $("model-used").textContent = r.model === "photo_only" ? "Model used: photo only (frozen CLIP ViT-B/32 + MLP)" :
      "Model used: photo + mileage + registration year (frozen CLIP ViT-B/32 + MLP)";
    var tp = $("true-price");
    if (state.example) {
      var d = (r.price - state.example.price) / state.example.price * 100;
      tp.hidden = false; tp.textContent = "True advert price: " + "\u00a3" + state.example.price.toLocaleString("en-GB") + " (the estimate is " + (d >= 0 ? "+" : "") + d.toFixed(0) + "% off)";
    } else tp.hidden = true;
    var ul = $("notes"); ul.textContent = "";
    notes.forEach(function (n) { var li = document.createElement("li"); li.textContent = n; ul.appendChild(li); });
  }

  async function refresh() {
    if (!state.img) return;
    var token = ++state.token, notes = [], lim = state.meta.limits;
    var mil = CarDemo.cleanNumber($("mileage").value, lim.mileage[0], lim.mileage[1]);
    var yr = CarDemo.cleanNumber($("year").value, lim.year[0], lim.year[1]);
    var year = yr.v === null ? null : Math.round(yr.v);
    if (mil.note) notes.push("Mileage " + mil.note + " (the model was trained on " + lim.mileage[0] + " to " + lim.mileage[1].toLocaleString("en-GB") + " miles).");
    if (yr.note) notes.push("Registration year " + yr.note + " (trained on " + lim.year[0] + " to " + lim.year[1] + ").");
    if ((mil.v === null) !== (year === null)) notes.push("Only one of mileage and registration year was given, so the photo-only model was used. Enter both for the more accurate photo + mileage + year model.");
    try {
      var s = await loadModels();
      if (token !== state.token) return;
      if (!state.z) {
        setStatus("Reading the photo...");
        await new Promise(function (r) { setTimeout(r, 30); }); // let the status paint before the (blocking) wasm run
        var t0 = performance.now();
        state.z = await CarDemo.embed(state.ort, s, CarDemo.preprocess(state.img.rgb, state.img.w, state.img.h, state.meta));
        setStatus("Done in " + ((performance.now() - t0) / 1000).toFixed(1) + " s, on your device.");
        if (token !== state.token) return;
      }
      var r = await CarDemo.predictFromEmbedding(state.ort, s, state.z, mil.v, year, state.meta);
      renderResult(r, notes);
    } catch (e) {
      setStatus("Prediction failed: " + (e && e.message || e), true);
    }
  }

  async function useBlob(blob, example) {
    try {
      setStatus("Decoding the photo...");
      var dec = await decodeToRGB(blob);
      state.img = dec; state.example = example || null; state.z = null;
      showPhoto(URL.createObjectURL(blob)); renderCam();
      document.querySelectorAll(".ex").forEach(function (b) { b.setAttribute("aria-pressed", String(!!example && b.dataset.i === String(example.i))); });
      refresh();
    } catch (e) {
      setStatus("Could not read that image. Try a JPG or PNG.", true);
    }
  }
  async function useFile(f) {
    if (!f) return;
    useBlob(f, null);
  }

  /* ---- wiring */
  $("file").addEventListener("change", function (e) { useFile(e.target.files[0]); });
  $("camera").addEventListener("change", function (e) { useFile(e.target.files[0]); });
  var drop = $("drop");
  ["dragenter", "dragover"].forEach(function (ev) { drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.add("over"); }); });
  ["dragleave", "drop"].forEach(function (ev) { drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.remove("over"); }); });
  drop.addEventListener("drop", function (e) { var f = e.dataTransfer && e.dataTransfer.files[0]; if (f) useFile(f); });
  drop.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
  drop.addEventListener("click", function (e) { if (e.target === drop || e.target.id === "photo" || e.target.closest("#drop-hint")) $("file").click(); });
  document.addEventListener("paste", function (e) {
    var it = Array.prototype.find.call((e.clipboardData && e.clipboardData.items) || [], function (i) { return i.type.indexOf("image/") === 0; });
    if (it) useFile(it.getAsFile());
  });
  var timer = null;
  ["mileage", "year"].forEach(function (id) { $(id).addEventListener("input", function () { clearTimeout(timer); timer = setTimeout(refresh, 250); }); });
  $("clear").addEventListener("click", function () { $("mileage").value = ""; $("year").value = ""; refresh(); });
  $("load-btn").addEventListener("click", function () { loadModels().catch(function () { /* shown in status */ }); });
  $("load-btn").textContent = "Load the model (" + CONFIG.SIZES_MB[encKey] + " MB, cached afterwards)";

  fetch("assets/demo/examples.json").then(function (r) { return r.json(); }).then(function (list) {
    var box = $("examples");
    list.forEach(function (ex, i) {
      ex.i = i;
      var b = document.createElement("button"); b.type = "button"; b.className = "ex"; b.dataset.i = i; b.setAttribute("aria-pressed", "false");
      var im = document.createElement("img"); im.src = "assets/demo/" + ex.image; im.alt = ex.title; im.width = 120; im.height = 120; im.loading = "lazy";
      var cap = document.createElement("span"); cap.innerHTML = "<b></b>"; cap.firstChild.textContent = ex.title;
      b.appendChild(im); b.appendChild(cap);
      b.addEventListener("click", async function () {
        $("mileage").value = ex.mileage; $("year").value = ex.year;
        var blob = await (await fetch("assets/demo/" + ex.image)).blob();
        useBlob(blob, ex);
      });
      box.appendChild(b);
    });
  }).catch(function () { $("examples").textContent = "Examples could not be loaded."; });

  if (local) $("local-note").hidden = false;
  isCached().then(function (c) { if (c || local) loadModels().catch(function () { /* shown in status */ }); else $("load-btn").hidden = false; });
})(typeof window !== "undefined" ? window : globalThis);
