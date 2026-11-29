// Headless check: the browser pipeline's own JS (docs/assets/js/demo.js: preprocessing, head selection, price) run
// under onnxruntime-node on the example photos, compared with the Python reference (demo_web/build/reference.json
// and the Python-preprocessed tensors written by demo_web/check_parity.py).
// Not covered: the browser-only parts (canvas decode, wasm backend, Cache Storage, DOM).
// Usage: npm install && node check.js [encoder file, default clip_b32_visual_fp16.onnx]
const fs = require("fs"), path = require("path");
const jpeg = require("jpeg-js"), ort = require("onnxruntime-node");
const demo = require("../../docs/assets/js/demo.js");

const BUILD = path.join(__dirname, "..", "build"), EX = path.join(__dirname, "..", "..", "docs", "assets", "demo");
const encFile = process.argv[2] || "clip_b32_visual_fp16.onnx";

(async () => {
  const meta = Object.assign({}, demo.DEFAULT_META, JSON.parse(fs.readFileSync(path.join(BUILD, "meta.json"))));
  const ref = JSON.parse(fs.readFileSync(path.join(BUILD, "reference.json")));
  const mk = (f) => ort.InferenceSession.create(path.join(BUILD, f));
  const s = { encoder: await mk(encFile), photoOnly: await mk("head_photo_only.onnx"), my: await mk("head_photo_mileage_year.onnx") };
  console.log("encoder:", encFile);
  let worst = 0, worstTensor = 0;
  for (const r of ref) {
    const stem = r.file.replace(/\.jpg$/, "");
    const dec = jpeg.decode(fs.readFileSync(path.join(EX, "ex_" + stem + ".jpg")), { useTArray: true });
    const rgb = new Uint8Array(dec.width * dec.height * 3);
    for (let i = 0, j = 0; i < dec.data.length; i += 4, j += 3) { rgb[j] = dec.data[i]; rgb[j + 1] = dec.data[i + 1]; rgb[j + 2] = dec.data[i + 2]; }
    // (a) JS decoder (jpeg-js) pixels, (b) the Python-decoded pixels: (b) isolates our resize/pad/normalise code from decoder noise
    const rawBuf = fs.readFileSync(path.join(BUILD, "ref_rgb_" + stem + ".bin"));
    const t = demo.preprocess(new Uint8Array(rawBuf.buffer, rawBuf.byteOffset, rawBuf.length), dec.width, dec.height, meta);
    const tJs = demo.preprocess(rgb, dec.width, dec.height, meta);
    const pyBuf = fs.readFileSync(path.join(BUILD, "ref_tensor_" + stem + ".bin"));
    const py = new Float32Array(pyBuf.buffer, pyBuf.byteOffset, pyBuf.length / 4);
    let maxd = 0, sum = 0; for (let i = 0; i < t.length; i++) { const d = Math.abs(t[i] - py[i]); maxd = Math.max(maxd, d); sum += d; }
    let dj = 0; for (let i = 0; i < t.length; i++) dj += Math.abs(tJs[i] - py[i]); dj /= t.length;
    const z = await demo.embed(ort, s, t);
    const po = await demo.predictFromEmbedding(ort, s, z, null, null, meta);
    const my = await demo.predictFromEmbedding(ort, s, z, r.mileage, r.year, meta);
    const dpo = (po.price - r.photo_only) / r.photo_only * 100, dmy = (my.price - r.photo_mileage_year) / r.photo_mileage_year * 100;
    worst = Math.max(worst, Math.abs(dpo), Math.abs(dmy)); worstTensor = Math.max(worstTensor, maxd);
    console.log(stem.padEnd(28), `[jpeg-js decode: tensor mean |d| ${dj.toFixed(4)}] tensor |d| max ${maxd.toFixed(4)} mean ${(sum / t.length).toFixed(5)} | photo-only js ${po.price.toFixed(0)} py ${r.photo_only.toFixed(0)} (${dpo.toFixed(2)}%)` +
      ` | photo+my js ${my.price.toFixed(0)} py ${r.photo_mileage_year.toFixed(0)} (${dmy.toFixed(2)}%)`);
  }
  console.log(`worst price diff ${worst.toFixed(2)}%, worst tensor |d| ${worstTensor.toFixed(4)} (py-decoded pixels; 1 grey level = ${(1 / 255 / 0.27).toFixed(4)})`);
})();
