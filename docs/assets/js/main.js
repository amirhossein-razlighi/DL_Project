/* All numbers below are copied from results/tables/main_table.md, results/logs/deep_vs_xgb_bootstrap*.csv,
   airbnb/README.md and NOTES.md. Test MAPE in %, lower is better. */
(function () {
  "use strict";

  // ---- theme toggle (remembered if storage is available)
  var root = document.documentElement, btn = document.getElementById("theme");
  try { var saved = localStorage.getItem("theme"); if (saved) root.dataset.theme = saved; } catch (e) {}
  if (btn) btn.addEventListener("click", function () {
    var dark = root.dataset.theme ? root.dataset.theme === "dark"
      : window.matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) {}
  });

  // ---- live-demo link: set data-demo-url on <html> (or edit the hrefs) once the Space exists
  var demoUrl = root.dataset.demoUrl;
  document.querySelectorAll("[data-demo]").forEach(function (a) {
    if (demoUrl) { a.href = demoUrl; a.target = "_blank"; a.rel = "noopener"; }
  });
  var pending = document.getElementById("demo-pending");
  if (pending && demoUrl) pending.hidden = true;

  // ---- bar charts
  var CHARTS = {
    headline: {
      dec: 2, max: 18, tabs: { seen: "Seen car models", unseen: "Unseen car models" },
      groups: {
        seen: [
          { l: "XGBoost on specs", s: "the baseline to beat", v: 8.94, c: "" },
          { l: "XGBoost + CLIP photo features", v: 9.05, c: "" },
          { l: "End-to-end, fine-tuned CLIP B/16 + specs", s: "single seed", v: 8.40, c: "mid" },
          { l: "Deep ensemble (ours)", s: "5 seeds", v: 8.06, c: "deep" }
        ],
        unseen: [
          { l: "XGBoost on specs", s: "the baseline to beat", v: 16.50, c: "" },
          { l: "XGBoost + CLIP photo features", v: 13.56, c: "" },
          { l: "End-to-end, fine-tuned CLIP B/16 + specs", s: "single seed", v: 12.55, c: "mid" },
          { l: "Deep ensemble (ours)", s: "5 seeds", v: 12.50, c: "deep" }
        ]
      }
    },
    scaling: {
      max: 90, tabs: { seen: "Seen car models", unseen: "Unseen car models" },
      groups: {
        seen: [
          { l: "Predict the mean price", v: 82.5, c: "" },
          { l: "Frozen CLIP B/32 + small head", v: 20.5, c: "" },
          { l: "Fine-tuned CLIP B/32", v: 17.9, c: "mid" },
          { l: "Fine-tuned CLIP B/16", v: 16.2, c: "mid" },
          { l: "Fine-tuned CLIP L/14", v: 15.0, c: "deep" }
        ],
        unseen: [
          { l: "Predict the mean price", v: 84.6, c: "" },
          { l: "Frozen CLIP B/32 + small head", v: 35.3, c: "" },
          { l: "Fine-tuned CLIP B/32", v: 30.0, c: "mid" },
          { l: "Fine-tuned CLIP B/16", v: 29.4, c: "mid" },
          { l: "Fine-tuned CLIP L/14", v: 27.1, c: "deep" }
        ]
      }
    },
    airbnb: {
      max: 36, groups: { all: [
        { l: "XGBoost on specs", s: "the baseline to beat", v: 30.2, c: "" },
        { l: "XGBoost + CLIP photo features", v: 26.5, c: "" },
        { l: "Deep model (CLIP + specs)", s: "chosen on validation", v: 25.8, c: "deep" }
      ] }
    }
  };

  function renderBars(el, cfg, key) {
    var rows = cfg.groups[key];
    el.innerHTML = "";
    rows.forEach(function (r) {
      var row = document.createElement("div"); row.className = "bar-row";
      row.innerHTML = '<div class="lab">' + r.l + (r.s ? "<small>" + r.s + "</small>" : "") + "</div>" +
        '<div class="track"><div class="fill ' + r.c + '" role="img" aria-label="' + r.l + ": " + r.v + ' percent"><span>' + r.v.toFixed(cfg.dec || 1) + "%</span></div></div>";
      el.appendChild(row);
      var f = row.querySelector(".fill");
      requestAnimationFrame(function () { requestAnimationFrame(function () { f.style.width = (r.v / cfg.max * 100) + "%"; }); });
    });
  }

  document.querySelectorAll("[data-chart]").forEach(function (box) {
    var cfg = CHARTS[box.dataset.chart], bars = box.querySelector(".bars");
    var keys = Object.keys(cfg.groups), shown = false;
    function show(k) { renderBars(bars, cfg, k); }
    if (cfg.tabs) {
      var tabs = box.querySelector(".tabs");
      keys.forEach(function (k, i) {
        var b = document.createElement("button"); b.type = "button"; b.textContent = cfg.tabs[k];
        b.setAttribute("aria-pressed", i === 0 ? "true" : "false");
        b.addEventListener("click", function () {
          tabs.querySelectorAll("button").forEach(function (x) { x.setAttribute("aria-pressed", x === b ? "true" : "false"); });
          show(k);
        });
        tabs.appendChild(b);
      });
    }
    var obs = "IntersectionObserver" in window ? new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting && !shown) { shown = true; show(keys[0]); } });
    }, { threshold: 0.25 }) : null;
    if (obs) obs.observe(box); else show(keys[0]);
  });

  // ---- forest plot: paired bootstrap, MAE-log difference (deep minus baseline), 95% CI
  var FOREST = [
    { l: "Seen models, vs XGBoost", d: -0.0081, lo: -0.0096, hi: -0.0066 },
    { l: "Unseen models, vs XGBoost", d: -0.0401, lo: -0.0434, hi: -0.0371 },
    { l: "Unseen models, vs XGBoost + CLIP", d: -0.0117, lo: -0.0140, hi: -0.0094 }
  ];
  var fz = document.getElementById("forest");
  if (fz) {
    var A = -0.05;
    FOREST.forEach(function (r) {
      var p = function (x) { return ((x - A) / (0 - A) * 100); };
      var row = document.createElement("div"); row.className = "frow";
      var fmt = function (x) { return (x < 0 ? "−" : "+") + Math.abs(x).toFixed(4); };
      row.innerHTML = "<div>" + r.l + "</div><code>" + fmt(r.d) + " [" + fmt(r.lo) + ", " + fmt(r.hi) + ']</code><div class="fbar" role="img" aria-label="' + r.l + ": " + fmt(r.d) + ', 95 percent interval below zero">' +
        '<div class="axis0"></div><div class="ci" style="left:' + p(r.lo) + "%;width:" + (p(r.hi) - p(r.lo)) + '%"></div>' +
        '<div class="pt" style="left:' + p(r.d) + '%"></div></div>';
      fz.appendChild(row);
    });
  }

  // ---- donuts
  document.querySelectorAll(".donut").forEach(function (d) {
    var fg = d.querySelector(".fg"), pct = parseFloat(d.dataset.pct), C = 2 * Math.PI * 56;
    var go = function () { fg.style.strokeDasharray = (C * pct / 100) + " " + C; };
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es, o) { es.forEach(function (e) { if (e.isIntersecting) { go(); o.disconnect(); } }); }, { threshold: 0.4 }).observe(d);
    } else go();
  });

  // ---- video placeholder when the file is missing
  var v = document.getElementById("demo-video");
  if (v) {
    var showPh = function () { v.hidden = true; document.getElementById("video-ph").hidden = false; };
    var src = v.querySelector("source");
    if (src) src.addEventListener("error", showPh);
    v.addEventListener("error", showPh);
  }
})();
