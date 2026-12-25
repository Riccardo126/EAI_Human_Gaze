/* Shared interactive controls & AOI measurement exporter for Attention Prediction Transfer Across Languages ads */
(function () {
  const params = new URLSearchParams(window.location.search);
  const initialLang = params.get("lang") === "it" ? "it" : "en";
  const initialLayout = params.get("layout") === "alt" ? "alt" : "matched";
  const cleanMode = params.get("clean") === "1";

  let currentLang = initialLang;
  let currentLayout = initialLayout;
  let editMode = false;

  function applyLang(lang) {
    currentLang = lang;
    document.documentElement.lang = lang;
    document.querySelectorAll("[data-en]").forEach((el) => {
      const val = lang === "it" ? el.getAttribute("data-it") : el.getAttribute("data-en");
      if (val !== null) {
        if (el.getAttribute("data-html") === "true") {
          el.innerHTML = val;
        } else {
          el.textContent = val;
        }
      }
    });
    document.querySelectorAll("[data-btn-lang]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-btn-lang") === lang);
    });
    updateStats();
  }

  function applyLayout(layout) {
    currentLayout = layout;
    const stage = document.getElementById("ad-stage");
    if (stage) stage.setAttribute("data-layout", layout);
    document.querySelectorAll("[data-btn-layout]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-btn-layout") === layout);
    });
    updateStats();
  }

  function computeAOIs() {
    const stage = document.getElementById("ad-stage");
    if (!stage) return [];
    const sr = stage.getBoundingClientRect();
    const aois = [];
    stage.querySelectorAll("[data-aoi]").forEach((el) => {
      const r = el.getBoundingClientRect();
      const text = (el.innerText || "").trim();
      const range = document.createRange();
      range.selectNodeContents(el);
      const lineCount = text.length > 0 ? Math.max(1, getVisualLineCount(el)) : 0;
      const x = Math.round((r.left - sr.left) * 10) / 10;
      const y = Math.round((r.top - sr.top) * 10) / 10;
      const w = Math.round(r.width * 10) / 10;
      const h = Math.round(r.height * 10) / 10;
      aois.push({
        region: el.getAttribute("data-aoi"),
        id: el.id || el.getAttribute("data-aoi-id") || el.getAttribute("data-aoi"),
        bbox_px: { x, y, w, h },
        bbox_norm: {
          x: +(x / sr.width).toFixed(4),
          y: +(y / sr.height).toFixed(4),
          w: +(w / sr.width).toFixed(4),
          h: +(h / sr.height).toFixed(4),
        },
        area_frac: +((w * h) / (sr.width * sr.height)).toFixed(4),
        char_count: text.replace(/\s+/g, " ").length,
        word_count: text ? text.split(/\s+/).length : 0,
        line_count: lineCount,
        text_preview: text.replace(/\s+/g, " ").slice(0, 80),
      });
    });
    return aois;
  }

  function getVisualLineCount(el) {
    const text = (el.innerText || "").trim();
    if (!text) return 0;
    const style = window.getComputedStyle(el);
    const lh = parseFloat(style.lineHeight) || parseFloat(style.fontSize) * 1.2 || 14;
    const h = el.getBoundingClientRect().height;
    return Math.max(1, Math.round(h / lh));
  }

  function updateStats() {
    const tbody = document.getElementById("aoi-stats-body");
    if (!tbody) return;
    const aois = computeAOIs();
    tbody.innerHTML = aois
      .map(
        (a) => `
      <tr>
        <td><span class="badge badge-${a.region}">${a.region}</span></td>
        <td>${a.bbox_px.x}, ${a.bbox_px.y}, ${a.bbox_px.w}×${a.bbox_px.h}</td>
        <td>${(a.area_frac * 100).toFixed(1)}%</td>
        <td>${a.char_count}</td>
        <td>${a.line_count}</td>
      </tr>`
      )
      .join("");
  }

  function exportJSON() {
    const stage = document.getElementById("ad-stage");
    const sr = stage.getBoundingClientRect();
    const payload = {
      ad_id: stage.getAttribute("data-ad-id") || document.title,
      brand: stage.getAttribute("data-brand") || "",
      language: currentLang,
      layout: currentLayout,
      canvas_px: { width: Math.round(sr.width), height: Math.round(sr.height) },
      exported_at: new Date().toISOString(),
      regions: computeAOIs(),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${payload.ad_id}_${currentLang}_${currentLayout}_aoi.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function buildToolbar() {
    const stage = document.getElementById("ad-stage");
    const adId = stage ? stage.getAttribute("data-ad-id") : "Ad";
    const brand = stage ? stage.getAttribute("data-brand") : "";

    const bar = document.createElement("div");
    bar.className = "ad-toolbar";
    bar.innerHTML = `
      <a class="back-link" href="../index.html">&larr; All 8 Ads</a>
      <div class="ad-title">${adId} — ${brand}</div>
      <div class="btn-group" title="Switch language">
        <button data-btn-lang="en">EN</button>
        <button data-btn-lang="it">IT</button>
      </div>
      <div class="btn-group" title="Switch layout control">
        <button data-btn-layout="matched">Matched Layout</button>
        <button data-btn-layout="alt">Alt Layout</button>
      </div>
      <button class="outline" id="btn-aoi" title="Toggle AOI region annotations">AOI Boxes</button>
      <button class="outline" id="btn-compare" title="Compare with original AdGaze-3500 ad">Compare Orig</button>
      <button class="outline" id="btn-edit" title="Edit text directly in page">Edit Text</button>
      <button class="outline" id="btn-export" title="Export AOI bounding boxes and text metrics as JSON">Export AOI JSON</button>
    `;
    document.body.prepend(bar);

    bar.querySelectorAll("[data-btn-lang]").forEach((b) =>
      b.addEventListener("click", () => applyLang(b.getAttribute("data-btn-lang")))
    );
    bar.querySelectorAll("[data-btn-layout]").forEach((b) =>
      b.addEventListener("click", () => applyLayout(b.getAttribute("data-btn-layout")))
    );
    bar.querySelector("#btn-aoi").addEventListener("click", (e) => {
      document.body.classList.toggle("show-aoi");
      e.target.classList.toggle("active");
    });
    bar.querySelector("#btn-compare").addEventListener("click", (e) => {
      document.body.classList.toggle("show-compare");
      e.target.classList.toggle("active");
    });
    bar.querySelector("#btn-edit").addEventListener("click", (e) => {
      editMode = !editMode;
      document.body.classList.toggle("edit-mode", editMode);
      e.target.classList.toggle("active", editMode);
      document.querySelectorAll("[data-en]").forEach((el) => {
        el.contentEditable = editMode ? "true" : "false";
      });
    });
    bar.querySelector("#btn-export").addEventListener("click", exportJSON);

    // Add stats table below workspace
    const stats = document.createElement("div");
    stats.className = "ad-stats-panel";
    stats.innerHTML = `
      <h3>
        <span>AOI Regions &amp; Text Metrics</span>
        <span style="color:#94a3b8;font-weight:400;font-size:11px;">Add <code>?clean=1&amp;lang=en|it&amp;layout=matched|alt</code> for raw stimulus capture</span>
      </h3>
      <table>
        <thead>
          <tr><th>Region</th><th>Box (x, y, w×h)</th><th>Area</th><th>Chars</th><th>Lines</th></tr>
        </thead>
        <tbody id="aoi-stats-body"></tbody>
      </table>
    `;
    document.body.appendChild(stats);

    // Wrap stage + original reference image
    const refSrc = stage.getAttribute("data-ref");
    if (refSrc) {
      const ws = document.createElement("div");
      ws.className = "ad-workspace";
      stage.parentNode.insertBefore(ws, stage);
      ws.appendChild(stage);

      const cmp = document.createElement("div");
      cmp.className = "ad-compare-wrap";
      cmp.innerHTML = `
        <div class="compare-label">Original AdGaze-3500 Reference</div>
        <img src="${refSrc}" alt="Original reference ad">
      `;
      ws.appendChild(cmp);
    }

    window.addEventListener("resize", updateStats);
    document.addEventListener("input", (e) => {
      if (editMode) updateStats();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (cleanMode) {
      document.body.classList.add("clean-mode");
    } else {
      buildToolbar();
    }
    applyLang(initialLang);
    applyLayout(initialLayout);
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(updateStats);
    }
  });
})();
