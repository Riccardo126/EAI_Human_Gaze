"""
Batch-export all 32 Attention Prediction Transfer Across Languages stimuli (8 ads x 2 languages x 2 layouts):
  - stimuli/png/{ad_id}_{lang}_{layout}.png      (exact logical canvas px)
  - stimuli/aoi/{ad_id}_{lang}_{layout}_aoi.json (rendered bbox, area_frac, chars, words, lines)
  - stimuli/qc_summary.csv                       (region-level EN vs IT comparison)

Uses Google Chrome / Edge headless + local HTTP server with zero third-party packages.
"""

import csv
import functools
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import threading
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT_PNG = ROOT / "stimuli" / "png"
OUT_AOI = ROOT / "stimuli" / "aoi"
OUT_CSV = ROOT / "stimuli" / "qc_summary.csv"

ADS = [
    ("ad_025", 640, 795),
    ("ad_072", 640, 854),
    ("ad_220", 640, 763),
    ("ad_395", 640, 834),
    ("ad_550", 640, 871),
    ("ad_1220", 640, 857),
    ("ad_2200", 640, 795),
    ("ad_2800", 640, 852),
]

LANGS = ["en", "it"]
LAYOUTS = ["matched", "alt"]

CHROME_NAMES = [
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "microsoft-edge",
    "chrome",
    "msedge",
]

CHROME_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]

captured_aois = {}
captured_lock = threading.Lock()


def find_browser() -> str:
    for name in CHROME_NAMES:
        found = shutil.which(name)
        if found:
            return found
    for p in CHROME_PATHS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Could not find Chrome, Chromium, or Edge executable.")


class StimHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # quiet

    def do_POST(self):
        if self.path == "/__aoi":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            key = f"{payload['ad_id']}_{payload['language']}_{payload['layout']}"
            with captured_lock:
                captured_aois[key] = payload
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"OK")
            return
        self.send_response(404)
        self.end_headers()

    def do_GET(self):
        # Lightweight wrapper page that loads the ad inside a sized iframe and posts AOIs back
        if self.path.startswith("/__measure"):
            from urllib.parse import parse_qs, urlparse
            qs = parse_qs(urlparse(self.path).query)
            ad_id = qs["ad"][0]
            lang = qs["lang"][0]
            layout = qs["layout"][0]
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>html,body{{margin:0;padding:0;overflow:hidden;}}</style></head>
<body>
<iframe id="f" src="/ads/{ad_id}.html?clean=1&lang={lang}&layout={layout}" style="border:0;width:100vw;height:100vh;display:block;"></iframe>
<script>
const f = document.getElementById("f");
f.addEventListener("load", async () => {{
  const doc = f.contentDocument;
  const win = f.contentWindow;
  if (doc.fonts && doc.fonts.ready) await doc.fonts.ready;
  await new Promise(r => setTimeout(r, 250));
  const stage = doc.getElementById("ad-stage");
  const sr = stage.getBoundingClientRect();
  function lineCount(el) {{
    const text = (el.innerText || "").trim();
    if (!text) return 0;
    const style = win.getComputedStyle(el);
    const lh = parseFloat(style.lineHeight) || parseFloat(style.fontSize) * 1.2 || 14;
    return Math.max(1, Math.round(el.getBoundingClientRect().height / lh));
  }}
  const regions = [];
  stage.querySelectorAll("[data-aoi]").forEach(el => {{
    const r = el.getBoundingClientRect();
    const text = (el.innerText || "").replace(/\\s+/g, " ").trim();
    const x = +(r.left - sr.left).toFixed(1);
    const y = +(r.top - sr.top).toFixed(1);
    const w = +(r.width).toFixed(1);
    const h = +(r.height).toFixed(1);
    regions.push({{
      region: el.getAttribute("data-aoi"),
      id: el.id || el.getAttribute("data-aoi"),
      bbox_px: {{ x, y, w, h }},
      bbox_norm: {{
        x: +(x / sr.width).toFixed(4),
        y: +(y / sr.height).toFixed(4),
        w: +(w / sr.width).toFixed(4),
        h: +(h / sr.height).toFixed(4)
      }},
      area_frac: +((w * h) / (sr.width * sr.height)).toFixed(4),
      char_count: text.length,
      word_count: text ? text.split(/\\s+/).length : 0,
      line_count: text.length > 0 ? lineCount(el) : 0,
      text_preview: text.slice(0, 120)
    }});
  }});
  const payload = {{
    ad_id: "{ad_id}",
    brand: stage.getAttribute("data-brand") || "",
    language: "{lang}",
    layout: "{layout}",
    canvas_px: {{ width: Math.round(sr.width), height: Math.round(sr.height) }},
    regions
  }};
  await fetch("/__aoi", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify(payload)
  }});
  doc.title = "DONE";
}});
</script></body></html>"""
            data = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()


def main():
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    OUT_AOI.mkdir(parents=True, exist_ok=True)
    browser = find_browser()
    print(f"Using browser: {browser}")

    handler = functools.partial(StimHandler, directory=str(ROOT))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    print(f"Serving {ROOT} on http://127.0.0.1:{port}/")

    qc_rows = []
    total = len(ADS) * len(LANGS) * len(LAYOUTS)
    idx = 0

    try:
        for ad_id, w, h in ADS:
            for lang in LANGS:
                for layout in LAYOUTS:
                    idx += 1
                    key = f"{ad_id}_{lang}_{layout}"
                    png_path = OUT_PNG / f"{key}.png"
                    aoi_path = OUT_AOI / f"{key}_aoi.json"

                    # 1) Render clean PNG screenshot at exact logical canvas size
                    # Add +120 height buffer for headless Chrome chrome/scrollbar safety, then crop to exact (w, h)
                    url_clean = f"http://127.0.0.1:{port}/ads/{ad_id}.html?clean=1&lang={lang}&layout={layout}"
                    cmd_png = [
                        browser,
                        "--headless=new",
                        "--disable-gpu",
                        "--hide-scrollbars",
                        "--force-device-scale-factor=1",
                        "--virtual-time-budget=4000",
                        f"--window-size={w},{h}",
                        f"--screenshot={png_path}",
                        url_clean,
                    ]
                    subprocess.run(cmd_png, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                    # Ensure exact dimensions (w, h)
                    im = Image.open(png_path)
                    if im.size != (w, h):
                        im = im.crop((0, 0, min(w, im.width), min(h, im.height)))
                        im.save(png_path)

                    # 2) Measure exact rendered AOIs via wrapper posting back to /__aoi
                    url_meas = f"http://127.0.0.1:{port}/__measure?ad={ad_id}&lang={lang}&layout={layout}"
                    cmd_aoi = [
                        browser,
                        "--headless=new",
                        "--disable-gpu",
                        "--hide-scrollbars",
                        "--force-device-scale-factor=1",
                        "--virtual-time-budget=5000",
                        f"--window-size={w},{h}",
                        "--dump-dom",
                        url_meas,
                    ]
                    subprocess.run(cmd_aoi, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                    # Wait briefly if POST is still flushing
                    for _ in range(20):
                        with captured_lock:
                            if key in captured_aois:
                                payload = captured_aois[key]
                                break
                        time.sleep(0.1)
                    else:
                        payload = None

                    if payload is not None:
                        with open(aoi_path, "w", encoding="utf-8") as f:
                            json.dump(payload, f, indent=2, ensure_ascii=False)
                        for reg in payload["regions"]:
                            qc_rows.append({
                                "ad_id": ad_id,
                                "brand": payload["brand"],
                                "language": lang,
                                "layout": layout,
                                "region": reg["region"],
                                "id": reg["id"],
                                "x": reg["bbox_px"]["x"],
                                "y": reg["bbox_px"]["y"],
                                "w": reg["bbox_px"]["w"],
                                "h": reg["bbox_px"]["h"],
                                "area_frac": reg["area_frac"],
                                "char_count": reg["char_count"],
                                "word_count": reg["word_count"],
                                "line_count": reg["line_count"],
                            })
                        status = f"{len(payload['regions'])} AOIs"
                    else:
                        status = "AOI MISSING"

                    print(f"[{idx:02d}/{total}] {key} -> PNG {im.size}, {status}")
    finally:
        httpd.shutdown()
        httpd.server_close()

    if qc_rows:
        fieldnames = list(qc_rows[0].keys())
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(qc_rows)
        print(f"Saved QC CSV: {OUT_CSV} ({len(qc_rows)} rows)")


if __name__ == "__main__":
    main()
