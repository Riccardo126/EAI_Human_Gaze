"""
Run DeepGaze IIE on all 32 Attention Prediction Transfer Across Languages stimuli and aggregate fixation density per AOI.
Works cleanly on CPU (default for AMD/Windows) or CUDA GPU automatically.

Requirements:
  pip install torch torchvision scipy numpy pillow ftfy regex tqdm "git+https://github.com/openai/CLIP.git" "git+https://github.com/matthias-k/DeepGaze.git"

Outputs:
  - D:/EAI_Human_Gaze/predictions/predictions_deepgaze_iie.csv
  - D:/EAI_Human_Gaze/predictions/saliency/{key}_saliency.npy
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PNG_DIR = ROOT / "stimuli" / "png"
AOI_DIR = ROOT / "stimuli" / "aoi"
OUT_CSV = ROOT / "predictions" / "predictions_deepgaze_iie.csv"
SAL_DIR = ROOT / "predictions" / "saliency"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--save-maps", action="store_true", help="Save .npy probability maps")
    args = parser.parse_args()

    import torch
    from scipy.ndimage import zoom
    from scipy.special import logsumexp
    import deepgaze_pytorch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"Loading DeepGazeIIE on {device}...")
    model = deepgaze_pytorch.DeepGazeIIE(pretrained=True).to(device)
    model.eval()

    if args.save_maps:
        SAL_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    aoi_files = sorted(AOI_DIR.glob("*_aoi.json"))
    print(f"Processing {len(aoi_files)} stimuli...")

    for idx, aoi_path in enumerate(aoi_files, 1):
        with open(aoi_path, encoding="utf-8") as f:
            aoi = json.load(f)
        key = f"{aoi['ad_id']}_{aoi['language']}_{aoi['layout']}"
        img_path = PNG_DIR / f"{key}.png"
        im = Image.open(img_path).convert("RGB")
        arr = np.asarray(im)
        h, w = arr.shape[:2]

        # Neutral uniform centerbias (zero log-density prior)
        centerbias = np.zeros((h, w), dtype=np.float32)

        img_tensor = torch.tensor([arr.transpose(2, 0, 1)], dtype=torch.float32).to(device)
        cb_tensor = torch.tensor([centerbias], dtype=torch.float32).to(device)

        with torch.no_grad():
            log_density = model(img_tensor, cb_tensor)[0, 0].cpu().numpy()

        # Convert log-density to normalized probability map summing to 1.0
        log_prob = log_density - logsumexp(log_density)
        prob_map = np.exp(log_prob)

        if args.save_maps:
            np.save(SAL_DIR / f"{key}_saliency.npy", prob_map.astype(np.float32))

        raw_masses = []
        for reg in aoi["regions"]:
            b = reg["bbox_px"]
            x0 = max(0, int(round(b["x"])))
            y0 = max(0, int(round(b["y"])))
            x1 = min(w, int(round(b["x"] + b["w"])))
            y1 = min(h, int(round(b["y"] + b["h"])))
            mass = float(prob_map[y0:y1, x0:x1].sum())
            raw_masses.append(max(1e-6, mass))

        total_mass = sum(raw_masses)
        for reg, m in zip(aoi["regions"], raw_masses):
            rows.append({
                "ad_id": aoi["ad_id"],
                "language": aoi["language"],
                "layout": aoi["layout"],
                "region": reg["region"],
                "pred_share": round(m / total_mass, 4),
                "model_name": "deepgaze_iie",
            })
        print(f"[{idx:02d}/{len(aoi_files)}] {key} done")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ad_id", "language", "layout", "region", "pred_share", "model_name"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows -> {OUT_CSV}")


if __name__ == "__main__":
    main()
