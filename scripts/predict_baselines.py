"""
Attention Prediction Transfer Across Languages — Section 3 Baselines:
  1. area_pos       : region area_frac + center proximity heuristic (pure layout)
  2. area_pos_typo  : area_pos + rendered text length & line count (typography-aware)

Also supports --human-gaze <gaze_metrics.csv> to fit linear/ridge weights on one
language (e.g. EN -> IT) and evaluate frozen on the held-out language (and reverse).

Outputs standardized CSVs in D:/EAI_Human_Gaze/predictions/:
  ad_id,language,layout,region,pred_share,model_name
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AOI_DIR = ROOT / "stimuli" / "aoi"
OUT_DIR = ROOT / "predictions"


def load_all_aois():
    items = []
    for path in sorted(AOI_DIR.glob("*_aoi.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        items.append(data)
    return items


def center_proximity(bbox_norm: dict) -> float:
    """1.0 at image center (0.5, 0.5), decreasing smoothly with Euclidean distance."""
    cx = bbox_norm["x"] + bbox_norm["w"] / 2.0
    cy = bbox_norm["y"] + bbox_norm["h"] / 2.0
    dist = math.sqrt((cx - 0.5) ** 2 + (cy - 0.5) ** 2)
    max_dist = math.sqrt(0.5)
    return max(0.05, 1.0 - dist / max_dist)


def region_features(reg: dict) -> dict:
    area = max(1e-4, float(reg["area_frac"]))
    cprox = center_proximity(reg["bbox_norm"])
    # Upper regions get mild reading-order prior
    cy = reg["bbox_norm"]["y"] + reg["bbox_norm"]["h"] / 2.0
    top_prior = 1.0 - 0.35 * cy
    chars = float(reg["char_count"])
    lines = float(reg["line_count"])
    return {
        "area": area,
        "cprox": cprox,
        "top_prior": top_prior,
        "chars_norm": math.log1p(chars),
        "lines_norm": math.log1p(lines),
        "is_text": 1.0 if chars > 0 else 0.0,
    }


def normalize_scores(scores: list) -> list:
    total = sum(max(1e-6, s) for s in scores)
    return [round(max(1e-6, s) / total, 4) for s in scores]


def compute_zero_shot(all_aois: list):
    area_pos_rows = []
    typo_rows = []

    for ad in all_aois:
        ad_id = ad["ad_id"]
        lang = ad["language"]
        layout = ad["layout"]
        regions = ad["regions"]

        raw_ap = []
        raw_ty = []
        for reg in regions:
            f = region_features(reg)
            # Pure visual area + center/top prior
            s_ap = (f["area"] ** 0.75) * (0.55 + 0.45 * f["cprox"]) * f["top_prior"]
            # Typography-aware: add mild boost proportional to visible text volume
            typo_factor = 1.0 + 0.18 * f["chars_norm"] + 0.12 * f["lines_norm"]
            s_ty = s_ap * typo_factor
            raw_ap.append(s_ap)
            raw_ty.append(s_ty)

        shares_ap = normalize_scores(raw_ap)
        shares_ty = normalize_scores(raw_ty)

        for reg, sh_ap, sh_ty in zip(regions, shares_ap, shares_ty):
            area_pos_rows.append({
                "ad_id": ad_id,
                "language": lang,
                "layout": layout,
                "region": reg["region"],
                "pred_share": sh_ap,
                "model_name": "area_pos_baseline",
            })
            typo_rows.append({
                "ad_id": ad_id,
                "language": lang,
                "layout": layout,
                "region": reg["region"],
                "pred_share": sh_ty,
                "model_name": "typography_aware_baseline",
            })

    return area_pos_rows, typo_rows


def fit_ridge(X, y, alpha=1.0):
    """Pure-Python ridge regression using normal equations (requires numpy if available)."""
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    ones = np.ones((X.shape[0], 1))
    Xb = np.hstack([ones, X])
    reg = alpha * np.eye(Xb.shape[1])
    reg[0, 0] = 0.0
    w = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
    return w


def predict_ridge(X, w):
    import numpy as np
    X = np.asarray(X, dtype=float)
    ones = np.ones((X.shape[0], 1))
    return (np.hstack([ones, X]) @ w).tolist()


def run_calibrated_transfer(all_aois: list, human_csv: Path):
    """Fit on one language, predict frozen on the held-out language (both directions)."""
    obs = defaultdict(list)
    with open(human_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r.get("poor_tracking_trial", 0)) == 1:
                continue
            key = (r["ad_id"], r["language"], r["layout"], r["region"])
            obs[key].append(float(r["dwell_share"]))

    mean_obs = {k: sum(v) / len(v) for k, v in obs.items() if v}
    rows_out = []

    for mode, feat_keys in [
        ("area_pos_cal", ["area", "cprox", "top_prior"]),
        ("typo_aware_cal", ["area", "cprox", "top_prior", "chars_norm", "lines_norm"]),
    ]:
        for train_lang, test_lang in [("en", "it"), ("it", "en")]:
            X_tr, y_tr = [], []
            for ad in all_aois:
                if ad["language"] != train_lang:
                    continue
                for reg in ad["regions"]:
                    key = (ad["ad_id"], ad["language"], ad["layout"], reg["region"])
                    if key in mean_obs:
                        fv = region_features(reg)
                        X_tr.append([fv[k] for k in feat_keys])
                        y_tr.append(mean_obs[key])
            if len(X_tr) < 5:
                continue
            w = fit_ridge(X_tr, y_tr, alpha=0.5)
            model_tag = f"{mode}_{train_lang}_to_{test_lang}"
            for ad in all_aois:
                if ad["language"] != test_lang:
                    continue
                X_te = [[region_features(reg)[k] for k in feat_keys] for reg in ad["regions"]]
                raw = [max(1e-4, p) for p in predict_ridge(X_te, w)]
                shares = normalize_scores(raw)
                for reg, sh in zip(ad["regions"], shares):
                    rows_out.append({
                        "ad_id": ad["ad_id"],
                        "language": ad["language"],
                        "layout": ad["layout"],
                        "region": reg["region"],
                        "pred_share": sh,
                        "model_name": model_tag,
                    })
    return rows_out


def write_csv(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ad_id", "language", "layout", "region", "pred_share", "model_name"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--human-gaze", help="Optional gaze_metrics.csv for calibrated EN<->IT transfer baselines")
    args = parser.parse_args()

    all_aois = load_all_aois()
    print(f"Loaded {len(all_aois)} AOI files from {AOI_DIR}")

    ap_rows, ty_rows = compute_zero_shot(all_aois)
    write_csv(OUT_DIR / "predictions_area_pos.csv", ap_rows)
    write_csv(OUT_DIR / "predictions_typography_aware.csv", ty_rows)

    if args.human_gaze:
        cal_rows = run_calibrated_transfer(all_aois, Path(args.human_gaze))
        if cal_rows:
            write_csv(OUT_DIR / "predictions_calibrated_baselines.csv", cal_rows)


if __name__ == "__main__":
    main()
