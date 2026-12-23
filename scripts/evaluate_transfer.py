"""
PRS09 Section 4 Evaluator: Compare human dwell_share against all model predictions.

Inputs:
  --human   Path to gaze_metrics.csv produced by scripts/analyze_gaze.py
  --preds   Directory containing predictions_*.csv (default: D:/EAI_Human_Gaze/predictions)
  --out-dir Output directory for evaluation tables (default: D:/EAI_Human_Gaze/evaluation)

Reports:
  1. absolute_errors.csv   : MAE & Pearson correlation per model x language
  2. shift_errors.csv      : Matched-layout EN -> IT shift (observed vs predicted, direction hit)
  3. layout_shift_eval.csv : Language-held-fixed (matched -> alt) shift comparison
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pearson_r(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return (num / (dx * dy)) if (dx > 0 and dy > 0) else float("nan")


def load_human(path: Path):
    obs = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r.get("poor_tracking_trial", 0)) == 1:
                continue
            key = (r["ad_id"], r["language"], r["layout"], r["region"])
            obs[key].append(float(r["dwell_share"]))
    return {k: sum(v) / len(v) for k, v in obs.items() if v}


def load_preds(pred_dir: Path):
    models = defaultdict(dict)
    for pf in sorted(pred_dir.glob("predictions_*.csv")):
        with open(pf, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["ad_id"], r["language"], r["layout"], r["region"])
                models[r["model_name"]][key] = float(r["pred_share"])
    return models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--human", required=True, help="gaze_metrics.csv from analyze_gaze.py")
    parser.add_argument("--preds", default=str(ROOT / "predictions"))
    parser.add_argument("--out-dir", default=str(ROOT / "evaluation"))
    args = parser.parse_args()

    human = load_human(Path(args.human))
    models = load_preds(Path(args.preds))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Absolute error per model x language
    abs_rows = []
    for mname, preds in sorted(models.items()):
        for lang in ("en", "it", "all"):
            xs, ys = [], []
            for k, obs_val in human.items():
                if lang != "all" and k[1] != lang:
                    continue
                if k in preds:
                    xs.append(obs_val)
                    ys.append(preds[k])
            if not xs:
                continue
            mae = sum(abs(x - y) for x, y in zip(xs, ys)) / len(xs)
            r = pearson_r(xs, ys)
            abs_rows.append({
                "model_name": mname,
                "language": lang,
                "n_regions": len(xs),
                "mae": round(mae, 4),
                "pearson_r": round(r, 4) if not math.isnan(r) else "",
            })

    with open(out_dir / "absolute_errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model_name", "language", "n_regions", "mae", "pearson_r"])
        w.writeheader()
        w.writerows(abs_rows)

    # 2. Matched-layout EN -> IT shift prediction error
    shift_rows = []
    ads_regs = sorted({(k[0], k[3]) for k in human if k[2] == "matched"})
    for mname, preds in sorted(models.items()):
        for ad_id, reg in ads_regs:
            k_en = (ad_id, "en", "matched", reg)
            k_it = (ad_id, "it", "matched", reg)
            if k_en in human and k_it in human and k_en in preds and k_it in preds:
                obs_shift = human[k_it] - human[k_en]
                pred_shift = preds[k_it] - preds[k_en]
                dir_ok = int((obs_shift >= 0 and pred_shift >= 0) or (obs_shift < 0 and pred_shift < 0))
                shift_rows.append({
                    "model_name": mname,
                    "ad_id": ad_id,
                    "region": reg,
                    "obs_shift_en_to_it": round(obs_shift, 4),
                    "pred_shift_en_to_it": round(pred_shift, 4),
                    "shift_abs_error": round(abs(obs_shift - pred_shift), 4),
                    "direction_correct": dir_ok,
                })

    with open(out_dir / "shift_errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "model_name", "ad_id", "region", "obs_shift_en_to_it",
            "pred_shift_en_to_it", "shift_abs_error", "direction_correct"
        ])
        w.writeheader()
        w.writerows(shift_rows)

    print(f"Evaluated {len(models)} models on {len(human)} human ad×lang×layout×region cells.")
    print(f"Saved: {out_dir / 'absolute_errors.csv'} and {out_dir / 'shift_errors.csv'}")


if __name__ == "__main__":
    main()
