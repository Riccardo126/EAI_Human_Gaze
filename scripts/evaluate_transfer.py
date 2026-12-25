"""
Attention Prediction Transfer Across Languages — Section 4 Evaluator: Compare human dwell_share against all model predictions.

Inputs:
  --human   Path to gaze_metrics.csv produced by scripts/analyze_gaze.py
  --preds   Directory containing predictions_*.csv (default: <repo>/predictions)
  --out-dir Output directory for evaluation tables (default: <repo>/evaluation)

Reports:
  1. absolute_errors.csv     : MAE, RMSE & Pearson r per model x language
  2. region_errors.csv       : MAE & signed bias (pred - obs) per model x language x region
  3. shift_errors.csv        : Matched-layout EN -> IT shift (observed vs predicted, direction hit)
  4. layout_shift_eval.csv   : Language-held-fixed (matched -> alt) shift comparison
  5. participant_variation.csv : Human dwell_share mean, std, min, max & N per ad x lang x layout x region
"""

import argparse
import csv
import math
import statistics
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
    """Return (cell_means, cell_raw_values) excluding poor_tracking_trial == 1."""
    obs = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r.get("poor_tracking_trial", 0)) == 1:
                continue
            key = (r["ad_id"], r["language"], r["layout"], r["region"])
            obs[key].append(float(r["dwell_share"]))
    means = {k: sum(v) / len(v) for k, v in obs.items() if v}
    return means, obs


def load_preds(pred_dir: Path):
    models = defaultdict(dict)
    for pf in sorted(pred_dir.glob("predictions_*.csv")):
        with open(pf, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["ad_id"], r["language"], r["layout"], r["region"])
                models[r["model_name"]][key] = float(r["pred_share"])
    return models


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate model predictions against human gaze metrics for Attention Prediction Transfer Across Languages.")
    parser.add_argument("--human", required=True, help="gaze_metrics.csv from analyze_gaze.py")
    parser.add_argument("--preds", default=str(ROOT / "predictions"))
    parser.add_argument("--out-dir", default=str(ROOT / "evaluation"))
    args = parser.parse_args()

    human, human_raw = load_human(Path(args.human))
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
            rmse = math.sqrt(sum((x - y) ** 2 for x, y in zip(xs, ys)) / len(xs))
            r = pearson_r(xs, ys)
            abs_rows.append({
                "model_name": mname,
                "language": lang,
                "n_regions": len(xs),
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "pearson_r": round(r, 4) if not math.isnan(r) else "",
            })

    write_csv(
        out_dir / "absolute_errors.csv",
        ["model_name", "language", "n_regions", "mae", "rmse", "pearson_r"],
        abs_rows,
    )

    # 2. Error per model x language x region
    regions = sorted({k[3] for k in human})
    reg_rows = []
    for mname, preds in sorted(models.items()):
        for lang in ("en", "it", "all"):
            for reg in regions:
                xs, ys = [], []
                for k, obs_val in human.items():
                    if (lang != "all" and k[1] != lang) or k[3] != reg:
                        continue
                    if k in preds:
                        xs.append(obs_val)
                        ys.append(preds[k])
                if not xs:
                    continue
                mae = sum(abs(x - y) for x, y in zip(xs, ys)) / len(xs)
                bias = sum(y - x for x, y in zip(xs, ys)) / len(xs)
                reg_rows.append({
                    "model_name": mname,
                    "language": lang,
                    "region": reg,
                    "n_ads": len(xs),
                    "mae": round(mae, 4),
                    "bias_pred_minus_obs": round(bias, 4),
                })

    write_csv(
        out_dir / "region_errors.csv",
        ["model_name", "language", "region", "n_ads", "mae", "bias_pred_minus_obs"],
        reg_rows,
    )

    # 3. Matched-layout EN -> IT shift prediction error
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

    write_csv(
        out_dir / "shift_errors.csv",
        [
            "model_name", "ad_id", "region", "obs_shift_en_to_it",
            "pred_shift_en_to_it", "shift_abs_error", "direction_correct",
        ],
        shift_rows,
    )

    # 4. Language-held-fixed layout shift (matched -> alt)
    layout_rows = []
    ad_lang_regs = sorted({(k[0], k[1], k[3]) for k in human})
    for mname, preds in sorted(models.items()):
        for ad_id, lang, reg in ad_lang_regs:
            k_m = (ad_id, lang, "matched", reg)
            k_a = (ad_id, lang, "alt", reg)
            if k_m in human and k_a in human and k_m in preds and k_a in preds:
                obs_shift = human[k_a] - human[k_m]
                pred_shift = preds[k_a] - preds[k_m]
                dir_ok = int((obs_shift >= 0 and pred_shift >= 0) or (obs_shift < 0 and pred_shift < 0))
                layout_rows.append({
                    "model_name": mname,
                    "ad_id": ad_id,
                    "language": lang,
                    "region": reg,
                    "obs_shift_matched_to_alt": round(obs_shift, 4),
                    "pred_shift_matched_to_alt": round(pred_shift, 4),
                    "shift_abs_error": round(abs(obs_shift - pred_shift), 4),
                    "direction_correct": dir_ok,
                })

    write_csv(
        out_dir / "layout_shift_eval.csv",
        [
            "model_name", "ad_id", "language", "region", "obs_shift_matched_to_alt",
            "pred_shift_matched_to_alt", "shift_abs_error", "direction_correct",
        ],
        layout_rows,
    )

    # 5. Human variation across participants and ads
    var_rows = []
    for key in sorted(human_raw):
        vals = human_raw[key]
        ad_id, lang, layout, reg = key
        var_rows.append({
            "ad_id": ad_id,
            "language": lang,
            "layout": layout,
            "region": reg,
            "n_participants": len(vals),
            "mean_dwell_share": round(statistics.mean(vals), 4),
            "std_dwell_share": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
            "min_dwell_share": round(min(vals), 4),
            "max_dwell_share": round(max(vals), 4),
        })

    write_csv(
        out_dir / "participant_variation.csv",
        [
            "ad_id", "language", "layout", "region", "n_participants",
            "mean_dwell_share", "std_dwell_share", "min_dwell_share", "max_dwell_share",
        ],
        var_rows,
    )

    print(f"Evaluated {len(models)} models on {len(human)} human ad×lang×layout×region cells.")
    print(f"Saved in {out_dir}:")
    print(f"  - absolute_errors.csv       ({len(abs_rows)} rows)")
    print(f"  - region_errors.csv         ({len(reg_rows)} rows)")
    print(f"  - shift_errors.csv          ({len(shift_rows)} rows)")
    print(f"  - layout_shift_eval.csv     ({len(layout_rows)} rows)")
    print(f"  - participant_variation.csv ({len(var_rows)} rows)")

    if shift_rows:
        hits = [r for r in shift_rows if r["direction_correct"] == 1]
        misses = [r for r in shift_rows if r["direction_correct"] == 0]
        hit_rate = len(hits) / len(shift_rows)
        print(f"\nMatched EN->IT shift direction accuracy (all models): {len(hits)}/{len(shift_rows)} ({hit_rate:.1%})")
        if hits:
            best = min(hits, key=lambda r: r["shift_abs_error"])
            print(f"  Example HIT : {best['model_name']} | {best['ad_id']} ({best['region']}) obs={best['obs_shift_en_to_it']:+.4f} pred={best['pred_shift_en_to_it']:+.4f}")
        if misses:
            worst = max(misses, key=lambda r: r["shift_abs_error"])
            print(f"  Example MISS: {worst['model_name']} | {worst['ad_id']} ({worst['region']}) obs={worst['obs_shift_en_to_it']:+.4f} pred={worst['pred_shift_en_to_it']:+.4f}")


if __name__ == "__main__":
    main()
