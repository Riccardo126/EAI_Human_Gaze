"""
Analyze eye-tracking fixations mapped to Attention Prediction Transfer Across Languages AOI regions.

Inputs:
  --session   Path to participant session JSON exported by experiment/runner.html
              (or a folder containing multiple *_session.json files)
  --fixations Path to fixation CSV with columns:
                participant_id,trial_index,x_px,y_px,duration_ms
              (optional column: timestamp_ms for exact TTFF; if omitted, cumulative duration is used)
  --out       Output CSV path (default: D:/EAI_Human_Gaze/experiment/gaze_metrics.csv)
  --min-valid Minimum fraction of exposure duration with valid on-stimulus fixations
              before flagging a trial as poor_tracking (default: 0.40)

Computes per trial x region:
  - dwell_ms, dwell_share (primary outcome), fixation_count
  - ttff_ms (time to first fixation; empty if never fixated)
  - return_fixations (number of re-entries after leaving the region)
  - never_fixated (bool, kept separate from poor_tracking_trial)
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AOI_DIR = ROOT / "stimuli" / "aoi"


def load_aoi_regions(ad_id: str, lang: str, layout: str):
    path = AOI_DIR / f"{ad_id}_{lang}_{layout}_aoi.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["canvas_px"], data["regions"]


def map_point_to_regions(x_px: float, y_px: float, stim_rect: dict, canvas_px: dict, regions: list):
    """Return list of AOI region names containing screen coordinate (x_px, y_px)."""
    sx, sy, sw, sh = stim_rect["x"], stim_rect["y"], stim_rect["w"], stim_rect["h"]
    if not (sx <= x_px <= sx + sw and sy <= y_px <= sy + sh):
        return []
    # Map screen px -> normalized [0..1] stimulus coordinate
    nx = (x_px - sx) / sw
    ny = (y_px - sy) / sh
    hits = []
    for reg in regions:
        b = reg["bbox_norm"]
        if b["x"] <= nx <= b["x"] + b["w"] and b["y"] <= ny <= b["y"] + b["h"]:
            hits.append(reg["region"])
    return hits


def analyze_session(session: dict, fixations_by_trial: dict, min_valid: float):
    pid = session["participant_id"]
    rows = []

    for trial in session["trials"]:
        t_idx = int(trial["trial_index"])
        ad_id = trial["ad_id"]
        lang = trial["language"]
        layout = trial["layout"]
        stim_rect = trial["stim_rect_px"]
        exposure_ms = float(trial.get("stim_duration_actual_ms") or session.get("exposure_ms", 6000))
        onset_epoch = trial.get("stim_onset_epoch_ms")

        canvas_px, regions = load_aoi_regions(ad_id, lang, layout)
        fixes = fixations_by_trial.get((pid, t_idx), [])
        # Sort chronologically if timestamp_ms is provided
        if fixes and "timestamp_ms" in fixes[0]:
            fixes = sorted(fixes, key=lambda r: float(r["timestamp_ms"]))

        total_on_stim_ms = 0.0
        reg_dwell = defaultdict(float)
        reg_count = defaultdict(int)
        reg_ttff = {}
        reg_returns = defaultdict(int)
        prev_hits = set()
        elapsed = 0.0

        for fx in fixes:
            dur = float(fx["duration_ms"])
            x_px = float(fx["x_px"])
            y_px = float(fx["y_px"])
            if "timestamp_ms" in fx and onset_epoch is not None:
                t_rel = float(fx["timestamp_ms"]) - float(onset_epoch)
                if t_rel < 0:
                    t_rel = float(fx["timestamp_ms"])
            else:
                t_rel = elapsed
            elapsed += dur

            sx, sy, sw, sh = stim_rect["x"], stim_rect["y"], stim_rect["w"], stim_rect["h"]
            if sx <= x_px <= sx + sw and sy <= y_px <= sy + sh:
                total_on_stim_ms += dur

            hits = set(map_point_to_regions(x_px, y_px, stim_rect, canvas_px, regions))
            for rname in hits:
                reg_dwell[rname] += dur
                reg_count[rname] += 1
                if rname not in reg_ttff:
                    reg_ttff[rname] = round(t_rel, 1)
                elif rname not in prev_hits:
                    reg_returns[rname] += 1
            prev_hits = hits

        valid_ratio = total_on_stim_ms / exposure_ms if exposure_ms > 0 else 0.0
        poor_tracking = valid_ratio < min_valid

        for reg in regions:
            rname = reg["region"]
            dwell = reg_dwell[rname]
            share = (dwell / total_on_stim_ms) if total_on_stim_ms > 0 else 0.0
            rows.append({
                "participant_id": pid,
                "rotation_group": session["rotation_group"],
                "native_language": session.get("native_language", ""),
                "en_prof": session.get("english_proficiency", ""),
                "it_prof": session.get("italian_proficiency", ""),
                "trial_index": t_idx,
                "ad_id": ad_id,
                "language": lang,
                "layout": layout,
                "comprehension_correct": int(bool(trial.get("comprehension_correct"))),
                "region": rname,
                "area_frac": reg["area_frac"],
                "char_count": reg["char_count"],
                "line_count": reg["line_count"],
                "dwell_ms": round(dwell, 1),
                "dwell_share": round(share, 4),
                "fixation_count": reg_count[rname],
                "ttff_ms": reg_ttff.get(rname, ""),
                "return_fixations": reg_returns[rname],
                "never_fixated": int(reg_count[rname] == 0),
                "valid_gaze_ratio": round(valid_ratio, 3),
                "poor_tracking_trial": int(poor_tracking),
            })

    return rows


def main():
    parser = argparse.ArgumentParser(description="Compute Attention Prediction Transfer Across Languages AOI gaze metrics from fixations.")
    parser.add_argument("--session", required=True, help="Session JSON file or directory of *_session.json")
    parser.add_argument("--fixations", required=True, help="CSV of fixations (participant_id,trial_index,x_px,y_px,duration_ms[,timestamp_ms])")
    parser.add_argument("--out", default=str(ROOT / "experiment" / "gaze_metrics.csv"))
    parser.add_argument("--min-valid", type=float, default=0.40)
    args = parser.parse_args()

    fix_by_trial = defaultdict(list)
    with open(args.fixations, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["participant_id"].strip(), int(row["trial_index"]))
            fix_by_trial[key].append(row)

    sess_path = Path(args.session)
    sess_files = sorted(sess_path.glob("*_session.json")) if sess_path.is_dir() else [sess_path]

    all_rows = []
    for sf in sess_files:
        with open(sf, encoding="utf-8") as f:
            sess = json.load(f)
        all_rows.extend(analyze_session(sess, fix_by_trial, args.min_valid))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
    print(f"Wrote {len(all_rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
