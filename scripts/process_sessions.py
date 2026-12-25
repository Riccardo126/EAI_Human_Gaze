"""
Batch post-processing pipeline for Attention Prediction Transfer Across Languages eye-tracking sessions.

Scans a directory for exported *_session.json files (from experiment/runner.html),
pairs each session with either:
  1. An existing fixation CSV (<pid>_g<group>_fixations.csv or <pid>_fixations.csv), OR
  2. Optionally (--extract-gaze), extracts calibrated fixations from the paired webcam
     video (<pid>_g<group>_video.webm / .mp4) using either:
       - L2CS-Net (--gaze-model l2cs, default) + per-participant 9-pt ridge calibration
       - MediaPipe FaceMesh (--gaze-model mediapipe) + per-participant 9-pt ridge calibration

Then evaluates the 5-point validation error in pixels (when calibration is present),
merges all fixations into one CSV, and invokes scripts/analyze_gaze.py to produce
the combined gaze_metrics.csv.

Usage:
  python3 scripts/process_sessions.py --dir data/sessions
  python3 scripts/process_sessions.py --dir data/sessions --extract-gaze --l2cs-weights models/L2CSNet_gaze360.pkl
  python3 scripts/process_sessions.py --dir data/sessions --extract-gaze --gaze-model mediapipe
  python3 scripts/process_sessions.py --dir data/sessions --dry-run
"""

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANALYZE_SCRIPT = ROOT / "scripts" / "analyze_gaze.py"


def find_fixations_file(session: dict, session_path: Path, fix_dir: Path) -> Path | None:
    """Look for a matching per-participant fixations CSV."""
    pid = session["participant_id"]
    grp = session["rotation_group"]
    stem_base = session_path.stem.removesuffix("_session")
    candidates = [
        fix_dir / f"{stem_base}_fixations.csv",
        fix_dir / f"{pid}_g{grp}_fixations.csv",
        fix_dir / f"{pid}_fixations.csv",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def find_video_file(session: dict, session_dir: Path, session_path: Path) -> Path | None:
    """Look for a matching recorded webcam video file."""
    rec = session.get("recording") or {}
    candidates = []
    if rec.get("filename"):
        candidates.append(session_dir / rec["filename"])
    pid = session["participant_id"]
    grp = session["rotation_group"]
    stem_base = session_path.stem.removesuffix("_session")
    for ext in ("webm", "mp4"):
        candidates.extend([
            session_dir / f"{stem_base}_video.{ext}",
            session_dir / f"{pid}_g{grp}_video.{ext}",
            session_dir / f"{pid}_video.{ext}",
        ])
    for c in candidates:
        if c.is_file():
            return c
    return None


def build_cal_features(a: float, b: float, mode: str) -> list[float]:
    """Feature basis for calibration: linear [1, a, b] (stable) or poly2 [1, a, b, a^2, b^2, a*b]."""
    if mode == "linear":
        return [1.0, a, b]
    return [1.0, a, b, a * a, b * b, a * b]


def standardize_fit(features: list[list[float]]):
    """Compute per-column (mean, std) skipping intercept col 0."""
    p = len(features[0])
    means = [0.0] * p
    stds = [1.0] * p
    for j in range(1, p):
        col = [row[j] for row in features]
        m = sum(col) / len(col)
        v = sum((x - m) ** 2 for x in col) / max(len(col), 1)
        means[j] = m
        stds[j] = max(math.sqrt(v), 1e-6)
    return means, stds


def standardize_apply(row: list[float], means: list[float], stds: list[float]) -> list[float]:
    return [row[0]] + [(row[j] - means[j]) / stds[j] for j in range(1, len(row))]


def smooth_samples_median(samples: list[tuple[float, float, float]], window: int = 3):
    """Apply a centered median filter of odd width `window` to (ts, x, y) to kill jitter spikes."""
    if window < 3 or len(samples) < window:
        return samples
    half = window // 2
    out = []
    for i in range(len(samples)):
        lo = max(0, i - half)
        hi = min(len(samples), i + half + 1)
        win = samples[lo:hi]
        out.append((
            samples[i][0],
            statistics.median(s[1] for s in win),
            statistics.median(s[2] for s in win),
        ))
    return out


def fit_ridge_regression(features: list[list[float]], targets: list[float], lam: float = 1e-2) -> list[float]:
    """
    Solve (X^T X + lam * I_reg) w = X^T y via Gauss-Jordan elimination (no intercept penalty).
    Stdlib-only so calibration math works everywhere.
    """
    n = len(features)
    p = len(features[0])
    # Build normal matrix A = X^T X + lam * I (skipping intercept index 0)
    a = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for row, y in zip(features, targets):
        for i in range(p):
            b[i] += row[i] * y
            ri = row[i]
            ai = a[i]
            for j in range(p):
                ai[j] += ri * row[j]
    for i in range(1, p):
        a[i][i] += lam

    # Gauss-Jordan elimination with partial pivoting
    aug = [a[i] + [b[i]] for i in range(p)]
    for col in range(p):
        pivot = max(range(col, p), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix while fitting calibration ridge regression.")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for r in range(p):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(p + 1)]
    return [aug[i][p] for i in range(p)]


def dot(w: list[float], x: list[float]) -> float:
    return sum(wi * xi for wi, xi in zip(w, x))


def auto_min_fix_ms(fps: float, min_frames: int = 3, floor_ms: float = 100.0, cap_ms: float = 250.0) -> float:
    """Compute a frame-rate-aware minimum fixation duration (~3 frames, clamped to [100, 250] ms)."""
    if fps <= 0:
        return 150.0
    return round(max(floor_ms, min(cap_ms, min_frames * (1000.0 / fps))), 1)


def cluster_fixations_idt(samples, dispersion_px: float = 90.0, min_duration_ms: float = 150.0):
    """
    I-DT (Identification by Dispersion-Threshold) fixation clustering.
    samples: list of (timestamp_ms, x_px, y_px) sorted by timestamp.
    Returns list of dicts: {timestamp_ms, x_px, y_px, duration_ms}.
    """
    fixations = []
    i = 0
    n = len(samples)
    while i < n:
        j = i
        while j < n and (samples[j][0] - samples[i][0]) < min_duration_ms:
            j += 1
        if j >= n:
            break

        def dispersion(window):
            xs = [s[1] for s in window]
            ys = [s[2] for s in window]
            return (max(xs) - min(xs)) + (max(ys) - min(ys))

        if dispersion(samples[i:j + 1]) <= dispersion_px:
            while j + 1 < n and dispersion(samples[i:j + 2]) <= dispersion_px:
                j += 1
            win = samples[i:j + 1]
            dur = max(win[-1][0] - win[0][0], min_duration_ms)
            cx = sum(s[1] for s in win) / len(win)
            cy = sum(s[2] for s in win) / len(win)
            fixations.append({
                "timestamp_ms": round(win[0][0], 1),
                "x_px": round(cx, 1),
                "y_px": round(cy, 1),
                "duration_ms": round(dur, 1),
            })
            i = j + 1
        else:
            i += 1
    return fixations


def _build_l2cs_extractor(weights_path: str | None, arch: str, device: str):
    """Lazy-load L2CS-Net Pipeline. Returns a callable frame_bgr -> (pitch, yaw) | None."""
    try:
        import torch
        from l2cs import Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependencies for --gaze-model l2cs. Install with:\n"
            "  pip install opencv-python numpy torch torchvision\n"
            "  pip install git+https://github.com/Ahmednull/L2CS-Net.git\n"
            "And download weights (e.g. L2CSNet_gaze360.pkl), then pass --l2cs-weights <path>."
        ) from exc

    if not weights_path:
        raise RuntimeError(
            "L2CS-Net requires --l2cs-weights <path/to/L2CSNet_gaze360.pkl>."
        )
    w_path = Path(weights_path)
    if not w_path.is_file():
        raise RuntimeError(f"L2CS-Net weights file not found: {w_path}")

    pipe = Pipeline(
        weights=w_path,
        arch=arch,
        device=torch.device(device),
    )

    def extract(frame_bgr):
        res = pipe.step(frame_bgr)
        if res is None or res.pitch is None or len(res.pitch) == 0:
            return None
        # Choose largest detected face when multiple are present
        idx = 0
        if getattr(res, "bboxes", None) is not None and len(res.bboxes) > 1:
            areas = [
                max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
                for b in res.bboxes
            ]
            idx = max(range(len(areas)), key=lambda k: areas[k])
        return float(res.pitch[idx]), float(res.yaw[idx])

    return extract, None


def _build_mediapipe_extractor():
    """Lazy-load MediaPipe FaceMesh iris landmarks. Returns callable frame_bgr -> (rx, ry) | None."""
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependencies for --gaze-model mediapipe. Install with:\n"
            "  pip install opencv-python mediapipe numpy"
        ) from exc

    LEFT_IRIS = (468, 469, 470, 471, 472)
    RIGHT_IRIS = (473, 474, 475, 476, 477)
    L_OUTER, L_INNER, L_TOP, L_BOT = 33, 133, 159, 145
    R_INNER, R_OUTER, R_TOP, R_BOT = 362, 263, 386, 374

    mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    def eye_ratio(lm, iris_ids, outer_i, inner_i, top_i, bot_i):
        ix = sum(lm[k].x for k in iris_ids) / len(iris_ids)
        iy = sum(lm[k].y for k in iris_ids) / len(iris_ids)
        ex_min = min(lm[outer_i].x, lm[inner_i].x)
        ex_max = max(lm[outer_i].x, lm[inner_i].x)
        ey_min = min(lm[top_i].y, lm[bot_i].y)
        ey_max = max(lm[top_i].y, lm[bot_i].y)
        rx = (ix - ex_min) / max(ex_max - ex_min, 1e-5)
        ry = (iy - ey_min) / max(ey_max - ey_min, 1e-5)
        return rx, ry

    def extract(frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0].landmark
        lrx, lry = eye_ratio(lm, LEFT_IRIS, L_OUTER, L_INNER, L_TOP, L_BOT)
        rrx, rry = eye_ratio(lm, RIGHT_IRIS, R_OUTER, R_INNER, R_TOP, R_BOT)
        # Mirror horizontally because webcam frames are unmirrored
        return 1.0 - (lrx + rrx) / 2.0, (lry + rry) / 2.0

    return extract, mesh.close


def collect_windows_sequential(
    cap,
    fps: float,
    windows: list[tuple[str, float, float]],
    extract_fn,
    total_frames_hint: int | None = None,
    desc: str = "Processing",
):
    """
    Decode the video sequentially from frame 0 in a single pass and collect
    (pos_ms, a, b) features for each named window (key, onset_ms, offset_ms).

    Sequential decoding avoids broken VP9 seeking in Chrome MediaRecorder WebM
    files that lack a cue table / duration header.
    """
    if not windows:
        return {}, 0, 0, 0.0
    import cv2
    max_end = max(off for _, _, off in windows)
    collected = {key: [] for key, _, _ in windows}
    frames_read = 0
    faces_detected = 0
    last_pos_ms = 0.0

    total_est = total_frames_hint if (total_frames_hint and total_frames_hint > 0) else None
    pbar = None
    try:
        from tqdm import tqdm
        pbar = tqdm(total=total_est, desc=desc, unit="frame")
    except ImportError:
        pass

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if frames_read > 0 and pos_ms <= 0:
            pos_ms = frames_read * (1000.0 / fps)
        last_pos_ms = pos_ms
        frames_read += 1

        # Only run the gaze model if this frame falls inside at least one window
        active = [key for key, on, off in windows if on <= pos_ms <= off]
        if active:
            ab = extract_fn(frame)
            if ab is not None:
                faces_detected += 1
                for key in active:
                    collected[key].append((pos_ms, ab[0], ab[1]))

        if pbar is not None:
            pbar.update(1)
            if frames_read % 25 == 0:
                pbar.set_postfix(faces=faces_detected, refresh=False)
        elif frames_read % 25 == 0:
            if total_est:
                pct = min(100, int(100 * frames_read / total_est))
                filled = int(24 * pct / 100)
                bar = "#" * filled + "-" * (24 - filled)
                print(f"\r  {desc}: [{bar}] {pct:3d}% ({frames_read}/{total_est} frames, {faces_detected} faces)", end="", flush=True)
            else:
                print(f"\r  {desc}: {frames_read} frames read ({faces_detected} faces)", end="", flush=True)

        if pos_ms > max_end + 500.0:
            break

    if pbar is not None:
        pbar.close()
    else:
        print()

    return collected, frames_read, faces_detected, last_pos_ms


def extract_fixations_from_video(
    session: dict,
    video_path: Path,
    out_csv: Path,
    report_json: Path,
    gaze_model: str,
    l2cs_weights: str | None,
    l2cs_arch: str,
    device: str,
    cal_model: str,
    ridge_lambda: float,
    dispersion_px: float,
    min_fix_ms: float | None,
    smooth_window: int,
    drift_correct: bool,
) -> tuple[int, dict | None]:
    """
    Extract gaze features per calibration dot, validation dot, and ad trial.
    Fits a 2nd-order ridge regression calibrator on the 9 calibration dots and
    evaluates pixel error on the 5 validation dots.
    """
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for --extract-gaze. Install with: pip install opencv-python numpy"
        ) from exc

    if gaze_model == "l2cs":
        extract_fn, cleanup_fn = _build_l2cs_extractor(l2cs_weights, l2cs_arch, device)
    else:
        extract_fn, cleanup_fn = _build_mediapipe_extractor()

    vp = session.get("viewport") or {"width": 1920, "height": 972}
    vw, vh = float(vp["width"]), float(vp["height"])
    rec_start_epoch = (session.get("recording") or {}).get("recording_start_epoch_ms")
    pid = session["participant_id"]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        if cleanup_fn:
            cleanup_fn()
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or float((session.get("recording") or {}).get("frame_rate") or 30.0)
    cal = session.get("calibration") or {}
    cal_report = None
    wx, wy = None, None
    f_means, f_stds = None, None

    try:
        # Build all time windows up front and decode the video once sequentially
        windows = []
        cal_keys = []
        val_keys = []
        trial_keys = []

        if cal.get("completed") and cal.get("calibration_points"):
            settle = float(cal.get("settle_ms", 400.0))
            for pt in cal["calibration_points"]:
                on, off = pt.get("rec_onset_ms"), pt.get("rec_offset_ms")
                if on is None or off is None:
                    continue
                key = f"cal_{pt['index']}"
                windows.append((key, float(on) + settle, float(off)))
                cal_keys.append((key, pt))
            for pt in cal.get("validation_points") or []:
                on, off = pt.get("rec_onset_ms"), pt.get("rec_offset_ms")
                if on is None or off is None:
                    continue
                key = f"val_{pt['index']}"
                windows.append((key, float(on) + settle, float(off)))
                val_keys.append((key, pt))
        elif gaze_model == "l2cs":
            raise RuntimeError(
                f"Session {pid} has no completed calibration. L2CS-Net pitch/yaw requires calibration "
                "points to map gaze angles to screen pixels. Re-run with calibration enabled in runner.html "
                "or use --gaze-model mediapipe for uncalibrated testing."
            )

        fix_ms_cfg = float(session.get("fixation_ms", 1000.0))
        for trial in session["trials"]:
            onset_ms = trial.get("rec_onset_ms")
            offset_ms = trial.get("rec_offset_ms")
            if onset_ms is None and rec_start_epoch is not None and trial.get("stim_onset_epoch_ms"):
                onset_ms = float(trial["stim_onset_epoch_ms"]) - float(rec_start_epoch)
                offset_ms = float(trial["stim_offset_epoch_ms"]) - float(rec_start_epoch)
            if onset_ms is None or offset_ms is None:
                continue
            key = f"trial_{trial['trial_index']}"
            windows.append((key, float(onset_ms), float(offset_ms)))
            fix_key = f"fix_{trial['trial_index']}"
            if drift_correct:
                # Settled portion of the center fixation cross (+) just before stimulus onset
                f_on = max(0.0, float(onset_ms) - min(fix_ms_cfg, 1000.0))
                f_off = max(f_on + 50.0, float(onset_ms) - 50.0)
                windows.append((fix_key, f_on, f_off))
            trial_keys.append((key, fix_key, trial, float(onset_ms)))

        rec_dur_ms = (session.get("recording") or {}).get("duration_ms")
        frame_count_prop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count_prop > 0:
            total_frames_hint = frame_count_prop
        elif rec_dur_ms and fps > 0:
            total_frames_hint = int(round((float(rec_dur_ms) / 1000.0) * fps))
        else:
            total_frames_hint = None

        collected, frames_read, faces_detected, last_pos_ms = collect_windows_sequential(
            cap, fps, windows, extract_fn,
            total_frames_hint=total_frames_hint,
            desc=f"{pid} ({gaze_model})",
        )
        eff_fps = (frames_read / (last_pos_ms / 1000.0)) if (frames_read > 1 and last_pos_ms > 0) else fps
        eff_min_fix_ms = min_fix_ms if min_fix_ms is not None else auto_min_fix_ms(eff_fps)
        print(
            f"  [{pid}] decoded {frames_read} frames @ {eff_fps:.1f} fps, "
            f"detected face in {faces_detected} active-window frames, "
            f"min_fix_ms={eff_min_fix_ms}"
            + (" (auto)" if min_fix_ms is None else " (manual)")
        )

        if cal_keys:
            cal_feats, cal_tx, cal_ty = [], [], []
            cal_debug = []
            for key, pt in cal_keys:
                samples = collected.get(key) or []
                if not samples:
                    continue
                med_a = statistics.median(s[1] for s in samples)
                med_b = statistics.median(s[2] for s in samples)
                cal_feats.append(build_cal_features(med_a, med_b, cal_model))
                cal_tx.append(float(pt["x_px"]))
                cal_ty.append(float(pt["y_px"]))
                cal_debug.append({
                    "index": pt["index"],
                    "target_px": [pt["x_px"], pt["y_px"]],
                    "n_samples": len(samples),
                    "median_pitch_yaw": [round(med_a, 4), round(med_b, 4)],
                })

            min_pts = 3 if cal_model == "linear" else 6
            if len(cal_feats) >= min_pts:
                f_means, f_stds = standardize_fit(cal_feats)
                cal_feats_s = [standardize_apply(r, f_means, f_stds) for r in cal_feats]
                wx = fit_ridge_regression(cal_feats_s, cal_tx, lam=ridge_lambda)
                wy = fit_ridge_regression(cal_feats_s, cal_ty, lam=ridge_lambda)

                val_errors = []
                val_details = []
                for key, pt in val_keys:
                    samples = collected.get(key) or []
                    if not samples:
                        continue
                    med_a = statistics.median(s[1] for s in samples)
                    med_b = statistics.median(s[2] for s in samples)
                    fv = standardize_apply(build_cal_features(med_a, med_b, cal_model), f_means, f_stds)
                    px = max(0.0, min(vw, dot(wx, fv)))
                    py = max(0.0, min(vh, dot(wy, fv)))
                    err = math.hypot(px - float(pt["x_px"]), py - float(pt["y_px"]))
                    val_errors.append(err)
                    val_details.append({
                        "index": pt["index"],
                        "target_px": [pt["x_px"], pt["y_px"]],
                        "predicted_px": [round(px, 1), round(py, 1)],
                        "error_px": round(err, 1),
                        "n_samples": len(samples),
                        "median_pitch_yaw": [round(med_a, 4), round(med_b, 4)],
                    })

                cal_report = {
                    "participant_id": pid,
                    "gaze_model": gaze_model,
                    "cal_model": cal_model,
                    "calibrated": True,
                    "frames_read": frames_read,
                    "faces_detected": faces_detected,
                    "effective_fps": round(eff_fps, 2),
                    "min_fix_ms_used": eff_min_fix_ms,
                    "num_cal_points_used": len(cal_feats),
                    "num_val_points_used": len(val_errors),
                    "mean_error_px": round(statistics.mean(val_errors), 1) if val_errors else None,
                    "median_error_px": round(statistics.median(val_errors), 1) if val_errors else None,
                    "max_error_px": round(max(val_errors), 1) if val_errors else None,
                    "calibration_points": cal_debug,
                    "validation_points": val_details,
                }
                report_json.parent.mkdir(parents=True, exist_ok=True)
                report_json.write_text(json.dumps(cal_report, indent=2), encoding="utf-8")
            else:
                cal_report = {
                    "participant_id": pid,
                    "gaze_model": gaze_model,
                    "cal_model": cal_model,
                    "calibrated": False,
                    "frames_read": frames_read,
                    "faces_detected": faces_detected,
                    "reason": f"only {len(cal_feats)} valid calibration points (need >= {min_pts})",
                }
                report_json.parent.mkdir(parents=True, exist_ok=True)
                report_json.write_text(json.dumps(cal_report, indent=2), encoding="utf-8")

        rows = []
        cx_screen, cy_screen = vw / 2.0, vh / 2.0
        for key, fix_key, trial, onset_ms in trial_keys:
            t_idx = int(trial["trial_index"])
            raw = collected.get(key) or []

            # Per-trial drift correction using the center fixation cross (+) right before the ad
            drift_dx, drift_dy = 0.0, 0.0
            if drift_correct and wx is not None and wy is not None:
                fix_raw = collected.get(fix_key) or []
                if len(fix_raw) >= 3:
                    med_fa = statistics.median(s[1] for s in fix_raw)
                    med_fb = statistics.median(s[2] for s in fix_raw)
                    ffv = standardize_apply(build_cal_features(med_fa, med_fb, cal_model), f_means, f_stds)
                    fx_pred = dot(wx, ffv)
                    fy_pred = dot(wy, ffv)
                    raw_dx = fx_pred - cx_screen
                    raw_dy = fy_pred - cy_screen
                    if abs(raw_dx) <= 350.0 and abs(raw_dy) <= 350.0:
                        drift_dx, drift_dy = raw_dx, raw_dy
                        print(f"    T{t_idx} drift correction: dx={-drift_dx:+.0f}px, dy={-drift_dy:+.0f}px ({len(fix_raw)} fix-cross frames)")
                    else:
                        print(f"    T{t_idx} drift correction SKIPPED (outlier dx={-raw_dx:+.0f}px, dy={-raw_dy:+.0f}px, {len(fix_raw)} fix-cross frames)")

            samples = []
            for pos_ms, a, b in raw:
                if wx is not None and wy is not None:
                    fv = standardize_apply(build_cal_features(a, b, cal_model), f_means, f_stds)
                    gx = dot(wx, fv) - drift_dx
                    gy = dot(wy, fv) - drift_dy
                else:
                    # Uncalibrated MediaPipe fallback
                    gx = a * vw
                    gy = b * vh
                gx = max(0.0, min(vw, gx))
                gy = max(0.0, min(vh, gy))
                epoch_ts = (
                    float(rec_start_epoch) + pos_ms
                    if rec_start_epoch is not None
                    else pos_ms - float(onset_ms)
                )
                samples.append((epoch_ts, gx, gy))

            if smooth_window >= 3:
                samples = smooth_samples_median(samples, window=smooth_window)

            for fx in cluster_fixations_idt(samples, dispersion_px=dispersion_px, min_duration_ms=eff_min_fix_ms):
                rows.append({
                    "participant_id": pid,
                    "trial_index": t_idx,
                    "x_px": fx["x_px"],
                    "y_px": fx["y_px"],
                    "duration_ms": fx["duration_ms"],
                    "timestamp_ms": fx["timestamp_ms"],
                })
    finally:
        cap.release()
        if cleanup_fn:
            cleanup_fn()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["participant_id", "trial_index", "x_px", "y_px", "duration_ms", "timestamp_ms"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return len(rows), cal_report


def read_fixation_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description="Batch-process Attention Prediction Transfer Across Languages sessions and run analyze_gaze.py.")
    parser.add_argument("--dir", required=True, help="Directory containing *_session.json (and optional videos/fixations)")
    parser.add_argument("--fixations-dir", default=None, help="Optional separate folder for *_fixations.csv (default: same as --dir)")
    parser.add_argument("--out", default=str(ROOT / "experiment" / "gaze_metrics.csv"), help="Output gaze metrics CSV path")
    parser.add_argument("--merged-fixations", default=None, help="Where to save merged fixations CSV (default: <out_dir>/all_fixations.csv)")
    parser.add_argument("--min-valid", type=float, default=0.40, help="Forwarded to analyze_gaze.py")
    parser.add_argument("--extract-gaze", action="store_true", help="If a session lacks fixations CSV, extract from its webcam video")
    parser.add_argument("--gaze-model", choices=("l2cs", "mediapipe"), default="l2cs", help="Gaze estimator for --extract-gaze (default: l2cs)")
    parser.add_argument("--l2cs-weights", default=None, help="Path to L2CS-Net weights (.pkl), e.g. models/L2CSNet_gaze360.pkl")
    parser.add_argument("--l2cs-arch", default="ResNet50", help="L2CS-Net backbone architecture (default: ResNet50)")
    parser.add_argument("--device", default="cpu", help="PyTorch device for L2CS-Net (default: cpu; e.g. cuda:0)")
    parser.add_argument("--cal-model", choices=("linear", "poly2"), default="linear", help="Calibration mapping (default: linear — much more stable on 9 dots)")
    parser.add_argument("--ridge-lambda", type=float, default=0.5, help="Ridge regularization on standardized features (default: 0.5)")
    parser.add_argument("--dispersion-px", type=float, default=180.0, help="I-DT dispersion threshold in px (for --extract-gaze; default: 180 for webcam)")
    parser.add_argument("--min-fix-ms", type=float, default=None, help="Minimum fixation duration in ms (default: auto from measured video FPS, ~3 frames clamped to 100-250 ms)")
    parser.add_argument("--smooth-window", type=int, default=3, help="Odd median smoothing window in frames before I-DT (default: 3; 0 disables)")
    parser.add_argument("--no-drift-correct", action="store_true", help="Disable automatic per-trial fixation-cross drift correction")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be processed without writing files")
    args = parser.parse_args()

    session_dir = Path(args.dir).resolve()
    fix_dir = Path(args.fixations_dir).resolve() if args.fixations_dir else session_dir
    out_metrics = Path(args.out).resolve()
    merged_fix_path = (
        Path(args.merged_fixations).resolve()
        if args.merged_fixations
        else out_metrics.parent / "all_fixations.csv"
    )

    if not session_dir.is_dir():
        print(f"Error: directory not found: {session_dir}", file=sys.stderr)
        sys.exit(1)

    session_files = sorted(session_dir.glob("*_session.json"))
    if not session_files:
        print(f"No *_session.json files found in {session_dir}")
        sys.exit(0)

    print(f"Found {len(session_files)} session(s) in {session_dir}\n")
    print(f"{'Participant':<12} {'Grp':<4} {'Trials':<7} {'Comp':<7} {'Cal':<5} {'Video':<6} {'Fixations':<12} Status")
    print("-" * 92)

    merged_rows = []
    ready_sessions = 0
    has_timestamp = False

    for sf in session_files:
        with open(sf, encoding="utf-8") as f:
            sess = json.load(f)

        pid = sess["participant_id"]
        grp = sess["rotation_group"]
        trials = sess.get("trials", [])
        correct = sum(1 for t in trials if t.get("comprehension_correct"))
        comp_str = f"{correct}/{len(trials)}"
        cal_ok = "yes" if (sess.get("calibration") or {}).get("completed") else "no"

        video_path = find_video_file(sess, session_dir, sf)
        fix_path = find_fixations_file(sess, sf, fix_dir)
        status = ""

        if fix_path is None and args.extract_gaze and video_path is not None:
            stem_base = sf.stem.removesuffix("_session")
            target_fix = fix_dir / f"{stem_base}_fixations.csv"
            target_rep = fix_dir / f"{stem_base}_calibration_report.json"
            if args.dry_run:
                status = f"would extract ({args.gaze_model}) from {video_path.name}"
            else:
                try:
                    count, rep = extract_fixations_from_video(
                        sess, video_path, target_fix, target_rep,
                        args.gaze_model, args.l2cs_weights, args.l2cs_arch,
                        args.device, args.cal_model, args.ridge_lambda,
                        args.dispersion_px, args.min_fix_ms, args.smooth_window,
                        not args.no_drift_correct,
                    )
                    fix_path = target_fix
                    if rep and rep.get("mean_error_px") is not None:
                        status = f"extracted {count} fix ({args.gaze_model}, val err {rep['mean_error_px']} px)"
                    else:
                        status = f"extracted {count} fix ({args.gaze_model})"
                except RuntimeError as err:
                    print(f"\nError extracting gaze for {pid}:\n{err}", file=sys.stderr)
                    sys.exit(1)

        if fix_path is not None:
            rows = read_fixation_rows(fix_path)
            if rows and "timestamp_ms" in rows[0]:
                has_timestamp = True
            merged_rows.extend(rows)
            ready_sessions += 1
            fix_label = f"{len(rows)} rows"
            if not status:
                status = "ready"
        else:
            fix_label = "missing"
            if video_path is not None:
                status = "video found (pass --extract-gaze)"
            else:
                status = "needs *_fixations.csv"

        print(f"{pid:<12} {grp:<4} {len(trials):<7} {comp_str:<7} {cal_ok:<5} {'yes' if video_path else 'no':<6} {fix_label:<12} {status}")

    print("-" * 92)

    if args.dry_run:
        print("Dry run complete — no files written.")
        return

    if not merged_rows:
        print(
            "\n0 fixations extracted across processed sessions, so analyze_gaze.py was skipped.\n"
            "Check each *_calibration_report.json for frames_read, faces_detected, and reason."
        )
        return

    fieldnames = ["participant_id", "trial_index", "x_px", "y_px", "duration_ms"]
    if has_timestamp:
        fieldnames.append("timestamp_ms")

    merged_fix_path.parent.mkdir(parents=True, exist_ok=True)
    with open(merged_fix_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged_rows)

    print(f"\nMerged {len(merged_rows)} fixation rows from {ready_sessions}/{len(session_files)} session(s) -> {merged_fix_path}")

    cmd = [
        sys.executable,
        str(ANALYZE_SCRIPT),
        "--session", str(session_dir),
        "--fixations", str(merged_fix_path),
        "--out", str(out_metrics),
        "--min-valid", str(args.min_valid),
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
