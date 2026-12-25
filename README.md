# Attention Prediction Transfer Across Languages

> **University Project** — *Elective in AI* course, Academic Year **2026/2027** (Project code: **`PRS09`**)

An end-to-end bilingual eye-tracking benchmark investigating whether computational attention models (visual baselines, dedicated saliency, and multimodal vision-language models) trained or prompted on one language generalize to translated advertisements in a held-out language — and how much of any shift comes from **language** versus **layout**.

The study uses **8 magazine advertisements** crossed across **2 languages** (`English`, `Italian`) and **2 layouts** (`matched`, `alt`) = **32 stimuli**, with a counterbalanced 4-group Latin-square design so each participant views every ad **once only**.

The recordings of the partecipants are kept private for privacy concerns, so no experimental data are provided other the ones of the first subject, myself.

### AI Usage
The 8 ads were extracted from the **AdGaze-3500** dataset but reproducted as closely as possible with **Nano Banana 3**, since the study needed ADs that could have their language and layout altered.
All needed code was vibe-coded with **Gemini Neon** and **Helium**, to make the focus of the project only the process itself.
The functionalities were refined with user-guided inspection and interaction, to make sure the project runs as intended.
Experiments were done manually, but data are not provided for privacy concerns

---

## Repository Structure

```text
EAI_Human_Gaze/
├── ads/                         # Editable HTML ad templates
├── assets/                      # Product & background images
├── data/
│   └── translations.json        # Paired EN / IT ad copy
├── stimuli/
│   ├── png/                     # Rendered 32 stimuli (ad_id × lang × layout)
│   ├── aoi/                     # Corresponding AOI bounding boxes (*_aoi.json)
│   └── qc_summary.csv           # Area, character, word & line count stats
├── experiment/
│   ├── runner.html              # Browser experiment runner (camera, calibration, trials, recording)
│   └── questions.js             # Bilingual comprehension questions
├── predictions/                 # Precomputed model predictions (dwell_share per region)
│   ├── predictions_area_pos.csv
│   ├── predictions_typography_aware.csv
│   ├── predictions_deepgaze_iie.csv
│   ├── predictions_qwen25vl.csv
│   ├── qwen25vl_raw_logs.jsonl  # Prompts and raw VLM outputs
│   └── saliency/                # Raw saliency maps (.npy)
├── colab/                       # Notebooks & bundles for GPU inference
├── scripts/
│   ├── export_stimuli.py        # Render PNG stimuli & AOI annotations
│   ├── predict_baselines.py     # Area/position & typography-aware baselines
│   ├── predict_deepgaze.py      # DeepGaze IIE saliency predictions
│   ├── process_sessions.py      # Batch L2CS-Net/MediaPipe gaze extraction + calibration
│   ├── analyze_gaze.py          # Map fixations to AOIs & compute gaze metrics
│   └── evaluate_transfer.py     # Compare human gaze against model predictions & shifts
├── recordings/                  # Participant session outputs (*_session.json, *_trials.csv, *_video.webm)
└── evaluation/                  # Generated Section 4 evaluation tables
```

---

## Models Evaluated

1. **Area & Position Baseline** (`predictions_area_pos.csv`) — Predicts attention solely from region area and screen location.
2. **Typography-Aware Baseline** (`predictions_typography_aware.csv`) — Incorporates region area, character count, and line count.
3. **DeepGaze IIE** (`predictions_deepgaze_iie.csv`) — Dedicated visual saliency model summed within each AOI.
4. **Qwen2.5-VL** (`predictions_qwen25vl.csv`) — Multimodal vision-language model prompted identically across languages (raw prompts and outputs logged in `predictions/qwen25vl_raw_logs.jsonl`).

---

## End-to-End Workflow

### 1. Run the Experiment (Collect Participant Data)

Start a local web server from the repository root (webcam APIs require `localhost` or HTTPS):

```bash
python3 -m http.server 8000
```

Open **`http://localhost:8000/experiment/runner.html`** in Chrome (recommended).

**Per-participant steps:**
1. Enter the **Participant ID** (`P01`, `P02`, `P03`, `P04`, …). The **Rotation Group** (`0–3`) is locked and automatically assigned from the participant number so conditions stay balanced across every 4 participants.
2. Fill in native language, vision correction, and self-reported English/Italian proficiency.
3. Click **Toggle Fullscreen** (recommended so display geometry is identical across participants).
4. Open **Camera Setup Check** and verify:
   - Bright, even front-facing lighting (minimize glare on glasses).
   - Participant sits **~45–50 cm** from the screen, eyes centered horizontally and vertically.
   - Keep head steady during the session (move only eyes).
5. Click **Looks Good → Instructions**, then **Start Calibration & Experiment**:
   - **9 blue calibration dots** (3×3 grid) + **5 green validation dots** are shown while recording starts automatically.
   - Each ad is displayed for **10 seconds** preceded by a **1-second center fixation cross (`+`)**, followed by one comprehension question in the same language.
6. On the completion screen, save **all 3 files** into `recordings/`:
   - `PXX_gY_video.webm` *(auto-downloads)*
   - `PXX_gY_session.json` *(click **Download Session JSON**)*
   - `PXX_gY_trials.csv` *(click **Download Trial Log CSV**)*

> **Recommended sample size:** Aim for **24–32 valid participants** (multiples of 4 to preserve exact Latin-square balance). Recruit ~20–25% extra to allow exclusions based on calibration error or tracking quality.

---

### 2. Extract Gaze & Compute AOI Metrics

`scripts/process_sessions.py` scans `recordings/` for `*_session.json` + `*_video.webm` pairs, runs **L2CS-Net** gaze estimation with:
- single-pass sequential WebM decoding (with `tqdm` progress bar),
- standardized **linear ridge regression** calibrated on the 9 dots,
- 5-point validation error reporting (`*_calibration_report.json`),
- automatic **per-trial fixation-cross drift correction**,
- 3-frame median smoothing and **frame-rate-aware `min_fix_ms`** (`~3` frames, clamped to `100–250 ms`),

and then automatically invokes `scripts/analyze_gaze.py` to produce `experiment/gaze_metrics.csv`.

#### Option A: Run on Google Colab (Recommended — Free T4 GPU)

1. Open [Google Colab](https://colab.research.google.com/) and select **Runtime → Change runtime type → T4 GPU**.
2. Install dependencies:
   ```python
   !pip install -q opencv-python numpy
   !pip install -q git+https://github.com/Ahmednull/L2CS-Net.git
   ```
3. Upload the files into Colab's `/content/` folder using this structure (or mount Google Drive with the same layout):
   ```text
   /content/                        # main exposed folder
   ├── L2CSNet_gaze360.pkl          # Downloaded from the L2CS-Net README
   ├── recordings/
   │   ├── P01_g0_session.json
   │   ├── P01_g0_trials.csv
   │   └── P01_g0_video.webm
   ├── scripts/
   │   ├── analyze_gaze.py
   │   └── process_sessions.py
   ├── stimuli/
   │   └── aoi/                      # All 32 *_aoi.json files
   ```
4. Run the pipeline:
   ```python
   !python3 scripts/process_sessions.py \
     --dir recordings \
     --extract-gaze \
     --l2cs-weights /content/L2CSNet_gaze360.pkl \
     --device cuda:0 \
     --out experiment/gaze_metrics.csv
   ```

#### Option B: Run Locally (Python 3.11 / 3.12)

```bash
python3.11 -m venv .venv-gaze
source .venv-gaze/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python numpy
pip install git+https://github.com/Ahmednull/L2CS-Net.git

# Download L2CSNet_gaze360.pkl to models/L2CSNet_gaze360.pkl, then:
python scripts/process_sessions.py \
  --dir recordings \
  --extract-gaze \
  --l2cs-weights models/L2CSNet_gaze360.pkl \
  --device cpu \
  --out experiment/gaze_metrics.csv
```

#### Useful `process_sessions.py` flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--dir` | required | Folder containing `*_session.json` and `*_video.webm` files |
| `--extract-gaze` | off | Extract fixations from videos when no `*_fixations.csv` exists |
| `--gaze-model` | `l2cs` | `l2cs` (L2CS-Net) or `mediapipe` (lightweight CPU fallback) |
| `--cal-model` | `linear` | `linear` (stable on 9 dots) or `poly2` |
| `--dispersion-px` | `180.0` | I-DT spatial dispersion threshold (px) |
| `--min-fix-ms` | `auto` | Auto-computed from video FPS (~3 frames, `100–250 ms`) |
| `--smooth-window` | `3` | Median smoothing window in frames before I-DT (`0` disables) |
| `--no-drift-correct` | off | Disable per-trial fixation-cross drift correction |
| `--min-valid` | `0.40` | Min fraction of exposure time on stimulus before flagging `poor_tracking_trial=1` |
| `--dry-run` | off | Inspect sessions without running inference or writing files |

*(If you already have fixations from an external eye tracker as `<pid>_g<group>_fixations.csv`, place them in `recordings/` and run `process_sessions.py` without `--extract-gaze`.)*

---

### 3. Evaluate Model Transfer

Once `experiment/gaze_metrics.csv` is generated, run:

```bash
python3 scripts/evaluate_transfer.py \
  --human experiment/gaze_metrics.csv \
  --preds predictions \
  --out-dir evaluation
```

This generates **5 CSV reports** in `evaluation/`:
- **`absolute_errors.csv`** — `mae`, `rmse`, and `pearson_r` per `model_name × language` (`en`, `it`, `all`).
- **`region_errors.csv`** — `mae` and signed bias (`pred - obs`) per `model_name × language × region`.
- **`shift_errors.csv`** — Matched-layout `EN → IT` shift prediction error and direction accuracy.
- **`layout_shift_eval.csv`** — Language-held-fixed layout shift (`matched → alt`) comparison.
- **`participant_variation.csv`** — Human `dwell_share` `mean`, `std`, `min`, `max`, and `n_participants` per cell.

The console summary also prints overall `EN → IT` shift direction accuracy plus one **example HIT** and one **example MISS** ad for reporting.

---

## Quality Control Guidelines

- **Calibration check:** Inspect `recordings/*_calibration_report.json` after each session. As a rule of thumb for webcam-only L2CS-Net tracking, sessions with `mean_error_px ≤ ~150 px` and a wide `pitch`/`yaw` span (`≥ 0.35 rad`) provide reliable region-level gaze data.
- **Re-processing existing videos:** Delete the old `*_fixations.csv` and `*_calibration_report.json` files before re-running `process_sessions.py` with new parameters.
- **Never fixated vs. poor tracking:** `analyze_gaze.py` keeps `never_fixated` separate from `poor_tracking_trial`, and `evaluate_transfer.py` automatically excludes `poor_tracking_trial = 1`.
