# realsense

All programs that run on or process footage from the **Intel RealSense D435i** camera.
Each dated folder is a day's work; development is roughly sequential.

```
realsense/
├── example_test/          # Basic streaming / detection starter scripts
├── 2026_04_14 – 04_17/   # Tkinter live viewer (depth, HSV, background subtract, feature detect)
├── 2026_04_27/            # Tkinter recorder + review tool
├── 2026_04_29/            # First video analyzer prototype
├── 2026_05_02 – 05_17/   # Modular video analyzer GUI (mixin architecture, daily iterations)
├── 2026_05_18/            # Integrated cable detector v1/v2 + batch runner
├── 2026_05_20/            # Raw recorder, dataset capture, YOLO dataset prep
├── 2026_05_26/            # Refactored pipeline lib + cable wrap counter
├── 2026_05_27/            # Cable wrap counter v1-v7 comparison + daily/weekly reports
├── 2026_05_28/            # Wrap state analyzer + drone path overlay
├── 2026_05_29/            # Wrap state analyzers V9 – V17 (rapid iteration night)
├── 2026_06_01/            # Depth-pitch + point inspector + wrap analyzer v1/v2
├── 2026_06_02/            # Depth-Anything V2 integration + live analyzer
├── 2026_06_03/            # Live analyzer with hybrid bar finder
├── 2026_06_12/            # Bar-pitch tool v1 (manual) → v4 (auto, video)
├── 2026_06_16/            # Cable approach analyzer
└── 2026_06_17/            # REALTIME bar-pitch via live D435i  ← current
```

---

## example_test/

Minimal reference scripts — good starting points for new experiments.

| Script | Description |
|---|---|
| `realsense_color_detect.py` | Colour stream + HSV cable mask |
| `realsense_color_ir_detect.py` | Colour + IR streams simultaneously, separate BGSub on each |
| `realsense_video_save.py` | Save colour stream to `.avi` |
| `check_sensor.py` | Print all available streams and their resolutions |
| `example_run_all.py` | Run all examples in sequence |

---

## 2026_04_14 – 2026_04_17 — Tkinter live viewer

First GUI viewer with live RealSense streams.

| Date | Added |
|---|---|
| 04_14 | `realsense_tk.py` — colour + depth in Tkinter |
| 04_15 | `realsense_tk_video_add.py` — recording |
| 04_16 | Depth colourmap, background subtract, HSV tuning (`realsense_tk_background_subtract_hsv.py`) |
| 04_17 | Feature detector (`feature_detector.py`), local feature comparison |

---

## 2026_04_27 — Recorder

- `realsense_tk_record.py` — Tkinter GUI to start/stop recording to `.bag` or raw video
- `review_recording.py` — Playback and frame-step through recordings

---

## 2026_04_29 – 2026_05_17 — Video analyzer GUI (mixin architecture)

Gradual build-up of the main `realsense_video_analyzer.py`:

| Date | What changed |
|---|---|
| 04_29 | Monolithic first version |
| 05_02 – 05_07 | Split into mixin modules (`flowchart_mixin`, `pipeline_ui_mixin`, `user_pipelines_mixin`) |
| 05_08 | Added recordings management |
| 05_11 | Stability fixes |
| 05_12 – 05_14 | Added `analyzer_config.json` support |
| 05_15 – 05_16 | Two-version (V1/V2) split: V1 = stable, V2 = experimental |
| 05_17 | Added `config_io_mixin`, `export_mixin`, `processing_mixin`; example configs; export self-test |

The architecture was extracted into the standalone `vision_analyzer/` tool.

---

## 2026_05_18 — Integrated cable detection

- `realsense_video_analyzer.py` — full modular analyzer
- `cable_detect.py` / `cable_detect_v2.py` — HSV+IR cable detector, v2 adds morphology pipeline
- `cable_detect_batch.py` — batch process a folder of recordings
- `analysis_recordings/` — stored analysis outputs

---

## 2026_05_20 — Dataset capture

- `realsense_recorder_raw.py` — save raw colour+IR+depth frames to disk
- `ToTakeVideo_realsence.py` — record short clips for labelling
- `ToMakeImage_realsence.py` — capture still frames
- `yolo_dataset/` — captured frames organised for Roboflow upload

---

## 2026_05_26 — Pipeline library

- `analyzer_pipeline_lib.py` — exportable cable-mask pipeline (called by all later programs)
- `cable_wrap_counter.py` — first wrap counter using the pipeline lib
- `analyzer_config.json` — HSV config tuned for red cable

---

## 2026_05_27 — Cable wrap counter v1-v7

Seven versions of `cable_wrap_counter_vN.py` testing different detection and counting strategies.
Includes daily and weekly reports (`DAILY_REPORT_2026_05_27.md`, `WEEKLY_REPORT_v1_to_v7.md`)
and batch runners for each version.

---

## 2026_05_28 — Wrap state + drone path

- `wrap_process_analyzer.py` — 8-method wrap state classification (V8, the reference)
- `drone_path_analyzer.py` — overlays drone flight path on the wrap view
- `run_batch.py` — batch run over reference clip `20260427_152214`

---

## 2026_05_29 — Wrap state analyzers V9-V17

One night of rapid iteration.  Each version is a self-contained subfolder.

| Version | Key change |
|---|---|
| `v9/` | Yaw-90 axial projection, skeleton pitch, state machine |
| `v10/` | Skeleton-on-rotated fix, cable reconnect across bar, IR+RGB, GPU + threaded I/O |
| `v11/` | Two-plane L-shape side view |
| `v12/` | Depth-fusion `depth_fusion_v2.py` — single seamless image from real depth |
| `v13/` | **Dual-YOLO** (RGB+IR both 100% hit rate), empirical IR→RGB alignment, unified 2D 2-plane |
| `v14/` | Two clean architectural pictures per frame (front T + side L), per-frame cable detect |
| `v15/` | Real 3-D T-hook from May-20 depth scan, proper T-shape front + side (not L) |
| `v16/` | T-hook-as-feature (V15 template), view classifier FRONT/SIDE/ANGLED, cable optical flow |
| `v17/` | Bar-in-crop scale fix, skeleton+pitch back, 6-signal wrap_confidence ensemble |

---

## 2026_06_01 — Depth pitch + point inspector

| Subfolder | Description |
|---|---|
| `v1/` | Non-rotated front-view wrap analyzer, drape→PLACED state, box+bar anti-shake |
| `v2/` | Smooth skeleton with directional gap-bridging |
| `depth_pitch/` | Bar metric from known length → mm/px scale, cable crossing pitch in mm |
| `point_inspector/` | Mouse → 3-D distance, interactive + headless demo |
| `depth_anything_test/` | Depth-Anything-V2 feasibility test (relative depth only, can't resolve thin cable) |

---

## 2026_06_02 — Depth-Anything integration

Anchors Depth-Anything-V2 relative disparity to metric via one RealSense still (R²≈0.98, ~24 mm error).

| Subfolder | Description |
|---|---|
| `depth_pitch/` | DA depth + bright-crossbar bar + ported V2 front-view wraps pitch |
| `point_inspector/` | DA video player (slider+play/pause), mouse→metric 3-D |
| `live_analyzer/` | ONE interactive program: T-shape from depth + cable mask/bar/wraps + live cursor 3-D |
| `da_depth.py` | Shared DA depth helper (loaded by all three subfolders) |

---

## 2026_06_03 — Live analyzer (hybrid bar finder)

Copy of 2-Jun live_analyzer with improved bar detection:

- `bar_finder` default = **HYBRID** (v2 line angle + depth-trimmed endpoints) — rotation-tolerant, rejects background
- `m` key cycles hybrid / depth / v2-line mode
- `BarLowpass` EMA + deadband anti-shake (`l` key)

---

## 2026_06_12 — Bar-pitch measurement tool

| Version | Description |
|---|---|
| `v1/` | **Manual** — click L / R / M + cable crossing points; geometry computes pitch in mm |
| `v2/` | **Auto** YOLO-pose bar keypoints + GUI cable detection; clip → MP4 + CSV |
| `v3/` | Auto v2 with collinear keypoint projection fix |
| `v4/` | Auto v3 + batch runner `run_batch.py` — **production video-file version** |

Bar length is 185 mm.  Middle keypoint (M) is physically at 0.5 fraction of the bar.

---

## 2026_06_16 — Cable approach analyzer

Detects when the drone-cable is approaching the T-hook bar (pre-wrap phase).

- `cable_approach_analyzer.py` — main program
- `cable_detector.py` — cable mask + proximity logic (from v4)
- `v2/` — improved approach classifier

---

## 2026_06_17 — Realtime bar-pitch (current)

**`realtime_detection/realtime_bar_pitch.py`** — live D435i version of the 12-Jun V4 bar-pitch tool.

| File | Description |
|---|---|
| `realtime_bar_pitch.py` | Self-contained: YOLO-pose + cable pipeline + RealSense loop |
| `config.json` | Bar length, model path, cable config, display sizes |
| `analyzer_pipeline_lib.py` | Cable detection pipeline (copy from v4) |
| `analyzer_config.json` | HSV config for red cable detection |

Controls: `SPACE` freeze · `s`/`p` save · `k` markers · `i` desc · `t` top-bar · `q` quit

---

## Environment

```bash
# Option A — conda (recommended)
conda activate intern_muroranIT_py312

# Option B — any Python 3.12 env with the required packages
pip install ultralytics opencv-python numpy pyrealsense2
```

## Reference images

`color_raw_*.png` / `ir_raw_*.png` — still frames captured from the D435i for pipeline tuning.
