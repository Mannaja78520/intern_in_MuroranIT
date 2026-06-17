# 1-Jun **depth_pitch** — depth + detection → actual bar & actual wrap pitch

> **First of the two 1-Jun folders.** Answers the question: *can we fuse the
> RealSense **depth** with our **detection** to get the depth of the T-hook
> and its bar, the **actual** bar (we already know the bar's real length),
> the cable (colour **or** MOG), and — what we didn't have before — the
> **actual pitch** of the cable wraps in millimetres?*

## The idea

Each RealSense recording stores ten **aligned still pairs** in
`calibration/`: `frame_NN.jpg` (colour) + `frame_NN_depth.png` (16-bit
depth in **millimetres**, registered to the colour pixels). The moving
`rgb.mp4` has no per-frame depth, but the rig and the camera are static
within a recording, so the geometry measured on the stills holds for the
whole clip. The pipeline is five steps, **each saved as its own
screenshot**:

| Step | What | Screenshot |
|------|------|-----------|
| 1 | **YOLO** → the T-hook box; read its **depth** from the depth still | `01_yolo_thook.png` |
| 2 | Aligned **depth** map; read the bar / junction depth | `02_depth_map.png` |
| 3 | **ACTUAL bar**: known length ÷ pixel length → **mm/px** scale + bar **slope**; depth across the bar → out-of-plane **tilt** | `03_bar_actual.png` |
| 4 | **Cable** by **colour** (red HSV+LAB) and by **MOG2** | `04_cable_color.png`, `05_cable_mog.png` |
| 5 | Where the cable **crosses the bar** → spacing × mm/px = **actual pitch (mm)** | `06_pitch.png` |

## Run (conda env `intern_muroranIT_py312`)

```bash
python depth_pitch_analyzer.py 20260520_180258   # one recording
python depth_pitch_analyzer.py                    # batch all May-20
python run_batch.py                               # same, 180258 first
```

Only the **May-20** recordings carry depth stills, so those are the inputs.

## Outputs (`outputs/<name>_…`)

- `…_depth_pitch.mp4` — the whole clip annotated: bar axis + slope, cable
  (red = colour, cyan outline = MOG), crossing markers, and a HUD with the
  T-hook depth, scale, slope, depth tilt and the actual pitch.
- `…_steps/01..06_*.png` — the six step screenshots above, plus
  `…_steps/frames/` (a panel every `video.snapshot_every` frames).
- `…_summary.png` — steps 1 / 2 / 3 / 5 tiled into one page.
- `…_metric_model.json` — the calibrated geometry (bar endpoints, mm/px,
  depths, tilt, confidence).
- `…_depth_pitch.csv` — per frame: `n_crossings, cross_px, pitch_px,
  pitch_mm, cable_color_px, cable_mog_px`.

## ⚠️ Set the real bar length

Every "actual" number is scaled by the **physical bar length**. Until you
set it, `analyzer_config.json → bar.length_mm` is a **placeholder (300 mm)**
and the screenshots/JSON say so. Edit it to your measured value and set
`bar.length_is_placeholder` to `false`.

## What it found on the May-20 clips

- Bar auto-detects cleanly on the **front-facing** clips (`20260520_180258`,
  `20260520_175944`): bar ≈ 120 px, **junction depth ≈ 815 mm** (depth
  scatter ≈ 1 mm), image slope ≈ −15°.
- The silver rod is thin/reflective so **most rod pixels are depth holes** —
  only the green post/junction returns depth. The bar **depth** is therefore
  reliable, but the endpoint depths → **out-of-plane tilt** and
  **3-D length** are *extrapolated* from the junction and flagged
  `depth_confidence: low` in the JSON and screenshots.
- These clips are **single drapes**: the cable crosses the bar at **one**
  point, so `n_crossings` is 0–1 and there is **no wrap-to-wrap pitch** to
  report (pitch needs ≥ 2 crossings). On footage with multiple wraps the
  same code prints the pitch in mm directly. The crossing test ("cable both
  above and below the bar") is what locates each wrap.

## Tuning / limits (all in `analyzer_config.json`)

- **Oblique views** (`20260520_180930`, partly `20260520_180606`): the bar
  auto-detector either declines (clear message) or locks onto a background
  extrusion. Read the two bar ends with the **point_inspector** (Folder 2)
  and paste them into `bar.manual_endpoints` to override.
- Cable mask: `cable_color` (red HSV + LAB-a) and `cable_mog` (MOG2);
  `cable_mog.combine` picks `color` / `mog` / `or` / `and` for the crossing
  mask.
- Crossing/pitch sensitivity: `pitch.cross_band_px`, `near_band_px`,
  `min_gap_px`, `min_run_px`.
- Intrinsics (`intrinsics`) are the D435i 640×480 colour values V15 used.

See also **`../point_inspector/`** (Folder 2) — the hand-driven probe that
reads depth/3-D at any pixel and is the easiest way to get
`bar.manual_endpoints`.
