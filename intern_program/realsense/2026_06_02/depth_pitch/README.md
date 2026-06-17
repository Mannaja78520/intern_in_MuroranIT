# 2-Jun **depth_pitch** — Depth-Anything depth + this-method bar + V2 pitch

> Reworks `../../2026_06_01/depth_pitch/` with the changes you asked for:
> **why use the RealSense emitter at all — use Depth-Anything; find the bar
> with this method; and use the V2 method for the pitch.**

## What changed vs 1-Jun

| | 1-Jun | **2-Jun** |
|--|-------|-----------|
| Depth | RealSense **emitter** (only the 10 calibration stills; the thin rod = mostly **holes**) | **Depth-Anything-V2** (monocular, **dense on every frame**, fills the rod) |
| Metric | known bar length only | DA anchored to metric with **one** RealSense still: `disp = a/Z + b` (**R²≈0.98, ~24 mm err**) |
| Bar | bright silver crossbar in the YOLO box | **same method** (kept) |
| Pitch | a simple straddle test | **V2 `frontview_wraps`** (ported verbatim) + the V2 cable-over-green recovery |
| Extra | — | reads the camera **roll/pitch** from `orientation.json` and shows it |

Depth-Anything is not metric on its own, so we still use **one** RealSense
still to anchor the scale (fit `disp=a/Z+b`); after that every frame's depth
is DA. `--depth emitter` switches back to the raw RealSense depth for
comparison. The known bar length still sets the **mm/px** scale used for the
pitch.

## The five steps (each its own screenshot)

1. `01_yolo_thook.png` — YOLO T-hook box + its (foreground) depth + IMU roll/pitch
2. `02_depth_map.png` — **Depth-Anything metric depth** (dense, no holes) with the DA→metric fit quality
3. `03_bar_actual.png` — known length ÷ pixel length → **mm/px** + bar **slope** + DA depth **tilt**
4. `04_cable_color.png` / `05_cable_mog.png` — cable by colour (red HSV+LAB + over-green) and by MOG2
5. `06_pitch.png` — **V2 crossings → actual pitch (mm)**

## Run (conda env `intern_muroranIT_py312`)

```bash
python depth_pitch_analyzer.py 20260520_180258        # DA depth (default)
python depth_pitch_analyzer.py --depth emitter 20260520_180258
python run_batch.py                                    # all May-20
```

## Outputs (`outputs/<name>_…`)

`…_depth_pitch.mp4` (annotated clip), `…_steps/01..06_*.png` (+ `frames/`),
`…_summary.png` (2×2), `…_metric_model.json` (bar geometry, DA fit a/b/R²/err,
depths, tilt, IMU roll/pitch), `…_depth_pitch.csv`
(`frame,wraps,crossings,placed,pitch_px,pitch_mm,red_px,mog_px`).

## Results on the May-20 clips

- DA→metric fit is consistent: **R² 0.98–0.99, ~24 mm** error on every clip.
- Front clips (180258, 175944): bar ≈ 120 px, **bar depth ≈ 0.9–1.0 m**,
  slope ≈ −15°, DA depth-tilt ≈ 8–12° (now from dense DA, not extrapolated).
- **Pitch:** these clips are **single drapes** — the cable hangs over the
  top of the bar (no red *above* the bar within its span), so the V2 method
  correctly reports **PLACED/drape**, no wrap-to-wrap pitch (that needs ≥2
  crossings/wraps). On real multi-wrap footage the same code prints the
  pitch in mm = crossing-spacing × mm/px.
- Oblique clips: `20260520_180930` declines (set `bar.manual_endpoints` —
  read the two ends with `../point_inspector/`); `180606` finds a bar in an
  oblique pose.

## ⚠️ Set the real bar length

`analyzer_config.json → bar.length_mm` is a **placeholder (300 mm)** (flagged
in every screenshot/JSON). Set your measured value and flip
`length_is_placeholder` to `false` — every "actual mm" scales from it.

Shares the Depth-Anything model with `../../2026_06_01/depth_anything_test/`
via `da_depth.py`.
