# 12-Jun **v4** — AUTOMATIC bar-pitch (YOLO-pose bar + cable detection)

> **v4 = v3 made automatic** (v3 is the manual tool = v1 + the marker toggle).
> The pitch maths is **exactly v3's** (`../v3/bar_pitch_manual.py`, imported),
> but the inputs that v3 asks you to click are now detected. Press **`k`** in
> the player to hide/shrink the L/M/R markers so they don't cover the cable.
> - the bar **L / M / R** come from a **YOLO-pose** keypoint model (**v6-2**),
> - the **cable touch points** come from the **GUI cable detection** (the same
>   `analyzer_pipeline_lib.py` + `analyzer_config.json` as `2026_06_01/v2`),
> - the 3 keypoints are forced **collinear** before the geometry.

## How it works (per frame)

1. **Bar by YOLO-pose.** `models/thook_keypoint_v6-2.pt` predicts 3 keypoints:
   **index 0 = Left end, 1 = Right end, 2 = Middle** (the middle is the bar's
   geometric centre — mean fraction **0.499** over the 1080 training labels, so
   `m_pos_frac = 0.5`).
2. **Collinear method ("move the point").** The real bar is straight, so the 3
   predicted points are projected onto their **best-fit line** (PCA / total
   least squares). This removes the across-bar prediction jitter and gives the
   clean collinear `L/M/R` the 3-point method needs. A light **EMA**
   (`pose.ema_alpha`) steadies them across frames.
3. **Cable by the GUI pipeline.** The cable mask = `pipe.final_mask(frame,
   key=cable_mask_key)` from `analyzer_pipeline_lib.py` + `analyzer_config.json`
   (tune it in the vision-analyzer GUI, exactly like `2026_06_01/v2`).
4. **Cable touches on the bar.** Scan along the bar; a run of columns with cable
   within `near_band_px` of the bar = one **touch**, placed at the cable's
   highest point (so the side panel shows how high the cable sits). Touches
   closer than `min_gap_px` merge.
5. **Same maths as v1.** `bar_geometry` → slope + depth tilt (from the 3 points
   + 185 mm, no depth sensor); `analyze_cable` → **pitch tilt (M)** and **pitch
   linear**; the **`1 px = X mm`** scale + the two local scales `L-M` / `M-R`;
   the perspective **mm-ruler**; the side panel. All drawn by v1's renderer.

## Run (conda env `intern_muroranIT_py312`)

```bash
python auto_bar_pitch.py 20260427_152214               # whole clip -> mp4 + csv + panels
python auto_bar_pitch.py 20260427_152214 --frame 1000  # one frame -> png + json
python auto_bar_pitch.py 20260427_152214 --interactive # live player (see controls below)
python run_batch.py                                    # every clip
```

**`--interactive` controls:** it **starts PLAYING** automatically (auto-advances
through the clip). **`SPACE`** = play / pause, **`n`** / **`b`** = step one
frame forward / back (pauses), **`k`** = L/M/R markers full → small → hidden,
**`i`** = hide / show the **description (HUD)**, **`t`** = hide / show **only the
top control banner** (separate), **`p`** = save the frame, **`q`** = quit.

**Layout (one compact row):** the annotated focus and the **clean FOCUS (no
mask / marks)** **side by side** · RAW + description on the right · side panel
(bottom). `k` hides the markers, `i` hides the description, `t` hides the top
banner.
The play/pause state and frame number are shown across the top of the window.
(`--interactive` needs a display; with none it falls back to single-frame.)

## Outputs (`outputs/`)

- `<name>_auto_barpitch.mp4` — the whole clip annotated (focused T-hook + bar +
  cable + ruler + side panel + HUD). Every frame is padded to one size.
- `<name>_auto_barpitch.csv` — per frame: `detected, pose_conf, bar_angle_deg,
  out_of_plane_deg, mm_per_px, n_touches, pitch_tilt_mm, pitch_linear_mm`.
- `<name>_panels/NNNNN.png` — a panel every `video.snapshot_every` frames.
- single-frame mode: `<name>_fNNNNN_auto.png` + `.json`.

## Config (`config.json`)

`pose` (model_path = **v6-2**, `conf`, `kpt_conf`, `ema_alpha`), `collinear`
(true), `cable` (`cable_mask_key`, `near_band_px`, `above_scan_px`,
`min_run_px`, `min_gap_px` + the GUI `config`), `bar_length_mm` (185),
`m_pos_frac` (0.5), `intrinsics`, `side_panel`, `zoom`, `display`, `video`.

The keypoint models were copied into `models/` as `thook_keypoint_<ver>.pt`
(v3 … v7); set `pose.model_path` to try another. Cable detection is tuned in
the GUI (`vision_analyzer/2026_06_02`) and saved to `analyzer_config.json`.

## Notes / limits

- A frame with **no confident pose** (T-hook out of view / extreme angle) is
  drawn as "no T-hook pose detected" and logged `detected=0`.
- The **tilt magnitude** is still a foreshortening signal (same as v1), so it is
  sensitive to a pixel or two of keypoint error; the 3-D length (185 mm) and the
  nearer end are robust, and the EMA + collinear projection steady it.
- Cable touches need the cable mask to actually cross the bar; tune the mask in
  the GUI (lower `S_min`/`V_min` to catch the desaturated cable over the green).
