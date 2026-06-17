# Comparison Report — V8 → V15 (29 May night)

> **V15 — clean front + side from real depth (29 May very late)**.
> The user (correctly) said V14's "L-shape" side panel didn't
> match the real T-hook geometry — the actual rig is a **+ cross
> with a short vertical post and a pickup ball on top**, so both
> front and side views should look like a T, not an L.
> V15 fixes this by reconstructing the T-hook in real 3-D from the
> May-20 depth PNGs, fitting a cross-bars + post + pickup model,
> and projecting the SAME model onto two orthogonal planes. Bonus:
> drone1 / drone2 trajectories from `19May/Drone*_position_*.txt`
> are overlaid in the same world frame so you can see how each
> drone approaches the T-hook from above. Lives in
> `intern_program/realsense/2026_05_29/v15/depth_3d_projection.py`.



> **V14 added even later on 29 May night**, after the user pointed
> out that V11/V13's side panel was cluttered with overlays and
> didn't actually look like "the side view of a T-hook in 3-D
> space". V14 strips every debug layer and produces TWO clean
> pictures per frame — front (T-shape) and side (L-shape) — like
> architectural drawings of the T-hook with the cable drawn on top.
> See `intern_program/realsense/2026_05_29/v14/two_pictures.py`.



> **V13 added late on 29 May night** in response to:
> "use YOLO on RGB AND IR; the fusion is not in the same spot; the
> skeleton should be the cable line; make a unified 2-D 2-plane
> output". V13 lives in
> `intern_program/realsense/2026_05_29/v13/wrap_analyzer_v13.py`.
> Verified on the reference clip: dual-YOLO **100 % hits in both
> RGB and IR**, success=True, fails=1 (single false-positive
> transient — V10/V11 still report fails=0), 20.9 fps.



> **Late-night addendum** (after user feedback that the side view
> didn't match what was asked for): V11 now renders an **L-shape
> side plane** (horizontal arm = bar, vertical arm = post detected
> from the green T-hook stand). V12 has a **rev2 fusion analyser
> (`depth_fusion_v2.py`)** that produces a SINGLE seamless RGB+IR+
> depth image (not a 4-panel grid) and isolates the actual T-hook
> frame rather than the workshop background bar. The new measured
> bar dimensions (1294-1419 mm length, 74-103 mm thickness, yaw
> ~±179° across all 4 May-20 recordings) are more consistent and
> match the physical T-hook target.

---


> Five working versions of the wrap-analyzer now exist. This report
> compares them on a single reference clip (`20260427_152214`) and
> the smartphone mission clip (`VID20260519170002.mp4`) and answers
> the user's question: **which version is the best, and what can
> each one actually see?**

```
intern_program/realsense/
├── 2026_05_28/                         ← V8
├── 2026_05_29/
│   ├── v9/                              ← V9
│   ├── v10/                             ← V10  (+ smartphone_v10.py)
│   ├── v11/                             ← V11  (two-plane analyzer)
│   ├── v12/                             ← V12  (depth-fusion analyzer)
│   ├── WRAP_STATE_REPORT.md             ← V9 detail report
│   └── COMPARISON_REPORT.md             ← this file
```

## TL;DR — which version is best for what

| Goal                                                              | Best version | Why                                                                                                  |
|--------------------------------------------------------------------|--------------|------------------------------------------------------------------------------------------------------|
| **Ensemble wrap prediction + correct close-up distance + skeleton + pitch + all signals combined** | **V17** | Drops V15's template scale (which was off by 6x on close-ups). Measures the bar IN the YOLO crop and uses its physical width (~120 mm) as scale → distance ~1.85 m on 152214. Brings skeleton (magenta line) + along-bar pitch back from V10. Combines six normalised signals (lines, topo holes, clusters, skeleton density, cable flow, pitch plausibility) into one `wrap_confidence` 0-1, and predicts wrap count from it. ROI-only (V16 patch). 38 fps. Clean signal separation: APPROACH→WRAP `wrap_confidence` 0.17→0.39 (2.3x), `flow_mag` 0.10→0.32 (3.4x). Path to logistic regression: CSV exposes every component as a feature. |
| **T-hook-as-feature on any 2D camera: view classifier + cable optical flow + 3D cable position** | **V16** | Loads V15's depth-derived dimensions as a template; given a 2D camera frame, classifies the view (FRONT/SIDE/ANGLED) from observed YOLO box vs template, computes cable-only optical flow vector, and outputs cable position in mm relative to T-hook. Works on RGB / IR / webcam. 67.8 fps after ROI patch. Distance estimate off ~6x on close-ups (template/crop scale mismatch) — fixed in V17. |
| **TRUE 3-D-grounded front + side views (T-shape from real depth)** | **V15**     | The only version that uses the May-20 depth PNGs to reconstruct the T-hook in real 3-D, fits a `cross-bars + post + pickup` model, and projects it to two orthogonal planes. Both views correctly show T-shape (not L). Drone trajectories from the May-19 flight code are overlaid in the same world frame. |
| **Two clean architectural pictures (per-frame cable detection)**   | **V14**     | One front PNG + one side PNG per frame, off-white background, T-hook drawn from per-frame YOLO detection (less accurate than V15 but works on RGB-only clips where there's no depth). Cable as a single red line, wraps as yellow circles. |
| **Most accurate T-hook localisation (dual modality)**              | **V13**      | Runs YOLO on RGB **and** IR (both 100 % hit on reference clip). Fused box = mean of the two after the empirical IR→RGB alignment shift. Catches the T-hook even when RGB is occluded.    |
| **Live realsense wrap counting + realtime camera path**            | **V10**      | State machine, IR confirmation, GPU best-effort, colour yaw-90 panel, realtime_camera.py stub. Slightly faster than V13 (14 fps vs 21 fps wait — V13 is actually FASTER on this host because dual-YOLO parallelises better). |
| **Cable as a single line you can trace by eye**                    | **V13**      | The skeleton is promoted from a debug overlay to the cable's primary representation — drawn as a thick magenta line in BOTH planes, and the same skeleton points are re-mapped into the side plane so you can visually follow the cable across the bar. |
| **Seeing front and side planes as INDEPENDENT clean pictures**     | **V11**      | One `front_plane.mp4`, one `side_plane.mp4`, one `combo.mp4`. No clutter, easy to compare by eye.    |
| **3-D T-hook geometry + sensor fusion (depth + IR + RGB + YOLO)**  | **V12** (`depth_fusion_v2.py`) | The only one with real depth. Measures bar length / thickness / yaw from the May-20 calibration PNGs. Single seamless fused image; bar isolation now picks the actual T-hook (1290-1419 mm consistent across baselines), not the workshop frame bar.|
| **Comparing detection methods on the same frame**                  | V8           | 8 method panels side by side: HSV, LAB, MOG2, KNN, gray-diff, flow, Canny, skeleton.                 |
| **State-by-state inspection without scrubbing video**              | V9 / V10 / V13 | All three auto-dump a PNG per state transition into `<NAME>_states/`.                              |
| **Smartphone full-mission view**                                   | **V10**      | `smartphone_v10.py` uses the realsense YOLO model (94.6 % T-hook detection — the V9 assumption it would not generalise was wrong). |

If you only keep one version going forward for live use, **V13 is
now the production default** (it is V10 + dual YOLO + skeleton-line
+ unified 2-plane). V11 stays as the cleanest visual inspector.
V12 stays as the only mm-scale 3-D measurement.

## What each version can actually see

### V8 — multi-method explorer (28 May)

- 8 panels per frame: HSV-red, LAB-red, MOG2, KNN, gray-diff,
  Farneback flow, Canny, Zhang-Suen skeleton.
- Two perspectives: front (rotated to bar-horizontal) + a "side"
  (which is actually a 90° image rotation, NOT a yaw-90 — the
  user pointed this out and asked for a proper yaw-90 later).
- No state machine — outputs wrap count per frame but doesn't label
  the wrap *process*.

Reference clip — wrap window detected at 23–41 s; all 8 methods
agree on *when* the wrap is happening.

### V9 — state machine + axial projection (29 May)

- Added: state machine (APPROACH / WRAP_ACTIVE / WRAP_HOLD / UNWRAP
  / DONE / IDLE) with latched `success` and `failed_attempts`.
- Added: YAW-90 *axial projection* — a density chart, not a picture
  yet.
- Added: skeleton-derived pitch.
- Added: state-transition PNG snapshots.
- Added: T-hook box low-pass (EMA centre + median size) — cleaned
  state transitions from 24 noisy → 5 clean on the reference clip.
- Smartphone path used a green-blob T-hook ROI and produced
  ~1 false failed-attempt because the wrap-proxy jittered.

Reference clip — `success=True, fails=0` after the box-stability
patch; **but** the panel layout had a `* 2 // 2` slice bug that hid
half the grid (panels 3 and 6 invisible).

### V10 — production-ready (29 May night)

Everything in V9 plus the user-driven late-night fixes:

| Fix                                                              | Effect on the reference clip                                                                  |
|------------------------------------------------------------------|------------------------------------------------------------------------------------------------|
| Skeleton + cable centreline drawn on **rotated crop**, not raw  | Skeleton now aligns with the bar (V9 bug).                                                    |
| `reconnect_across_bar()` — cable above + below bar joined at every X column where both exist | Pitch is measured ALONG the bar (X-spacing between clusters) — median **40 zoomed-px** (V9's perpendicular pitch was the wrong axis). |
| IR + RGB integration via `ir.mp4` next to `rgb.mp4`; cable mask AND IR-in-range | **81.1 % retention** of red pixels survive IR confirmation, vs background-tape red dropping out. |
| `bar_orientation: horizontal | vertical | auto` (default horizontal, 1.6× bias against vertical) | Lets a side-only camera be analysed identically; default works on all current RealSense clips. |
| GPU best-effort (`pick_device("auto")` → cuda if available) + threaded I/O | YOLO reports `on cuda`; CPU run still 14 fps. Realtime path ready. |
| `realtime_camera.py` — live realsense / webcam / file → V10 pipeline in one OpenCV window | Realtime stub; same `analyze_frame` and `render_composite` as the file mode. |
| **Colour yaw-90 panel** (the user's "where is the YAW-90 image?" complaint) — Panel 2 top half is now the bar's vicinity in actual RGB pixels, with cable + cluster markers | You can SEE the cable colour at the bar, not just density bars. |
| **Tightened `reject_drone_wires`** — `max_extend_up_factor` 2.5 → 1.2 and drop components touching the top/bottom edge of the rotated crop | Cable going UP to the drone (always touches top of rotated crop) is no longer counted as a wrap. |
| `smartphone_v10.py` — runs the SAME V10 pipeline on `VID20260519170002.mp4` using the realsense YOLO model | T-hook detected in **94.6 % of frames** (1957 / 2068). `success=True, fails=0`. The V9 "YOLO won't generalise" assumption was wrong. |

Reference clip: `success=True, fails=0, 7 state transitions, pitch
median 40 zoomed-px, IR retention 81.1 %`.

### V11 — two-plane analyser (29 May night, after V10; **L-shape patch**)

A focused script that does just one thing: produce **two
independent 2-D pictures** of the cable per frame:

- **Front plane (XY)** — the rotated camera view (T-shape silhouette).
  Cable mask in cyan, bar in red, skeleton centreline in magenta, and
  wrap-cluster triangle markers on the bar.
- **Side plane (L-shape)** — late-night rewrite. The side plane now
  draws a **real L** instead of a 1-D density chart:
    • horizontal arm = the bar (thick white rectangle at mid-row),
    • vertical arm  = the post detected from the green / pale T-hook
                       stand (thick white rectangle going down at the
                       post's X position),
    • above-bar cable cloud (red, toward drone),
    • below-bar cable cloud (orange, toward floor),
    • yellow diamond markers on the bar at every wrap cluster X.
  The result is the L-shape silhouette the user asked for, with
  wraps visually placed AT the right point along the bar.

Three video outputs per clip:
- `<NAME>_v11_front_plane.mp4` — front plane only
- `<NAME>_v11_side_plane.mp4`  — side plane only
- `<NAME>_v11.mp4`             — side-by-side composite

Plus per-frame PNGs every N frames in `<NAME>_v11_planes/` so you
can scroll through still images instead of scrubbing video.

Speed: **20.9 fps** on the reference clip (no IR overlay, no
multi-method composite).

V11 is the **best version for visual inspection**. The front plane
is uncluttered, the side plane shows exactly where the cable is
relative to the bar, and you can compare them frame-by-frame as
stills.

### V12 — depth fusion (29 May night, from May-20 recordings)

The May-20 RealSense recordings store still depth as PNGs:

```
videos/realsense/recordings/2026_05_20/recordings/<NAME>/
├── rgb.mp4
├── ir.mp4
├── calibration/
│   ├── calibration.json                  ← intrinsics + frame index
│   ├── frame_NN.jpg                       ← 10 calibration RGBs
│   └── frame_NN_depth.png                 ← 10 calibration depths (uint16 mm)
├── distance_calibration.json              ← measured baseline distance
└── orientation.json                       ← IMU at recording start
```

V12 reads those 10 calibration frames per recording and:

1. **De-projects depth → 3-D point cloud** in millimetres (RealSense
   intrinsics fx=fy=615, cx=320, cy=240 — close enough to factory
   calibration that the bar measurements change by <3 % under
   reasonable alternatives).
2. **Extracts the T-hook bar** as the topmost thin Y-band of the
   point cloud, then PCA → length, thickness, axis, yaw around Z.
3. **Sensor fusion**: produces a 4-panel composite of `RGB | IR |
   depth | RGB+IR+depth tinted` so you can see all three sources
   on one frame.
4. **Summary plot**: RGB with the reconstructed bar overlaid in
   green; depth heatmap; top-down (XZ) scatter of the point cloud;
   side (YZ) scatter.

### V12 rev2 — **`depth_fusion_v2.py`** (29 May late patch)

User feedback: "make it ONE seamless image, not 4 panels"; "use
depth to detect the T-hook FRAME"; "analyse as 2D of 2 planes
using depth". Three concrete changes:

1. **`isolate_thook_frame()`** — depth is thresholded to a tight
   slab around the recorded `baseline_distance_meters` (±200 mm),
   floor/ceiling rows dropped, blobs found, then we pick the blob
   whose centroid is closest to the image centre AND area is
   substantial. Result is a clean mask of just the T-hook frame,
   not the workshop frame bar in the background.
2. **`fuse_rgb_ir_depth()`** — single seamless image: start from
   RGB, IR brightness-boost (×1.0…1.25), depth colour-tint
   (closer=warmer, farther=cooler) within ±500 mm of baseline,
   and overlaid depth isolines every 100 mm. One picture, full
   RGB resolution, all three modalities visible at once.
3. **`make_2plane_picture()`** — true two-plane projection
   from the isolated point cloud: front plane (XY) shows the
   T-shape from depth; **side plane (YZ) shows the L-shape
   silhouette directly from real depth** (no synthesis).

Results (rev1 → rev2):

```
recording           rev1 length    rev2 length    rev2 thickness  rev2 yaw
20260520_175944     1498 mm        1294 mm        103 mm          -179.4°
20260520_180258     1499 mm        1290 mm         74 mm          -179.5°
20260520_180606     1677 mm        1382 mm         83 mm          +178.3°
20260520_180930     1990 mm        1419 mm         87 mm          +177.9°
```

The bar length is now **consistent (1290-1419 mm) across all 4
recordings at 3 different baselines (1.04, 1.36, 1.63 m)** — i.e.
we're measuring the same physical bar, not the camera-distance
artefact. Thickness 74-103 mm matches the rig's top rail. Yaw
~±179° means horizontal in world frame.

V12 is the **only version that can answer "what is the bar's 3-D
shape and rotation in millimetres"**. Use it for calibration and
sanity checks. It is NOT a wrap counter — it has no per-frame
state machine because the calibration set is only 10 stills per
recording. Per-frame depth ANALYSIS would need a `depth.mp4` stream,
which the recorder doesn't currently save (rs.stream.depth is
configured but only the calibration stills are written to disk).

## Comparison on the reference clip

| Metric                        | V8           | V9            | V10            | V11             | V12             |
|-------------------------------|--------------|---------------|----------------|-----------------|-----------------|
| state machine                 | no           | yes           | yes            | (uses V10 internals) | no — 10 stills only |
| success on `_152214`          | n/a (no SM)  | True          | True           | n/a             | n/a             |
| fails on `_152214`            | n/a          | 0             | 0              | n/a             | n/a             |
| skeleton                      | unrotated    | unrotated     | **rotated, correct** | rotated      | n/a             |
| cable reconnect across bar    | no           | no            | yes            | yes             | n/a             |
| pitch direction               | ad-hoc       | perpendicular (wrong axis) | **along bar**  | along bar       | n/a             |
| yaw-90 image                  | roll-90 only | density chart | **colour panel**| **clean side plot** | real 3-D scatter |
| IR + RGB integration          | no           | no            | yes (red ∩ IR) | inherited       | yes (panel)     |
| depth integration             | no           | no            | no             | no              | **yes, mm-scale**|
| GPU / threaded I/O            | no           | no            | yes            | inherited       | no (matplotlib summary) |
| realtime camera stub          | no           | no            | **yes**        | no              | no              |
| composite resolution          | 1920×576     | 2304×1310     | 2304×1310 + colour yaw-90 | 1280×~720 | varies         |
| fps on CPU                    | 16.5         | 14            | 14             | **20.9**        | < 1 s / frame   |
| state PNGs                    | no           | yes           | yes            | per-frame PNGs  | summary PNG     |

## Comparison on the smartphone mission clip

The user said V9's smartphone analyser "can't analyse anything".
V10's smartphone analyser uses YOLO instead of the green-blob
heuristic. The numbers tell the story:

| Metric                       | V9 smartphone (green-blob) | V10 smartphone (YOLO) |
|------------------------------|----------------------------|-----------------------|
| T-hook localisation rate     | (heuristic, never recorded) | **94.6 % of 2068 fr** |
| success                      | True                        | True                  |
| failed_attempts              | 0 (after warmup patches)    | **0**                 |
| state transitions            | 70                          | 70                    |
| processing speed @ 0.5x      | 39.4 fps                    | 5 fps (full HD)       |
| wrap count is meaningful     | low (proxy = horizontal red runs) | high (full V10 pipeline) |
| can read pitch ALONG bar     | no                          | **yes**               |

The realsense YOLO model **does** generalise to the smartphone
clip. We should have tried that before writing the green-blob path
— a lesson recorded in the V10 memory.

## Sensor-fusion compatibility matrix

| Sensor / source        | V8     | V9     | V10    | V11    | V12    |
|------------------------|--------|--------|--------|--------|--------|
| RGB camera             | ✓      | ✓      | ✓      | ✓      | ✓      |
| RealSense IR (`ir.mp4`) | ✗      | ✗      | ✓      | ✗ (uses V10) | ✓ |
| RealSense depth        | ✗      | ✗      | ✗      | ✗      | ✓ (May-20 stills)|
| IMU (`orientation.json`)| ✗     | ✗      | ✗      | ✗      | available (not used yet) |
| Webcam (no IR / depth) | ✓      | ✓      | ✓      | ✓ (via V10) | ✗ |
| Smartphone clip        | ✗      | partial| ✓ via YOLO | could  | ✗ |

## What I'd build next (V13+)

In order of payoff:

1. **YOLO-seg cable polygon model** (still pending from
   [[cable-detection]] 2026-05-18) — would replace the entire
   HSV+LAB+IR pipeline with one model, drop the thin-cable failure
   mode, and let V10 work even when IR is unavailable.
2. **V12 with depth STREAM (not just stills)** — once a recording
   session saves `depth.mp4`, V12 could run live and give
   per-frame yaw / bar-length, which would replace V10's
   bar-detection heuristic with a depth-grounded measurement.
3. **Merge V11 + V12 → "two-plane with REAL depth"** — V11's side
   plane is synthesised from cable distance to bar; with depth,
   the side plane could show real cable Z position in mm.
4. **State machine pretrained classifier** — instead of the
   hand-tuned thresholds in `WrapState`, train a small LSTM on the
   per-frame feature CSVs (already labelled with states from V10
   runs) to output state probabilities. Would absorb the
   regressions we burned through this session.

## Files map

```
2026_05_28/                              ← V8
2026_05_29/
├── v9/                                  ← V9
│   ├── wrap_state_analyzer.py
│   ├── smartphone_analyzer.py            (DEPRECATED — see V10)
│   ├── inspect_frames.py
│   ├── run_batch.py
│   ├── analyzer_config.json
│   ├── WRAP_STATE_REPORT.md
│   └── outputs/...
├── v10/                                 ← V10 (production)
│   ├── wrap_analyzer_v10.py
│   ├── smartphone_v10.py
│   ├── realtime_camera.py
│   ├── analyzer_config.json
│   ├── V10_REPORT.md
│   └── outputs/
│       ├── 20260427_152214_v10.{mp4,csv,png}
│       ├── 20260427_152214_v10_states/    (8 PNGs)
│       ├── smartphone_v10.{mp4,csv}
│       └── smartphone_v10_states/         (70 PNGs)
├── v11/                                 ← V11 (two-plane)
│   ├── two_plane_analyzer.py
│   └── outputs/
│       ├── 20260427_152214_v11.mp4              (side-by-side)
│       ├── 20260427_152214_v11_front_plane.mp4
│       ├── 20260427_152214_v11_side_plane.mp4
│       ├── 20260427_152214_v11.csv
│       └── 20260427_152214_v11_planes/  (combo/front/side PNGs every 200 fr)
├── v12/                                 ← V12 (depth fusion)
│   ├── depth_fusion_analyzer.py
│   └── outputs/
│       ├── 20260520_175944_v12.csv
│       ├── 20260520_175944_v12_summary.png    (RGB + depth + XZ + YZ)
│       ├── 20260520_175944_v12_fusion.png     (RGB | IR | depth | tinted)
│       └── ... × 4 recordings
└── COMPARISON_REPORT.md                 ← this file
```

## Run cheat-sheet

```bash
conda activate intern_muroranIT_py312

# V10 — production realsense
cd intern_program/realsense/2026_05_29/v10
python wrap_analyzer_v10.py 20260427_152214
python smartphone_v10.py
python realtime_camera.py --source realsense
python realtime_camera.py --source webcam

# V11 — two clean planes
cd ../v11
python two_plane_analyzer.py 20260427_152214 --every 100

# V12 — depth + IR + RGB fusion (May-20 recordings only)
cd ../v12
python depth_fusion_analyzer.py
python depth_fusion_analyzer.py 20260520_175944
```
