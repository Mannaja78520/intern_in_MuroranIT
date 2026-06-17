# Summary — May 20 vs May 22

These are different programs in different folders. May 20 is RealSense
capture work; May 22 is the Vision Analyzer with the YOLO-crop feature.

| Item        | May 20                                       | May 22                                          |
|-------------|----------------------------------------------|-------------------------------------------------|
| Folder      | `intern_program/realsense/2026_05_20/`       | `intern_program/vision_analyzer/2026_05_22/`    |
| Purpose     | Capture / build a YOLO dataset from RealSense| Run image / video pipelines + YOLO crop / zoom  |
| Lives on    | RealSense hardware (`pyrealsense2`)          | Any image / video (no camera dependency)        |
| Code size   | 3 scripts, ~1 035 lines total                | 11 modules, ~15 127 lines total                 |
| Output      | recordings + labelled JPGs in `yolo_dataset/`| Mask / detection videos + exportable configs    |

## May 20 — RealSense capture tools

`realsense/2026_05_20/`

- `realsense_recorder_raw.py` (431 lines) — Tk dashboard that opens the
  RealSense pipeline, previews RGB + IR + depth, and records raw streams
  into `recordings/<timestamp>/`.
- `ToTakeVideo_realsence.py` (508 lines) — YOLO dataset capture system.
  Aligns IR + depth to RGB, reads live depth, supports live state-tag
  annotation (`WRAPPED` / `APPROACHING`) via keypress, multithreaded
  disk writes via `Queue`, IMU sync (pitch / roll), and 10-sample
  depth calibration at startup. Output goes to `yolo_dataset/<session>/`.
- `ToMakeImage_realsence.py` (96 lines) — post-process step: walks each
  session folder under `yolo_dataset/`, decodes captured streams, and
  writes per-frame JPGs ready for YOLO labelling.
- `recordings/` — 4 raw recording sessions from May 20 (17:59–18:09).
- `yolo_dataset/` — 3 capture sessions + a startup `calibration_*`
  per-pixel depth set.

All three scripts depend on `pyrealsense2`. They run on the RealSense
camera in front of the user; without the device they cannot start.

## May 22 — Vision Analyzer with YOLO crop

`vision_analyzer/2026_05_22/`

Same mixin architecture as May 19 (PM steps + morph chain + RGB / IR
detection + branches + BG-sub + flowchart + export). May 22 adds the
two-stage YOLO crop feature on top.

- `vision_analyzer.py` (3 394 lines) — main UI, title `Vision Analyzer
  (22 May)`, prefs `.vision_analyzer_2026_05_22_prefs.json`. Composes
  the mixins below.
- `processing_mixin.py` (2 839 lines) — adds `_yolo_crop_apply` and
  per-detection HSV / IR threshold + composite-back pipeline.
- `user_pipelines_mixin.py` (1 483 lines) — adds
  `_new_yolo_crop_state_dict()`, branch-level `rec["yc2"]` for Stage 2,
  and `_build_yolo_crop_panel` that paints the same panel for both
  stages on either branches or the main pipeline.
- `flowchart_mixin.py` (1 713 lines) — flowchart adds YC thumbnails for
  Stage 1 / Stage 2 on RGB, IR, and every branch; 2 legacy `Blur*`
  nodes deleted and the numbering closed.
- `config_io_mixin.py` (646 lines) — serializes `yc2` sub-dicts and
  the four main YC dicts (`main_rgb_yc`, `main_ir_yc`,
  `main_rgb_yc2`, `main_ir_yc2`).
- `pipeline_ui_mixin.py` (1 588 lines) — picker dropdowns include the
  per-stage YC views (`*_yc_image`, `*_yc_boxes`, `*_yc2_image`,
  `*_yc2_boxes`); the obsolete `rgb_blur` / `ir_blur` raw aliases are
  pruned from the UI.
- `export_mixin.py` (2 294 lines) — unchanged from May 19, exports
  configs as runnable Python.
- `build_examples.py` / `edge_cases.py` / `stress_test.py` — example
  suite + 4 stress configs (max + 3 random) + 15 edge-case checks,
  same harness as May 19.
- `test_yolo_image.png` — drone / T-hook frame for YOLO smoke tests.

The YC pre-stage has 4 modes (focus / subtract / box_only / none), per-
class ticks, an internal zoom %, paste-back toggle, before / after-PM
position toggles, and on every branch a Stage 2 with its OWN class set
so the user can drill (e.g. crop to T-hook with Stage 1, then crop to
cable inside the T-hook with Stage 2).

## Relationship

May 20 *produces* the YOLO training dataset on the RealSense camera.
May 22's analyzer *consumes* those frames (or any video) and runs the
detection pipelines on them, using the YOLO weights trained from that
dataset (`models/drone_t_hook.pt`).

## What didn't carry over

May 20 cannot be opened in May 22 and vice versa — they're standalone
programs in different folders. They share only the RealSense / YOLO
project context.
