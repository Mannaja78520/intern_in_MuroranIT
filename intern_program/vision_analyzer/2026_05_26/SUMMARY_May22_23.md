# Summary — May 22 vs May 23

The May 23 build is a YOLO-crop redesign. Everything else (PM steps, morph
chain, RGB / IR detection, branches, BG-sub, export, edge_cases, etc.) is
unchanged from May 22.

## Cosmetic identity

| Item           | May 22                                  | May 23                                  |
|----------------|-----------------------------------------|-----------------------------------------|
| Window title   | `Vision Analyzer (22 May)`              | `Vision Analyzer (23 May)`              |
| Prefs file     | `.vision_analyzer_2026_05_22_prefs.json`| `.vision_analyzer_2026_05_23_prefs.json`|
| Folder         | `vision_analyzer/2026_05_22/`           | `vision_analyzer/2026_05_23/`           |

## YOLO-crop redesign (the substantive change)

### 1. Zoom-through-pipeline semantics
- The `paste_back` checkbox is gone from the UI.
- When YC focus is on, the modified image is the UNION CROP of all
  detections — possibly zoomed by `zoom %`. The pipeline (PM → HSV/IR
  threshold → morph chain) then runs on THIS zoomed crop, NOT on the
  original full frame. Intermediate views (`rgb_step1`, etc.) stay at
  the zoomed size.
- At the very END of the main pipeline, the final `rgb_mask` /
  `ir_mask` is resized back to the original frame size and pasted at
  the union-box location. With YC1 + YC2 chained, the composite-back
  walks both stages in reverse so the final mask always lands in the
  source frame's coordinates.
- For branches, the per-detection full pipeline runs each crop's
  detection mask through the morph chain at zoomed size, then
  composites back to frame size.

### 2. No more black thumbnails
- The `yc_image` thumbnail view is now ALWAYS the source frame with
  YOLO boxes drawn on it — full RGB, always visible, regardless of
  mode. The pipeline still consumes the mode-specific output (focus
  union crop, subtract, box_only) — only the THUMBNAIL view differs.
- No-detection bypass passes the SOURCE frame through in every mode
  so YC thumbnails stay visible even when YOLO finds nothing.
- Flowchart YC nodes are CONDITIONAL — only added to the chart when
  the stage is actually enabled.

### 3. Per-detection raw / mask / overlay
Each YC stage publishes per-detection thumbnails so multi-detection
frames don't collapse into one union view:

| View                           | What it shows                                    |
|--------------------------------|--------------------------------------------------|
| `<prefix>_yc[2]_raw_<i>`       | original-box-size crop of the source             |
| `<prefix>_yc[2]_mask_<i>`      | detection mask cropped at this box               |
| `<prefix>_yc[2]_overlay_<i>`   | mask painted on raw (50/50 red blend)            |

Prefix is `rgb_yc`, `ir_yc`, or `up_<branch>`. Up to 3 detection slots per
stage; slots stay blank when YOLO finds fewer detections.

### 4. Flowchart layout
- Row 0 (RGB): `Input | HSV | H | S | V | HSV raw | YOLO | YC1 crop`
- After-PM row (RGB): `… m1 | m2 | hsv_mask | bgsub | mask_pre | YC2 input | YC2 crop`
- Per-detection band sits BELOW the post-pipeline row. One row per
  detection slot, three tiles each: `det<i> raw | det<i> mask | det<i> overlay`.
- IR mirrors RGB. IR's after-PM row is only reserved when IR YC2 is on.
- Branches: aggregate YC tiles sit on row 0 of the branch section; the
  per-detection band sits below the branch output.

### 5. Renumbering
After the 2 stale `Blur*` flowchart nodes were dropped on May 22:
- RGB labels run **1 – 13** contiguously (`1 Input`, `2 HSV colour`, …,
  `13 Detection`).
- IR labels run **14 – 22** (`14 IR input`, `15 Grayscale`, …,
  `22 Detection`).
No more missing-2 gap.

## File-level diff

| File                       | May 22 → May 23                                    |
|----------------------------|----------------------------------------------------|
| `processing_mixin.py`      | `_yolo_crop_apply` rewritten; per-det mask/overlay published; `_publish_main_per_det` helper added; `_yc2_input` views published |
| `flowchart_mixin.py`       | YC nodes conditional on stage enabled; per-det rows below section output; renumbered RGB/IR labels; renderer mapping for `yc[2]_raw/mask/overlay_<i>` info nodes |
| `user_pipelines_mixin.py`  | `paste_back` checkbox replaced with a static info label; per-det info nodes on branches; status string drops `paste=` field |
| `vision_analyzer.py`       | Title / prefs path bumped to 23 May                |
| `config.py`                | unchanged                                          |
| `config_io_mixin.py`       | unchanged                                          |
| `export_mixin.py`          | unchanged                                          |
| `pipeline_ui_mixin.py`     | unchanged from May 22's final state                |
| `build_examples.py`        | unchanged                                          |
| `edge_cases.py`            | unchanged                                          |
| `stress_test.py`           | unchanged                                          |

## What didn't change

- The two-stage YC architecture (Stage 1 before PM, Stage 2 after PM with
  its own class-tick set) — kept as-is.
- All four modes (`focus`, `subtract`, `box_only`, `none`) — kept.
- Per-class ticks (model-agnostic) — kept.
- Stage 1 before/after PM toggles (`yolo_crop_yolo_after_pm`,
  `yolo_crop_crop_after_pm`) — kept.
- Full per-detection pipeline (HSV/IR threshold + morph chain at zoomed
  resolution, composited back to frame size) — kept.

## In short

May 23 = May 22 with the YC stage redesigned: output is always
frame-sized, zoom applies to the per-detection pipeline (so the pipeline
sees the enlarged crop, then the result is composited back at the
original box size), no-detection no longer goes black, multi-detection
frames publish per-det raw / mask / overlay tiles, and the flowchart
only paints YC nodes when the corresponding stage is on.
