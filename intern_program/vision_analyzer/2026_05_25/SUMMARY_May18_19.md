# Summary — May 18 vs May 19

## The program: same logic, de-branded only

`realsense_video_analyzer.py` (May 18) became `vision_analyzer.py` (May 19).
No detection logic or features changed. The diff is cosmetic:

| Item            | May 18                          | May 19                        |
|-----------------|---------------------------------|-------------------------------|
| Window title    | `RealSense - Cable Video Analyzer` | `Vision Analyzer`          |
| Prefs file      | `.realsense_analyzer_prefs.json`| `.vision_analyzer_prefs.json` |
| Mixin docstrings| "RealSense Cable Video Analyzer"| "Vision Analyzer"             |

- Mixins `flowchart_mixin.py`, `pipeline_ui_mixin.py`, `user_pipelines_mixin.py`
  are byte-identical between the two folders.
- `config.py`, `config_io_mixin.py`, `export_mixin.py`, `processing_mixin.py`
  differ only in docstrings / exported text — every "realsense" name removed.

Reason: the program analyzes any image or video, not only RealSense — so the
name no longer fit.

## What each folder adds around the program

### May 18 — `realsense/2026_05_18/` — cable detection
- `cable_detect_batch.py`, `cable_detect_v2.py`, `cable_detect_config.json`
  — red-cable batch detectors (v1 + v2) over the 17 recordings
- `analysis_recordings/` — cable-detection output videos / masks
- `CHANGES_May17_18.md` — Week 6/7 changelog
- `stress_test/`

### May 19 — `vision_analyzer/2026_05_19/` — examples & testing
- `build_examples.py` — wipes and rebuilds the full `example/` set, runs it all
- `example/` — 16 example scripts + data:
  - input modes: rgb_only, rgb_gray, gray, ir, both
  - `example_color_classify.py` — red / green / blue, which pixels
  - `example_detect_modes.py` — all 5 RGB detection modes
  - `example_yolo_focus.py` — YOLO: box an object, crop + zoom in (new)
  - `example_all_pipeline.py` — every pipeline stage at once
  - `example_1..7_*.py` — the 7 stock export examples
  - `configs/` (13 JSON), `test_images/`, `outputs/`, `stress_test/`
  - `README.txt`, `HOW_TO_USE.txt`
- `stress_test.py` + `edge_cases.py` — self-contained, no May-18 dependency
- `test_yolo_image.png` — real drone / T-hook frame for YOLO tests

## Test status (May 19, latest build)

`python build_examples.py` → **ALL 36 CHECKS PASSED**
- 36 builder checks
- stress test: 4 runs (max config + 3 random pipelines) — 52 checks each
- edge cases: 15 checks

## In short

May 19 = May 18's analyzer, de-branded, plus a complete example + test suite.
The cable-detection batch work stays in the May 18 folder.
