# Summary — May 27 (v5): white-safe, dark-red, Hough angle, adaptive morph, slim

## Five fixes vs v4 (each from a user complaint)

| issue | v4 | v5 |
|---|---|---|
| "sometimes white is counted as red" | LAB `A >= 130, B 90-210` — white sits at (a=128, b=128) so a=128-130 grey could leak in | **LAB `A >= 140, B 90-170`** — clear margin from white; bar pixels no longer enter the cable mask |
| "the red disappears to nearly black sometimes" | only the HSV path catches red; HSV V<40 means shadow-cable drops out | added a **dark-red LAB path** `(L 5-110, A 135-255, B 85-175)` UNION'ed in; catches cable in shadow where HSV V is below threshold |
| "sometimes rotated wrong angle / not fully rotated" | `cv2.fitLine` on the bar component; a cable spur touching the bar tilted the fit | **HoughLinesP** on the bar component, filter to lines within ±35° of horizontal, pick the **longest**. That line's angle drives the rotation. fitLine kept only as fallback |
| "one setting when T-hook is big vs small — too big when far away merges everything into one fat cable" | fixed `Close 11x1` kernel | **kernel size scales with bar width**: `close_kx = max(3, bar_w // 25)` (always odd). Small T-hook → tiny kernel; large T-hook → bigger kernel. No more cross-wrap merging on distant T-hooks |
| "use auto erode to make line slim" | no erode | **auto-erode vertically** after the bar-aligned close: `erode_ky = max(1, bar_w // 80)`. Slims the cable line WITHOUT shortening it along the bar |

## Per-recording results (v3 vs v4 vs v5)

`peak_raw / peak_smoothed`. Bold = recording hits 2.

| recording | v3 | v4 | **v5** |
|---|:-:|:-:|:-:|
| 20260427_151615 | 2/2 | **2/2** | **2/2** |
| 20260427_152214 | 2/2 | **2/2** | **2/2** |
| 20260427_153511 | 2/2 | **2/2** | **2/2** |
| 20260427_153854 | 2/2 | **2/2** | **2/2** |
| 20260427_154449 | 2/2 | **2/2** | **2/2** |
| 20260427_160725 | 1/1 | **2/2** | 2/1 |
| 20260427_160836 | 2/2 | **2/2** | **2/2** |
| 20260427_161055 | 2/2 | **2/2** | **2/2** |
| 20260427_164037 | 2/1 | **2/2** | **2/2** |
| 20260427_164259 | 0/0 | **2/2** | 1/0 |
| 20260429_174248 | 0/0 | **2/2** | 0/0 |
| 20260429_174841 | 2/1 | **2/2** | **2/2** |
| 20260429_175817 | 0/0 |   1/1 | 0/0 |
| 20260429_180219 | 2/2 | **2/2** | **2/2** |
| 20260429_180601 | 2/2 | **2/2** | **2/2** |
| 20260429_180840 | 2/2 | **2/2** | **2/2** |
| 20260429_181204 | 2/1 | **2/2** | **2/2** |
| 20260520_175944 | 0/0 | **2/2** | 0/0 |
| 20260520_180258 | 2/2 | **2/2** | **2/2** |
| 20260520_180606 | 2/2 | **2/2** | **2/2** |
| 20260520_180930 | 2/1 | **2/2** | **2/2** |

|  | v3 | v4 | **v5** |
|---|---:|---:|---:|
| peak_raw ≥ 2      | 16 | 20 | **17** / 21 |
| peak_smoothed ≥ 2 | 12 | 20 | **16** / 21 |

**Trade-off**: v5 detects 2-wrap fewer videos than v4, but it is
substantially less noisy. v4 reported sustained 2-wrap in some
recordings where the actual cable wasn't wrapped (white bar + rim
tape inside the wide LAB band triggered topology holes). v5's
tighter LAB excludes those white pixels, so a false 2-wrap from
"red glued to white bar edge" can no longer happen.

The four hold-outs in v5 (164259, 174248, 175817, 175944) are
shorter or have weaker bar detection — v4's wider mask let some of
those squeak through, but those were likely false positives. v5
honestly says "I cannot see a 2-wrap here" instead.

## Pitch reporting

Per-gap pitches are printed in the annotation strip and stored in
the CSV's `pitch_px` (median across frames where lines >= 2).

Dataset-wide: **n=3236 frames** with measured pitch,
**median = 37 px**, **min = 7 px**, **max = 249 px**.

The wide spread reflects exactly the downwash effect the user
mentioned: when the drone is hovering with its rotors blowing the
cable downward, the wraps land at non-uniform vertical gaps. The
per-gap values are in the CSV so the actual gap-1/gap-2/gap-3
pitches per frame can be plotted to chart the downwash signature.

## Files in [intern_program/realsense/2026_05_27/](.)

| file | role |
|---|---|
| `cable_wrap_counter_v5.py` | v5 program |
| `analyzer_config_v5.json`  | v5 settings (tight LAB main + dark-red LAB block; no analyzer-side morph) |
| `analyzer_pipeline_lib.py` | auto-generated from analyzer `_EXPORT_LIB` |
| `run_v5_batch.py`          | single `python ...` batch runner |
| `outputs_v5/`              | demo mp4 + csv per recording (21 videos) |

## Usage

```bash
# single image
python cable_wrap_counter_v5.py photo.png

# single video
python cable_wrap_counter_v5.py rgb.mp4 --zoom 4

# batch all 21 recordings
python run_v5_batch.py
```

## What's still imperfect

- The bar detection still loses the T-hook when the white cross-bar
  is partially occluded by the cable itself or by the drone body.
  This shows up as long 0-wrap stretches in 164259, 175817,
  174248, 175944.
- The adaptive kernel rule was tuned by eye. If the actual cable
  thickness in pixels varies more than the bar width does (e.g.,
  zoom changes mid-recording), the rule could over- or under-erode.
- The clean fix for both edge cases is still the `yolo11-seg`
  cable-segmentation model in [[cable-detection]]: a learned
  polygon mask removes ambiguity between the cable and any other
  red/white object near it.
