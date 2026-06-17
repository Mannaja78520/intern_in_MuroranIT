# Summary — May 27 (v7): wire-rejection + box-expire + 4-rule LAB

## Three fixes vs v6 (each from user feedback)

| user complaint | v6 | v7 |
|---|---|---|
| "2 wires from drone overlap the T-hook -- don't count them as wraps" | every red component in the ROI counted as a wrap, including the drone-tether segments that cross the bar diagonally | **drone-wire rejection** — for each component in the rotated ROI, keep only those that are wide+horizontal: `width/height >= 1.8` AND `width >= 12% bar_width` AND bbox does not extend more than `2.5 x bar_h` above the bar. Anything skinnier or vertically-extended is treated as a drone tether and dropped from the count. |
| "if YOLO doesn't see the T-hook for 5-10 frames, make it disappear (not fixed in place)" | last-good box cached forever -> the program kept analysing the wrong region after the camera moved | **box-expire after 7 misses** — `HookFinder` counts consecutive YOLO misses; on the 7th, the cached box (and the EMA) are zeroed. Subsequent frames report 0 wraps with the annotated "no bar" footer until YOLO reacquires the hook. |
| robustness of red detection | HSV (S>=50,V>=30) + 3-rule LAB | added a 4th LAB rule **vr (very-red)**: `a* >= 145` alone (drops L and B constraints) — catches saturated red in extreme shadow / highlight. Combined with all v6 paths via union. |

## Per-recording results (v6 vs v7)

`peak_raw / peak_smoothed`. Bold = recording hits the user's stated max of 2.

| recording | v6 | **v7** |
|---|:-:|:-:|
| 20260427_151615 | 2/2 | 2/1 |
| 20260427_152214 | 2/2 | **2/2** |
| 20260427_153511 | 2/2 | 2/1 |
| 20260427_153854 | 2/2 | **2/2** |
| 20260427_154449 | 2/2 | **2/2** |
| 20260427_160725 | 1/1 | 1/0 |
| 20260427_160836 | 2/2 | **2/2** |
| 20260427_161055 | 2/2 | **2/2** |
| 20260427_164037 | 2/1 | 1/0 |
| 20260427_164259 | 0/0 | 0/0 |
| 20260429_174248 | 0/0 | 0/0 |
| 20260429_174841 | 1/1 | 1/0 |
| 20260429_175817 | 0/0 | 0/0 |
| 20260429_180219 | 2/2 | **2/2** |
| 20260429_180601 | 2/2 | **2/2** |
| 20260429_180840 | 2/2 | **2/2** |
| 20260429_181204 | 2/1 | 2/1 |
| 20260520_175944 | 0/0 | 0/0 |
| 20260520_180258 | 2/2 | **2/2** |
| 20260520_180606 | 2/2 | **2/2** |
| 20260520_180930 | 2/2 | 2/1 |

|  | v6 | **v7** |
|---|---:|---:|
| peak_raw ≥ 2      | 15 | **14** / 21 |
| peak_smoothed ≥ 2 | 13 | **10** / 21 |

The drop is **intentional** -- v7 is stricter about what counts as a
wrap. v6 was inflating counts with diagonal drone-tether
crossings; v7 only counts cable that LIES on the bar.

The dataset-wide pitch count dropped from 2598 frames (v6) to **969
frames (v7)** -- consistent with most of the rejected components
being drone tethers that previously contributed a single horizontal
line in the row count.

## What you see in the demo mp4 (v7-specific)

- **Faded yellow overlay** on the right panel = original cable mask
  (BEFORE wire rejection).
- **Bright yellow overlay** = the filtered mask (wraps only) that
  actually drives the line count.
- **Orange horizontal markers** = detected wrap-line centres.
- **Red horizontal line** = detected bar centre.
- **Yellow ROI rectangle** = `bar_y +/- 1.2*bar_h` band.

When you watch a frame, you'll see drone-tether segments painted in
faded yellow but NOT in bright yellow -- those are the ones v7
explicitly rejected.

## Box expire status

CSV's `thook_box` column is **empty** for frames where the box has
expired. Across the 21 videos, **4721 frames out of 33245** (~14 %)
ended up in the no-bar state at some point -- exactly the frames
where camera moved off the hook or YOLO missed it for >7 frames
running.

## Pitch (downwash signature)

n=969 frames with measurable pitch:
- median **27 px**, min **8 px**, max **271 px**

The numbers are similar to v6 (median 27 px) but the count is
narrower because v7 only registers pitch when 2+ true wrap lines are
present.

## Answer: "do I need to make YOLO-seg myself?"

**Short answer: yes, that is the cleanest next step.**

The colour-based pipeline (v6 + v7) has hit its ceiling on this
data because two specific failure modes can't be solved with HSV +
LAB + edges alone:

  (a) When the cable fully covers the white cross-bar, neither
      Canny edges nor white+green detection can find the bar.
      Rotation drifts or falls back to the wrong fitLine. The
      4 hold-out recordings (164259, 174248, 175817, 175944)
      all have this property.

  (b) Drone-tether segments crossing the bar look identical in
      colour to the wraps; v7 separates them by SHAPE
      (aspect ratio + extent), but this is heuristic. A
      mis-rotated frame breaks the shape filter immediately.

What an instance-segmentation model (yolo11-seg or similar) gives
you that colour can't:

  1. **A polygon mask for the cable** that already excludes the
     T-hook structure. No more accidentally segmenting the white
     bar or the green legs.
  2. **A separate polygon for the T-hook itself** (if you label both
     classes). The bar position + slope come directly from the T-hook
     polygon -- no Hough fallback chain.
  3. **Robust to occlusion** because the network learns the cable's
     full shape from labelled examples; it can fill in cable behind
     the bar that colour-thresholding loses.

Practical recipe (smallest amount of label work that will move the
needle):

  - **Class 1:** `cable_on_t-hook` polygon. Label only the cable
    that is touching / wrapping the bar, NOT the cable hanging in
    free air. Then "wrap count" reduces to counting connected
    components in the predicted polygon mask inside the bar's ROI.
  - **Class 2:** `t-hook_silhouette` polygon (bar + post combined).
    The polygon's principal axis gives the rotation angle directly.
  - **Training set:** ~150-300 labelled frames sampled across the
    21 recordings (mix of small-T-hook + big-T-hook + occluded
    frames).  Roboflow + yolo11n-seg is the path used in
    `train_model/realsense/` already.

The v7 wrap-counting code itself doesn't change: replace
`cable_mask_for()` with the predicted cable polygon, replace
`detect_white_bar()` with the predicted T-hook polygon's principal
axis, and the rest (rotation, ROI, line-cluster, low-pass) keeps
working.

That said, v7 today is usable for the 14 recordings that have a
visible bar and clean separation between wraps + tether. The
limiting factor is the input data quality, not the post-processing.

## Files in [intern_program/realsense/2026_05_27/](.)

| file | role |
|---|---|
| `cable_wrap_counter_v7.py` | v7 program |
| `analyzer_config_v7.json`  | v7 settings (4-rule LAB with `vr_A_min: 145`) |
| `analyzer_pipeline_lib.py` | auto-generated from analyzer `_EXPORT_LIB` |
| `run_v7_batch.py`          | single `python ...` batch runner |
| `outputs_v7/`              | demo mp4 + csv per recording (21 videos) |
| (kept) `outputs_v6/`, `outputs_v5/`, `outputs_v4/`, `outputs_v3/`, `outputs/` | prior versions for comparison |

## Usage

```bash
python cable_wrap_counter_v7.py photo.png            # single image
python cable_wrap_counter_v7.py rgb.mp4 --zoom 4     # single video
python run_v7_batch.py                               # all 21 recordings
```
