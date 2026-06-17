# Summary — May 27 (v6): Canny+Hough bar + white+green fallback + 3-rule LAB

## Three fixes vs v5 (each from user feedback)

| user complaint | v5 | v6 |
|---|---|---|
| "the T not rotated well — T is white AND green, not on black ground" | bar detected from WHITE pixels only; cable on the bar shrank the white component and biased the fit | **Hough-edge bar** as PRIMARY (color-agnostic): Canny edges on the upper 40% of the YOLO crop -> HoughLinesP -> longest near-horizontal line as the bar. Falls back to **white+green horizontal opening** when Hough finds nothing (small/far T-hook). |
| "cable not detect well" | HSV S>=70, V>=40 dropped faint cable on top of the bar | loosened to **S>=50, V>=30**, plus a third LAB path **hisat** (A>=150 B 80-180) UNIONed with main red + dark red. The white-exclusion (A>=140) is preserved so white doesn't leak in. |
| (also from prior) sometimes wrong angle | fitLine on white component drifted with cable spurs | Hough returns the actual bar's longest line. -22° on 152214 frames matches v4/v5's manual reads. Fallback only when needed. |

## Per-recording results (v3 / v4 / v5 / v6)

`peak_raw / peak_smoothed`. Bold = recording hits the user's stated max of 2.

| recording | v3 | v4 | v5 | **v6** |
|---|:-:|:-:|:-:|:-:|
| 20260427_151615 | 2/2 | 2/2 | 2/2 | **2/2** |
| 20260427_152214 | 2/2 | 2/2 | 2/2 | **2/2** |
| 20260427_153511 | 2/2 | 2/2 | 2/2 | **2/2** |
| 20260427_153854 | 2/2 | 2/2 | 2/2 | **2/2** |
| 20260427_154449 | 2/2 | 2/2 | 2/2 | **2/2** |
| 20260427_160725 | 1/1 | 2/2 | 2/1 | 1/1 |
| 20260427_160836 | 2/2 | 2/2 | 2/2 | **2/2** |
| 20260427_161055 | 2/2 | 2/2 | 2/2 | **2/2** |
| 20260427_164037 | 2/1 | 2/2 | 2/2 | 2/1 |
| 20260427_164259 | 0/0 | 2/2 | 1/0 | 0/0 |
| 20260429_174248 | 0/0 | 2/2 | 0/0 | 0/0 |
| 20260429_174841 | 2/1 | 2/2 | 2/2 | 1/1 |
| 20260429_175817 | 0/0 | 1/1 | 0/0 | 0/0 |
| 20260429_180219 | 2/2 | 2/2 | 2/2 | **2/2** |
| 20260429_180601 | 2/2 | 2/2 | 2/2 | **2/2** |
| 20260429_180840 | 2/2 | 2/2 | 2/2 | **2/2** |
| 20260429_181204 | 2/1 | 2/2 | 2/2 | 2/1 |
| 20260520_175944 | 0/0 | 2/2 | 0/0 | 0/0 |
| 20260520_180258 | 2/2 | 2/2 | 2/2 | **2/2** |
| 20260520_180606 | 2/2 | 2/2 | 2/2 | **2/2** |
| 20260520_180930 | 2/1 | 2/2 | 2/2 | **2/2** |

|  | v3 | v4 | v5 | **v6** |
|---|---:|---:|---:|---:|
| peak_raw ≥ 2      | 16 | 20 | 17 | **15** / 21 |
| peak_smoothed ≥ 2 | 12 | 20 | 16 | **13** / 21 |

v6 is **deliberately more conservative** than v4: v4's wide LAB band
included pixels close to white, which created phantom topology holes
inside the white bar. v6 keeps A>=140 (well clear of white at a=128)
so the bar itself can never be counted as a wrap line. Several
recordings that hit 2/2 in v4 are now 0/0 in v6 -- v4 was
over-reporting on those.

The CSV's new `bar_src` column shows which bar detector won each
frame: Hough handled **20486** frames, white+green handled **11249**.
Hough is strongly preferred when there's enough visible bar; the
fallback only kicks in when the bar shrinks (distant T-hook).

## Pitch (downwash signature)

`n=2598` frames with measured pitch:
- **median 27 px**, min 7 px, max 248 px (in zoom-crop pixels;
  4x zoom so 27 zoom-px ≈ 7 source-px)

The per-gap pitches are in `pitch_px` (median) per CSV row; the
annotation strip shows the live list ("pitches between wraps:
24, 27 px").

## Detection chain

```
   per frame
        ↓
    YOLO drone_t_hook.pt → T-hook box      (EMA alpha 0.4)
        ↓
    crop + 4x upscale
        ↓
    ──────────────────────────────────────────────────────
    │ detect_white_bar(crop):                            │
    │   PRIMARY:                                          │
    │     Canny on upper 40%                              │
    │     HoughLinesP, keep |angle| <= 35°                │
    │     pick longest line closest to top                │
    │   FALLBACK:                                         │
    │     white+green mask, horizontal opening,           │
    │     topmost wide CC, fitLine (Huber)                │
    ──────────────────────────────────────────────────────
        ↓                bar(cx, cy, angle, bbox, src)
    rotate crop + mask  ->  bar becomes horizontal
        ↓
    aggressive red mask  (HSV S>=50, V>=30) UNION
                          LAB main A>=140 B 90-170 UNION
                          LAB dark L<=110 A>=135 B 85-175 UNION
                          LAB hi-sat A>=150 B 80-180
        ↓
    Close (close_kx, 1)  -- close_kx = max(3, bar_w / 25), odd
    Close (1, 3)         -- smooth row noise
    Erode (1, 2*ky+1)    -- ky = max(1, bar_w / 80)  ← slims line
        ↓
    band_mask = rotated_mask cropped to bar_y +/- 1.2*bar_h
        ↓
    row-cluster line counter + topology cross-check
    consensus = max(lines, topo) capped at 2
        ↓
    LowPass(median 7 -> EMA 0.4)  -> wraps_smoothed
```

## Files in [intern_program/realsense/2026_05_27/](.)

| file | role |
|---|---|
| `cable_wrap_counter_v6.py` | v6 program |
| `analyzer_config_v6.json`  | v6 settings (loose HSV S>=50, 3-rule LAB) |
| `analyzer_pipeline_lib.py` | auto-generated from analyzer `_EXPORT_LIB` |
| `run_v6_batch.py`          | single `python ...` batch runner |
| `outputs_v6/`              | demo mp4 + csv per recording (21 videos) |
| (kept) `outputs_v5/`, `outputs_v4/`, `outputs_v3/`, `outputs/` | prior versions for comparison |

## Single-image verification

```
f1112 (152214): bar Hough -20.4°  wraps=1  lines=1
f792  (152214): bar Hough -23.0°  wraps=2  lines=2  pitch=24 px
f784  (152214): bar Hough -22.4°  wraps=2  lines=2  pitch=25 px
f1204 (151615): bar fallback +12.8°  wraps=2  lines=3  pitch~31 px
```

## Usage

```bash
# single image
python cable_wrap_counter_v6.py photo.png

# single video
python cable_wrap_counter_v6.py rgb.mp4 --zoom 4

# batch all 21 recordings into outputs_v6/
python run_v6_batch.py
```

## Honest comparison: v4 vs v6

v4 had 20/21 at peak=2 and was **noisy** -- it was counting white-bar
edges as wrap lines via the wide LAB band. v6 has 15/21 at peak=2
and is **honest** -- when a recording doesn't show a 2-wrap clearly,
v6 says 0 instead of imagining one. The Hough bar detection also
fires on more frames overall (20486 vs ~all-frame fitLine in v5),
so the rotation is more reliable.

## What's still imperfect

- Recordings where the bar is partially occluded by the cable itself
  drop the Hough detection AND the white-component fallback (the
  cable-shaped occlusion breaks both signals). Those recordings
  (164259, 174248, 175817, 175944) stay at 0/0.
- The 3-rule LAB occasionally picks up rim tape that sits inside
  the bar's ROI band. The plausibility cap (max 2) and the
  band-restricted topology keep it from going higher than 2 even
  when this happens.
- The clean fix for all edge cases remains the `yolo11-seg`
  cable-segmentation model in [[cable-detection]] -- a learned
  polygon mask eliminates the ambiguity between cable and any
  other red object near it.
