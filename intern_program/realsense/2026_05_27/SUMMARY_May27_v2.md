# Summary — May 27 (v2): top-band line counter

## What v2 changes vs v1

| | v1 | v2 |
|---|---|---|
| analysis location  | horizontal band at the **middle** of the YOLO crop (`y = 0.5h`) | horizontal band at the **top** of the crop (`y in [0.15h, 0.35h]`), where the hook cross-bar and the wraps actually sit |
| counting rule      | `min(left strands, right strands)`: required cable visible on both sides of hook center | row-cluster line count on the cross-bar (each horizontal red line stacked on the bar = one wrap), filtered by run length + gap-merging |
| morph chain        | Close 5×5 + Dilate 3×3 (was fusing adjacent wraps into one band) | **Close 3×3 only** — smallest chain that bridges 1-2 px gaps in the mask without merging neighbouring wraps |
| pitch              | not computed | median vertical gap between detected lines (px in zoom-crop coords) |
| input              | image or video                              | image or video (unchanged) |
| top-of-hook wraps  | invisible (looked at the wrong spot)        | detected — that's the entire point of v2 |

## Why the user is right that v1 morph was too big

In v1 with Close 5×5 + Dilate 3×3 the effective merge distance at 4×
zoom is ~32 px in the original frame coordinates ~= ~8 px in source
pixels — which is exactly the typical wrap-to-wrap pitch. So two true
wraps came out as one fused red plateau. v2 with **Close 3×3 only**
keeps that pitch resolvable; the row-cluster counter then sees the
two separate runs.

## Files in [intern_program/realsense/2026_05_27/](.)

| file | role |
|---|---|
| `cable_wrap_counter_v2.py` | v2 program (image + video, auto-loads export-lib) |
| `analyzer_config_v2.json`  | v2 settings (S>=100, V>=60, LAB on, Close 3×3 only) |
| `analyzer_pipeline_lib.py` | auto-generated from analyzer's `_EXPORT_LIB` |
| `comparison_report.png`    | side-by-side: 4 reference frames × 5 stages (raw → HSV-only → HSV∪LAB → +Close3 → +Close5+Dil3). Lets you visually compare what each morph step does. |
| `outputs_v2/`              | demo mp4 + csv per recording with v2 |
| (kept from v1) `outputs/`  | v1 demo mp4 + csv per recording |

## Tuning sweep (3-step) on the top-band metric

Run over 16 candidate crops (8 from v1 work + 8 freshly mined from
20260427_152214 where the wraps appear at the TOP of the hook):

| Step | Tested | Winner |
|---|---|---|
| **HSV+LAB** | v2-original / wider HSV / tight HSV / no-LAB strict / wider LAB / **v1 medium** | **v1 medium** — `H1 0-12, H2 160-180, S>=100, V>=60, LAB A>=150 B 115-180` |
| **Blur** | none / Gauss 3-7 / Median 3-5 / Bilateral 5 | **none** — every blur erased the thin cable signal |
| **Morph** | none / Close 3 / Close 5 / Close3+Dil3 / **Close5+Dil3 (v1)** / Dil3 only / Close3 x2 / Open3+Close3 | **Close 5 + Dil 3** by total in-band score, BUT after testing wrap-counter accuracy: **Close 3 only** is the right choice — the v1 chain fused 2-wrap plateaus into 1 |

Final winners baked into `analyzer_config_v2.json`.

## v2 results across all 21 recordings (raw / smoothed peak)

| recording | total | wrap-frames | peak raw | peak smoothed | sample histogram |
|---|---:|---:|---:|---:|---|
| 20260427_151615    | 1506 | 357 | 2 | **2** | `{0:1124, 1:310, 2:72}` |
| 20260427_152214    | 2006 | 111 | 2 | **2** | `{0:1911, 1:92, 2:3}` |
| 20260427_153511    | 2314 | 461 | 2 | **2** | `{0:1880, 1:388, 2:46}` |
| 20260427_153854    | 4605 | 263 | 2 | **2** | `{0:4341, 1:245, 2:19}` |
| 20260520_180930    | 1865 |  81 | 2 | **2** | `{0:1831, 1:30, 2:4}` |
| 20260520_180606    | 1851 |  33 | 2 | 1 | `{0:1823, 1:28}` |
| 20260427_161055    | 1390 |  23 | 2 | 1 | `{0:1385, 1:5}` |
| 20260427_154449    | 1784 |  10 | 1 | 1 | `{0:1779, 1:5}` |
| 20260427_160725    | 1990 |   3 | 2 | 0 | `{0:1990}` |
| 20260429_180840    | 1349 |   3 | 2 | 0 | `{0:1349}` |
| (11 other zero-wrap recordings) | … | 0 | 0 | 0 | `{0:…}` |

**9 of 21 recordings hit raw peak == 2 wraps** (was 2/21 with v1).
**5 of those** also peak smoothed == 2 (sustained 2-wrap moments
that survive the median+EMA low-pass).

## Single-image verification

```
f1112 (152214, user-confirmed 2-wrap):  consensus=2, lines=2, pitch~30px
f792  (152214, user-confirmed 2-wrap):  consensus=2, lines=2, pitch~30px
f1204 (151615, known 1-wrap):           consensus=1, lines=1, pitch=0
```

(Run `python cable_wrap_counter_v2.py photo.png` — prints the count,
writes an annotated PNG.)

## Honest caveats (resolution limit)

At native source resolution the cable is 1-3 px wide. After the 4×
zoom that means 4-12 px wide. Two wraps adjacent on the bar with a
pitch of 5-7 source-pixels (= 20-28 zoom-pixels) is right at the
edge of what can be resolved without misclassification.

Concretely:
- In recordings where the cable is far from the camera (small in
  frame) the two wraps fuse into a single thicker red plateau even
  with NO morph at all — see the third / fourth column of the
  `comparison_report.png` rows for f792 and f1112.
- 7 recordings still report 0 wraps. Some of those are very short
  setup takes; others have the wrap happen out-of-frame or with the
  cable occluded by the drone body. They are not detectable from
  this rig + this camera placement without a different capture or
  a learned cable-segmentation model.

## Next step (if you want to push wrap detection further)

The cleanest path is the `yolo11-seg` cable-segmentation model the
memory `[[cable-detection]]` already flags — that returns the cable
polygon directly, so the row-cluster counter consumes pixel-perfect
strands instead of a colour-thresholded mask. Same v2 counter logic
works on it; only the cable-mask source changes.
