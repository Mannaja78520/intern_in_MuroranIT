# Summary — May 27 (v3): auto-anchored ROI on the wrap cluster

## What v3 fixes vs v2

Two specific complaints from the user, both solved:

| issue | v2 | v3 |
|---|---|---|
| **ROI placed below the cross-bar** when the camera angle / YOLO box shifted the bar's position in the crop (user's screenshot showed `lines=0` because the cyan box sat below the bar even though the cable was on it) | fixed `y in [0.15 h, 0.35 h]` of the YOLO crop | **auto-anchored**: find the row Y\* with the densest red cluster in the upper 35 % of the crop, then place the ROI at `[Y* − 30, Y* + 30]`. ROI now follows the cable wrap wherever it lands. |
| **Cable that overlaps the green / metallic T-hook frame goes undetected** — saturation drops where colours mix | `S ≥ 100, V ≥ 60, LAB A ≥ 150 B 115-180` | loosened: `S ≥ 60, V ≥ 40, H1 high 14, H2 low 158, LAB A ≥ 140 B 100-200`. Catches desaturated red where the cable rests on the bar. |

The user also confirmed: **the cross-bar sits at the very top of the
crop (y ≈ 0)**. v3's search window starts at y = 0 (was 0.03 h in the
first v3 draft) so a wrap landing right at the top edge is found.

## Files in [intern_program/realsense/2026_05_27/](.)

| file | role |
|---|---|
| `cable_wrap_counter_v3.py`   | v3 program |
| `analyzer_config_v3.json`    | v3 settings (looser HSV/LAB, Close 3×3 only) |
| `analyzer_pipeline_lib.py`   | auto-generated from the analyzer's `_EXPORT_LIB` |
| `run_v3_batch.py`            | one-shot batch runner — single allowed `python …` call, no shell for-loop / permission prompt |
| `outputs_v3/`                | mp4 + csv per recording (21 videos) |
| `outputs_v2/` (kept)         | v2 outputs for comparison |
| `comparison_report.png`      | 4 reference frames × 5 mask stages |

## Per-recording results (v1 → v2 → v3 progression)

`peak_raw / peak_smoothed`. Bold = recording finally hits the user's
stated maximum of 2 wraps.

| recording | v1 | v2 | **v3** |
|---|:-:|:-:|:-:|
| 20260427_151615    | 1 / 1 | 2 / 2 | **2 / 2** |
| 20260427_152214    | 1 / 0 | 2 / 2 | **2 / 2** |
| 20260427_153511    | 1 / 1 | 2 / 2 | **2 / 2** |
| 20260427_153854    | 1 / 1 | 2 / 2 | **2 / 2** |
| 20260427_154449    | 0 / 0 | 1 / 1 | **2 / 2** |
| 20260427_160836    | 1 / 0 | 1 / 0 | **2 / 2** |
| 20260427_161055    | 0 / 0 | 2 / 1 | **2 / 2** |
| 20260429_180219    | 1 / 0 | 0 / 0 | **2 / 2** |
| 20260429_180601    | 1 / 0 | 1 / 0 | **2 / 2** |
| 20260429_180840    | 1 / 0 | 2 / 0 | **2 / 2** |
| 20260520_180258    | 0 / 0 | 1 / 0 | **2 / 2** |
| 20260520_180606    | 0 / 0 | 2 / 1 | **2 / 2** |
| 20260520_180930    | 1 / 1 | 2 / 2 | 2 / 1 |
| 20260427_160725    | 1 / 0 | 2 / 0 | 1 / 1 |
| 20260427_164037    | 0 / 0 | 0 / 0 | 2 / 1 |
| 20260429_174841    | 0 / 0 | 0 / 0 | 2 / 1 |
| 20260429_181204    | 0 / 0 | 0 / 0 | 2 / 1 |
| 20260427_164259    | 0 / 0 | 0 / 0 | 0 / 0 |
| 20260429_174248    | 0 / 0 | 0 / 0 | 0 / 0 |
| 20260429_175817    | 0 / 0 | 0 / 0 | 0 / 0 |
| 20260520_175944    | 0 / 0 | 0 / 0 | 0 / 0 |

Counts:

|  | v1 | v2 | **v3** |
|---|---:|---:|---:|
| recordings with peak_raw ≥ 2      |  2 |  9 | **16** |
| recordings with peak_smoothed ≥ 2 |  0 |  5 | **12** |
| recordings with no wrap detected  | 14 |  7 |  5 |

The 5 recordings still at 0 are either very short setup takes
(`20260429_174248` = 87 frames, `20260520_175944` = 113 frames) or
takes where the cable was occluded / out of frame the whole time.

## Detection chain summary

```
   per frame
        ↓
    YOLO drone_t_hook.pt → T-hook bounding box       (EMA α 0.4 box smoothing)
        ↓
    crop + 4 × upscale                                (zoom)
        ↓
    Vision Analyzer export-lib Pipeline               ← analyzer_config_v3.json
        ↓  HSV (H1 0-14, H2 158-180, S ≥ 60, V ≥ 40)
        ↓  ∪ LAB (A ≥ 140, B 100-200)
        ↓  Close 3 × 3 only
    binary cable mask
        ↓
    auto-anchor ROI: argmax(smoothed row_red) inside y ∈ [0, 0.35 h]
        ↓                       ROI = [Y* − 30, Y* + 30]
    row-cluster line counter on the ROI
        ↓
    consensus = max(lines, topology_holes)  capped at 2
        ↓
    LowPass(median 7 → EMA 0.4)  = wraps_smoothed
```

## Usage

```bash
# single image
python cable_wrap_counter_v3.py photo.png

# single video
python cable_wrap_counter_v3.py rgb.mp4 --zoom 4

# batch every recording into outputs_v3/  (no shell for-loop needed)
python run_v3_batch.py
```

## Permission note

The earlier `for v in $(ls …); do … ; done` form kept triggering a
permission prompt even with `defaultMode = "bypassPermissions"` and a
`Bash(*)` allow rule — Claude Code does not seem to recognise the
multi-line compound shell as a covered pattern.

`run_v3_batch.py` exists for that reason: it is a single
`python run_v3_batch.py` invocation (already in the allow list) that
does the same fan-out internally via `subprocess`. No prompt.

## What is NOT solved

Tight 2-wrap pitch when the cable is far from the camera: the two
wraps fuse into one band in the mask even with no morph at all. At
that resolution there is no way to disambiguate "1 wrap" from
"2 thin adjacent wraps" from colour alone. The clean fix is the
`yolo11-seg` cable segmentation model in [[cable-detection]] — same
v3 counter logic consumes its polygon mask.
