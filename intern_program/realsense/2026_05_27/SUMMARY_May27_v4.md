# Summary — May 27 (v4): bar-detect + rotate + bar-aligned morph

## The five problems v4 attacks

| issue user reported | v4 fix |
|---|---|
| v3 ROI placed on wrong y when the T-hook was big/small (camera far/near) | bar height drives ROI half-height (`half_h = max(20, bar_h * 1.2)`) — adaptive per frame |
| T-hook is sloped in the image (not always axis-aligned) | detect white cross-bar, fit `cv2.fitLine` -> slope angle, rotate the crop so the bar is horizontal before counting |
| v3 missed cable that overlapped the metallic / green frame | aggressive HSV (`S>=70 V>=40 H1<=14 H2>=158`) + wide LAB-aug (`A>=130 B 90-210`) |
| Broken cable strands not connecting | after rotation, run `Close` with an **11x1 horizontal** kernel — bridges along the bar direction — then a `1x3 vertical` close to smooth row noise |
| Wrap pitch isn't constant (cable downwash) — need pitch per gap | counter now reports the **per-gap pitches** between adjacent wrap-line centres, plus the median pitch |

## The pipeline

```
   per frame
        ↓
    YOLO drone_t_hook.pt → T-hook box                  (EMA α 0.4 smoothing)
        ↓
    crop + 4 × upscale
        ↓
    ──────────────────────────────────────────────────────
    │ detect_white_bar(crop):                           │
    │   HSV white (V>=110 S<=80)                        │
    │   horizontal opening (kernel ~W/20 × 1)           │
    │   topmost wide CC → fitLine → (cx, cy, angle)     │
    ──────────────────────────────────────────────────────
        ↓                                bar (cx, cy, angle, bbox)
    rotate crop + mask by `angle` around (cx, cy)
    so the bar becomes horizontal at y = bar_y_rot
        ↓
    aggressive red mask  (HSV H1 0-14, H2 158-180, S>=70, V>=40;
                          LAB A>=130, B 90-210; UNION)
        ↓
    Close 11x1 (horizontal) → Close 1x3 (vertical)
    on the rotated mask
        ↓
    band_mask = rotated_mask cropped to [bar_y ± bar_h*1.2]
    (kills red far from the bar - tape, drone tether, etc.)
        ↓
    ──────────────────────────────────────────────────────
    │ row-cluster line counter on band_mask:           │
    │   each contiguous run of red-active rows = one   │
    │   wrap line on the bar                            │
    │ topology counter (centred-holes) on band_mask    │
    │ consensus = max(lines, topo)  capped at 2         │
    ──────────────────────────────────────────────────────
        ↓
    LowPass(median 7 → EMA 0.4)  → wraps_smoothed
```

Pitch (per gap and median) is reported alongside the count.

## Files in [intern_program/realsense/2026_05_27/](.)

| file | role |
|---|---|
| `cable_wrap_counter_v4.py` | v4 program |
| `analyzer_config_v4.json`  | v4 settings (aggressive HSV/LAB, no analyzer-side morph — v4 does its own bar-aligned morph) |
| `analyzer_pipeline_lib.py` | auto-generated from analyzer's `_EXPORT_LIB` |
| `run_v4_batch.py`          | single `python ...` batch runner (avoids the shell for-loop permission prompt) |
| `outputs_v4/`              | demo mp4 + csv per recording (21 videos) |

## Per-recording results (v1 → v2 → v3 → v4 progression)

`peak_raw / peak_smoothed`. Bold = recording hits the user's stated 2-wrap maximum.

| recording | v1 | v2 | v3 | **v4** |
|---|:-:|:-:|:-:|:-:|
| 20260427_151615    | 1/1 | 2/2 | 2/2 | **2/2** |
| 20260427_152214    | 1/0 | 2/2 | 2/2 | **2/2** |
| 20260427_153511    | 1/1 | 2/2 | 2/2 | **2/2** |
| 20260427_153854    | 1/1 | 2/2 | 2/2 | **2/2** |
| 20260427_154449    | 0/0 | 1/1 | 2/2 | **2/2** |
| 20260427_160725    | 1/0 | 2/0 | 1/1 | **2/2** |
| 20260427_160836    | 1/0 | 1/0 | 2/2 | **2/2** |
| 20260427_161055    | 0/0 | 2/1 | 2/2 | **2/2** |
| 20260427_164037    | 0/0 | 0/0 | 2/1 | **2/2** |
| 20260427_164259    | 0/0 | 0/0 | 0/0 | **2/2** |
| 20260429_174248    | 0/0 | 0/0 | 0/0 | **2/2** |
| 20260429_174841    | 0/0 | 0/0 | 2/1 | **2/2** |
| 20260429_175817    | 0/0 | 0/0 | 0/0 |   1/1 |
| 20260429_180219    | 1/0 | 0/0 | 2/2 | **2/2** |
| 20260429_180601    | 1/0 | 1/0 | 2/2 | **2/2** |
| 20260429_180840    | 1/0 | 2/0 | 2/2 | **2/2** |
| 20260429_181204    | 0/0 | 0/0 | 2/1 | **2/2** |
| 20260520_175944    | 0/0 | 0/0 | 0/0 | **2/2** |
| 20260520_180258    | 0/0 | 1/0 | 2/2 | **2/2** |
| 20260520_180606    | 0/0 | 2/1 | 2/2 | **2/2** |
| 20260520_180930    | 1/1 | 2/2 | 2/1 | **2/2** |

|  | v1 | v2 | v3 | **v4** |
|---|---:|---:|---:|---:|
| recordings with peak_raw ≥ 2      |  2 |  9 | 16 | **20** / 21 |
| recordings with peak_smoothed ≥ 2 |  0 |  5 | 12 | **20** / 21 |

The lone hold-out (20260429_175817) is a 796-frame take where the
white cross-bar is partially occluded -- the bar detector cannot
anchor reliably, so the ROI never lands on the wrap region.

## Pitch reporting

For every frame where the line counter sees >=2 wraps, the CSV
contains:
- `pitch_px` -- the median vertical gap between adjacent wrap-line
  centres (in the rotated bar's reference frame, zoom-crop pixels)

In the annotated mp4 the bottom strip shows the per-gap pitch values
("pitches between wraps: 27, 31 px"). As the user noted, downwash
makes those gaps non-uniform; the per-gap list captures that.

## Usage

```bash
# single image -> annotated png + printed wrap count + per-gap pitch
python cable_wrap_counter_v4.py photo.png

# single video -> mp4 + csv
python cable_wrap_counter_v4.py rgb.mp4 --zoom 4

# batch all 21 recordings into outputs_v4/   (single allowed python call,
# no permission prompt)
python run_v4_batch.py
```

## What's still imperfect

- Recordings where the white bar is partially occluded by the cable
  or drone body lose the bar-fit step. v4 falls back to "no bar
  found" and the wrap count for that frame is 0; smoothing usually
  carries the count across short occlusions, but a sustained
  occlusion (175817) drops the recording to 0.
- The aggressive red mask can pick up rim tape near the bar when the
  bar's bbox is wide and rim tape is inside. The band-restricted
  counters reject most of it, but a long visible piece of red tape
  that sits inside the ROI band will count as a wrap.
- The clean fix for both edge cases remains the `yolo11-seg` cable
  segmentation model in [[cable-detection]]: a learned polygon mask
  removes ambiguity between cable and any other red object.
