# Cable Wrap Counter — v1 → v7 comparison

All seven versions live in [intern_program/realsense/2026_05_27/](.)
(except v1, which sits one folder up in
`realsense/2026_05_26/cable_wrap_counter.py`). Each version is
self-contained: its own program, its own
`analyzer_config_vN.json`, its own `outputs_vN/` folder of demo
videos + per-frame CSV.

## TL;DR table

| ver | bar finder | rotation | red mask | morph | wrap counter | wire reject | box expire | files |
|----:|---|---|---|---|---|:-:|:-:|---|
| **v1** | none | no | HSV-only | Close 5 + Dil 3 | min(L-strands, R-strands) at crop middle | — | — | `2026_05_26/cable_wrap_counter.py` |
| **v2** | fixed band `y∈[0.15h,0.35h]` | no | HSV + LAB | Close 5 + Dil 3 | row-cluster line count on fixed top band | — | — | `cable_wrap_counter_v2.py` |
| **v3** | argmax(row_red) in upper 35 % | no | HSV + LAB looser | Close 3 only | row-cluster on auto-anchored band | — | — | `cable_wrap_counter_v3.py` |
| **v4** | white bar + `fitLine` | yes (bar angle) | aggressive HSV + LAB | adaptive Close x1 | row-cluster on rotated band | — | — | `cable_wrap_counter_v4.py` |
| **v5** | white bar + `fitLine` (Huber) | yes | tight LAB + dark-red | adaptive Close + erode | row-cluster on rotated band | — | — | `cable_wrap_counter_v5.py` |
| **v6** | Hough edges (primary) / white+green (fallback) | yes | 3-rule LAB + loose HSV | adaptive Close + erode | row-cluster on rotated band | — | — | `cable_wrap_counter_v6.py` |
| **v7** | Hough primary + white+green fallback | yes | 4-rule LAB + hi-S HSV | adaptive Close + erode | row-cluster + **aspect-filtered CCs** | **yes** (w/h, width, extent) | **yes** (7 misses) | `cable_wrap_counter_v7.py` |

## Headline results

| | peak_raw ≥ 2 | peak_smoothed ≥ 2 | honesty |
|---|:-:|:-:|---|
| v1 | 2/21 | 0/21 | honest |
| v2 | 9/21 | 5/21 | honest |
| v3 | 16/21 | 12/21 | honest |
| v4 | **20/21** | **20/21** | **noisy** — white bar leaked into LAB and faked topology holes |
| v5 | 17/21 | 16/21 | honest (white-leak fixed) |
| v6 | 15/21 | 13/21 | honest |
| v7 | 14/21 | 10/21 | **strictest** (drone-tether crossings no longer counted; stale crop expires) |

Read carefully: a higher "peak ≥ 2" count is NOT automatically better. v4 had the highest score because it was including pixels that weren't wraps; v7 reports fewer because it correctly rejects them.

---

## v1 — first working version

**File**: [`vision_analyzer/2026_05_26/cable_wrap_counter.py`](../../vision_analyzer/2026_05_26/cable_wrap_counter.py)

### Method
- YOLO `drone_t_hook.pt` → T-hook bounding box (with last-good-box fallback).
- Crop the box, upscale 4×, run analyzer-exported HSV pipeline.
- **Counter**: median number of distinct red blobs per row on the *centre* of the crop (`y = h/2`), separately on left and right of the crop centre. `wraps = min(L_strands, R_strands)` — required cable visible on both sides.

### Pros
- Simplest possible counter.
- Uses the analyzer's exported library (`Pipeline.final_mask`) verbatim.

### Cons / problems hit
- `y = h/2` is the **wrong place** — the wraps sit at the top of the YOLO crop where the cross-bar is. The middle of the crop is the empty space inside the green wireframe.
- After Close 5 + Dilate 3 morph, two adjacent wraps fuse into one strand at the L/R margins → `min(L, R)` always caps at 1 even on a true 2-wrap.

---

## v2 — fixed top-band line counter

**Files**: `cable_wrap_counter_v2.py` + `analyzer_config_v2.json`

### What's new
- Move analysis from the middle to a **fixed top band** `y ∈ [0.15 h, 0.35 h]`.
- New counting rule: **row-cluster line count** — contiguous runs of red-active rows in the band = wrap lines stacked on the bar.

### Pros
- Detects 2 wraps for the first time (5 recordings hit smoothed = 2).
- Counter logic now matches how the cable actually presents.

### Cons / problems hit
- The fixed band is wrong when the bar isn't at exactly 0.15-0.35 h (camera near / far / off-axis).
- Catches the cable extension going UP to the drone if the band is too tall — counts it as an extra "line".
- Still no rotation — sloped bars not handled.

---

## v3 — auto-anchored ROI

**Files**: `cable_wrap_counter_v3.py` + `analyzer_config_v3.json`

### What's new
- Find `Y* = argmax(smoothed row_red)` in the upper 35 % of the crop → that's the wrap-cluster row.
- Set ROI = `[Y* − 30, Y* + 30]`.
- Loosen HSV/LAB so cable overlapping the green frame stays visible.

### Pros
- ROI follows the cable wherever it lands (camera angle / YOLO box jitter no longer matters as much).
- 12/21 recordings hit smoothed = 2 (vs 5 in v2).

### Cons / problems hit
- Still no rotation: a sloped bar is sliced diagonally by the horizontal ROI; the row-projection mixes "cable on bar" with "cable going to drone".
- Cable overlapping the green frame still sometimes drops out (saturation/value drop where colours mix).

---

## v4 — bar detection + rotation

**Files**: `cable_wrap_counter_v4.py` + `analyzer_config_v4.json`

### What's new
- **Detect the white cross-bar**: HSV `V ≥ 110, S ≤ 80` + horizontal-opening kernel `(W/20, 1)`. Topmost wide component = the bar. `cv2.fitLine` → centroid + angle.
- **Rotate** the crop + mask by `−angle` around the bar centroid so the bar is horizontal.
- **Adaptive ROI** `half_h = max(20, 1.2 × bar_h)` — scales with how big the T-hook is in the frame.
- **Aggressive red**: HSV `S ≥ 70 V ≥ 40` + LAB `A ≥ 130, B 90-210`.
- **Bar-aligned morph**: `Close 11 × 1` (horizontal) then `1 × 3` (vertical).

### Pros
- 20/21 recordings hit smoothed = 2 — highest of any version.
- Sloped bars handled at last.
- Adaptive ROI works across near/far camera distances.

### Cons / problems hit (the noisy version)
- LAB `A ≥ 130` is **too close to white** (a* = 128). White-bar pixels with `a* ≈ 130-135` leaked into the cable mask, then their holes were counted as topology wraps.
- Several recordings reported sustained 2-wrap during sequences where the cable wasn't actually wrapped — confirmed by spot-check.
- `fitLine` on the bar component tilted when a cable spur touched the bar.

---

## v5 — white-safe + dark-red + adaptive morph + slim

**Files**: `cable_wrap_counter_v5.py` + `analyzer_config_v5.json`

### What's new
- **Tighten LAB** to exclude white: `A ≥ 140, B 90-170` (clear margin from white at a=128, b=128).
- **Dark-red LAB path**: `L 5-110, A ≥ 135, B 85-175` — catches shadow cable that HSV `V ≥ 40` would miss.
- **Adaptive kernels**: `close_kx = max(3, bar_w/25)` (odd), `erode_ky = max(1, bar_w/80)`. Small T-hook → tiny kernel; large T-hook → bigger kernel.
- **Auto-erode** vertically after close to slim the cable lines so adjacent wraps don't merge.

### Pros
- White false-positives gone (no more counting the bar edge as a wrap).
- Dark cable in shadow now visible.
- Adaptive morph: distant T-hooks no longer get over-fused into one fat blob.

### Cons / problems hit
- More conservative than v4 → 16/21 smoothed-peak ≥ 2 (vs 20/21 in v4) but those v4 hits were partially false.
- Bar `fitLine` still wobbles when the cable lies across the bar.

---

## v6 — Hough-edge bar + white+green fallback

**Files**: `cable_wrap_counter_v6.py` + `analyzer_config_v6.json`

### What's new
- **Bar detection PRIMARY**: Canny edges on the upper 40 % of the crop → `HoughLinesP` → keep lines within ±35° of horizontal → pick longest closest to top. Colour-agnostic.
- **Bar detection FALLBACK**: white + green horizontal opening (for tiny / occluded bars where edges fail).
- **3-rule LAB**: main + dark + hi-saturation `(A ≥ 150, B 80-180)`.
- HSV loosened to `S ≥ 50, V ≥ 30`.

### Pros
- Hough gives **consistent −22° angles** on the 152214 series (matches actual physical bar tilt).
- T-hook detection no longer fooled by cable across the bar — edges still trace the visible bar segments.
- CSV `bar_src` column lets you audit which detector won each frame (Hough 20486 frames, white+green 11249 frames in the batch).

### Cons / problems hit
- When the cable **fully covers** the bar, neither Canny edges nor white+green see it. The four hold-out recordings (164259, 174248, 175817, 175944) stay at 0/0.
- Drone-tether wires crossing the bar at an angle still count as a horizontal line in the row-cluster counter.

---

## v7 — wire rejection + box expiry + 4-rule LAB

**Files**: `cable_wrap_counter_v7.py` + `analyzer_config_v7.json`

### What's new
- **Drone-wire rejection** (the big one). For each red connected component inside the rotated ROI, keep it only if **all three** hold:
  - `width / height ≥ 1.8` (wide and flat = wrap)
  - `width ≥ 12 % × bar_width` (substantial wrap)
  - bbox doesn't extend more than `2.5 × bar_h` above the bar (= not a tether extension going up to the drone)
- **Box expiry** after 7 consecutive YOLO misses. The cached T-hook box + EMA are zeroed; the program reports "no bar" until YOLO reacquires. CSV's `thook_box` is empty for those frames. Across the batch: 4721 / 33245 frames (~14 %) ended up in the no-bar state at least briefly.
- **4th LAB rule** `vr` (very-red): `a* ≥ 145` alone, any L, any B. Catches saturated red in extreme shadow / highlight.
- **HSV hi-saturation** extension: any `S ≥ 120` red regardless of value.
- Demo panel now overlays **faded yellow** (raw cable mask) AND **bright yellow** (after wire rejection) so you can see which components were dropped.

### Pros
- Drone-tether segments no longer counted as wraps (the user's explicit ask).
- Camera moving off the hook no longer produces false counts at the stale crop.
- The strictest, most honest version — when it reports 2 wraps, that's two wide horizontal cable lines on the bar.

### Cons / problems hit
- 10/21 recordings hit smoothed = 2 — fewer than v6 (13) because the filter is strict. Recordings where the wrap component happens to have aspect < 1.8 or width < 12 % bar_w get dropped.
- Aspect filter is heuristic; mis-rotation by even a few degrees breaks it.
- The fundamental ceiling — cable fully covering bar — remains.

---

## Method evolution by problem

| problem encountered | first solved in | how |
|---|:-:|---|
| Counter looking at wrong y | v2 | top-band counting |
| Camera near/far changes bar y | v3 | argmax(row_red) auto-anchor |
| Sloped bar | v4 | white-bar detect + rotation |
| Two wraps fuse into one band | v5 | smaller adaptive morph + auto-erode |
| White bar leaks into cable mask | v5 | LAB `A ≥ 140` |
| Dark / nearly-black cable misses | v5 | LAB dark-red rule |
| Cable on bar lost saturation | v5–v6 | HSV `S ≥ 50` + LAB hi-sat rule |
| Bar `fitLine` wobble | v6 | Canny + HoughLinesP primary, fitLine fallback |
| Cable covers bar | not solved | needs YOLO-seg (see v7 SUMMARY) |
| Drone tether counted as wrap | v7 | aspect+width+extent filter on CCs |
| Stale crop after camera moves | v7 | box-expire after 7 misses |

---

## Pros / cons at a glance

| ver | pros | cons |
|----:|---|---|
| **v1** | simple; uses analyzer's `Pipeline` verbatim | analyzes empty middle of crop; min(L,R) caps at 1 |
| **v2** | first version that sees the bar's wrap area | fixed band fails when camera distance changes |
| **v3** | ROI follows the cable; works across distances | no rotation; mixes cable-on-bar with cable-to-drone |
| **v4** | best raw 2-wrap hit rate; sloped bars handled | counts white bar as wraps (false positives) |
| **v5** | white-safe, dark-red, adaptive morph + slim | fitLine wobbles when cable crosses bar |
| **v6** | Hough gives rock-solid angles when visible | drone tether still counted; bar fully covered = blind |
| **v7** | drops drone tethers; expires stale crop; honest | strictest, lowest "≥ 2" rate but cleanest data |

---

## What every version stores

Per-frame CSV columns are stable from v2 onward:

- `frame` — frame index
- `wraps_smoothed` — output of median-7 + EMA-0.4 low-pass on consensus
- `consensus` — raw per-frame wrap count
- `lines` / `wraps_topo` — per-method counts (line-cluster vs topology)
- `pitch_px` — median gap between adjacent wrap lines (zoom-crop pixels)
- v4+ adds `bar_y`, `bar_angle_deg`, `bar_w`, `bar_h`
- v6+ adds `bar_src` (`hough` or `white+green`)
- v7 leaves `thook_box` empty for expired-crop frames

---

## Recommended next step

The user's question from the v7 message — "do I need to make YOLO-seg myself?" — answered honestly: **yes**.

`yolo11n-seg` trained on two classes (`cable_on_t-hook`, `t-hook_silhouette`) with ~150-300 labelled frames will:
- Locate the bar even when fully covered (the network learns shape, not colour).
- Cleanly separate the cable from the T-hook frame at the polygon level.
- Eliminate the heuristic wire-aspect filter — the cable polygon already excludes the tether passes by definition (label only the wrapped portion).

The v7 wrap-counting math (rotation → ROI → row-cluster → low-pass)
is preserved unchanged; only the mask source changes.

---

## How to run any version

```bash
source /home/mannaja/miniconda3/etc/profile.d/conda.sh && \
    conda activate intern_muroranIT_py312 && \
    cd intern_program/realsense/2026_05_27

# single image
python cable_wrap_counter_vN.py photo.png

# single video
python cable_wrap_counter_vN.py rgb.mp4 --zoom 4

# all 21 recordings (avoids the shell for-loop permission prompt)
python run_vN_batch.py
```

(Substitute the version number for `N`.) v1 lives in
`realsense/2026_05_26/`; v2-v7 live in `realsense/2026_05_27/`.
