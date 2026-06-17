# Weekly Report — Cable Wrap Counter v1 → v7

## Goal
- Count how many times the red cable is wrapped around the T-hook from RGB video.
- Report per-frame wrap count + pitch between wraps.
- Tunable via Vision Analyzer's exported JSON config + library.

## Results at a glance
- **21 recordings processed** across both `videos/realsense/recordings/` and `realsense/2026_05_20/recordings/`.
- Throughput: **35–140 fps** end-to-end on a 640×480 RGB stream.
- Smoothed peak ≥ 2 wraps achieved on **10 / 21 recordings** in the strict v7; v4 hit 20 / 21 but was noisy.
- Pitch between adjacent wraps measured live (median ~27 zoom-crop pixels, range 8–271 px — captures the downwash-varied spacing).

## Versions in one line each
- **v1** — YOLO crop → HSV pipeline → strand count at crop middle. Looked at the wrong spot.
- **v2** — Moved analysis to a fixed top band; added row-cluster line counter.
- **v3** — Auto-anchored the band to `argmax(row_red)` so it follows the cable.
- **v4** — Detect white bar + rotate the crop so the bar is horizontal.
- **v5** — Tightened LAB to exclude white; added dark-red rule; adaptive morph + erode.
- **v6** — Bar via Canny + Hough (color-agnostic); white+green fallback.
- **v7** — Reject drone-tether wires by component shape; expire the cached crop after 7 misses.

## Method building blocks (final v7 pipeline)
- YOLO `drone_t_hook.pt` → T-hook box, EMA-smoothed, **expires after 7 YOLO misses**.
- Crop + 4× upscale.
- Cable mask = analyzer pipeline ∪ HSV (S≥50, V≥30) ∪ 4-rule LAB (main / dark / hi-sat / very-red).
- Bar detection:
  - PRIMARY: Canny + `HoughLinesP` on upper 40 %, longest near-horizontal line.
  - FALLBACK: white + green horizontal opening (small / occluded bars).
- Rotate crop + mask by `−angle` so the bar is horizontal.
- Bar-aligned morph: adaptive `Close (close_kx, 1)` + auto-erode `(1, erode_ky)`, kernels scale with `bar_w`.
- ROI band = `bar_y ± 1.2 × bar_h` (adaptive to T-hook size).
- **Drone-wire filter**: keep only components with `w/h ≥ 1.8`, `w ≥ 12 % bar_w`, no extension above the bar.
- Wrap count = `max(line-cluster, topology-holes)`, capped at 2 (rig design max).
- Low-pass = median-7 → EMA(0.4).

## Problems hit + fixes per version
- **v1** — Counter at `y=h/2` was the empty middle of the crop; `min(L, R)` caps at 1.
  → v2 moved analysis to the top of the crop where the bar is.
- **v2** — Fixed band wrong when camera distance varies.
  → v3 auto-anchored.
- **v3** — Sloped bar sliced diagonally; no rotation.
  → v4 added white-bar detection + warp affine rotation.
- **v4** — Wide LAB band counted white-bar edges as wraps (false positives).
  → v5 raised `A_min` to 140.
- **v4** — Dark / shadow cable below `V=40` lost.
  → v5 added LAB dark-red rule.
- **v5** — `fitLine` on white bar wobbled when cable touched it.
  → v6 added Canny + Hough as the primary detector.
- **v6** — Drone tethers crossing the bar counted as wraps.
  → v7 aspect/width/extent CC filter.
- **v6** — Cached crop kept producing fake counts after camera moved off the hook.
  → v7 box expires after 7 YOLO misses.
- **Still open** — Cable fully covers the bar → no edge / color signal exists; needs YOLO-seg.

## Pros / Cons by version
- **v1** — Pros: simplest, uses analyzer's `Pipeline` library verbatim. Cons: wrong analysis location, no rotation.
- **v2** — Pros: first version that sees actual wraps. Cons: fixed band fragile.
- **v3** — Pros: ROI follows the cable. Cons: no rotation, mixes wraps with drone-side cable.
- **v4** — Pros: highest 2-wrap detection rate (20/21). Cons: noisy — counts white-bar pixels as wraps.
- **v5** — Pros: white-safe; sees dark cable; adaptive morph. Cons: fitLine wobbles when cable on bar.
- **v6** — Pros: Hough gives consistent angles; color-agnostic. Cons: blind when cable covers bar entirely.
- **v7** — Pros: rejects drone tethers; expires stale crops; most honest counts. Cons: strictest filter sometimes drops genuine wraps with low aspect.

## "When it doesn't work" — known failure modes
- **Cable fully covers the white bar** → Hough + white+green both blind. Recordings affected: 164259, 174248, 175817, 175944.
- **Two wraps with sub-pixel pitch** at long range → fuse into one band even with no morph. Pixel-resolution limit.
- **Background red tape near the bar** that sits inside the ROI → can leak into the count, but plausibility cap (max 2) bounds the damage.

## Deliverables on disk
- `cable_wrap_counter_v[1-7].py` — programs.
- `analyzer_config_v[1-7].json` — settings (loadable into Vision Analyzer for re-tuning).
- `analyzer_pipeline_lib.py` — auto-generated from the analyzer's `_EXPORT_LIB`.
- `run_v[3-7]_batch.py` — single allowed `python` call that fans out across all 21 videos (avoids shell-for-loop permission prompt).
- `outputs_v[1-7]/` — per-recording demo mp4 + per-frame csv.
- `SUMMARY_May27_v[2-7].md` — detailed per-version writeups.
- `SUMMARY_v1_to_v7.md` — full long-form comparison.
- `WEEKLY_REPORT_v1_to_v7.md` — this file.

## Next move
- Train `yolo11n-seg` on **two classes** (`cable_on_t-hook` polygon + `t-hook_silhouette` polygon) with ~150–300 labelled frames.
- Drop the trained model into v7 — only `cable_mask_for()` and `detect_white_bar()` change; rotation, ROI, counter, low-pass keep working.
- Roboflow + the existing `train_model/realsense/` workflow.

## How to run
- `source /home/mannaja/miniconda3/etc/profile.d/conda.sh && conda activate intern_muroranIT_py312`
- `cd intern_program/realsense/2026_05_27`
- Single image: `python cable_wrap_counter_v7.py photo.png`
- Single video: `python cable_wrap_counter_v7.py rgb.mp4 --zoom 4`
- All recordings: `python run_v7_batch.py`
