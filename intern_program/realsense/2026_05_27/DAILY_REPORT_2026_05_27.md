# Daily Report — 2026-05-27 — Cable Wrap Counter v1 → v7

## What was done today
- Built **7 iterations** of a red-cable wrap counter on the T-hook (single image + video).
- All driven by the Vision Analyzer's exported JSON config + library — re-tune in the GUI, no rebuild.
- Batched all **21 RealSense recordings**; each version writes per-frame mp4 + csv.
- Throughput: **35–140 fps** end-to-end (640×480 RGB, 4× zoom on the YOLO crop).
- Folder: [intern_program/realsense/2026_05_27/](intern_program/realsense/2026_05_27/)

## One-line per version
- **v1** — YOLO → HSV pipeline → count strands at crop middle.
- **v2** — Move analysis to a fixed top band; row-cluster line counter.
- **v3** — Auto-anchor ROI to `argmax(row_red)` (follows the cable).
- **v4** — Detect white cross-bar + rotate crop so bar is horizontal.
- **v5** — White-safe LAB + dark-red rule + adaptive morph + auto-erode.
- **v6** — Bar via Canny + Hough (color-agnostic); white+green fallback.
- **v7** — Drone-tether rejection by component shape + crop expires after 7 misses.

## Settings per version (HSV / LAB / pre-morph / morph / extras)

| ver | HSV (H1/H2, S, V) | LAB | rgb_pre_pipeline (PM) | rgb_pipeline (morph) | extra in code |
|----:|---|---|---|---|---|
| **v1** | H1 0–10, H2 160–180, S≥80, V≥40 | A≥150 | (empty) | Close 5×5 (Ellipse) → Dilate 3×3 | `min(L_strands, R_strands)` at `y=h/2` |
| **v2** | H1 0–12, H2 160–180, S≥100, V≥60 | A 150–255, B 115–180 | (empty) | Close 5×5 → Dilate 3×3 | row-cluster on fixed `y∈[0.15h, 0.35h]` |
| **v3** | H1 0–14, H2 158–180, S≥60, V≥40 | A 140–255, B 100–200 | (empty) | Close 3×3 only | ROI auto-anchored to argmax(row_red) |
| **v4** | H1 0–18, H2 155–180, S≥40, V≥30 (first; then tightened to S≥70, V≥40) | A≥130, B 90–210 | (empty) | (none — code does its own Close 11×1 + Close 1×3 after rotation) | white-bar detect + warp affine rotation; adaptive ROI = `1.2 × bar_h` |
| **v5** | H1 0–14, H2 158–180, S≥70, V≥40 | main A≥140 B 90–170 + dark L 5–110, A≥135, B 85–175 | (empty) | (none — code does bar-aligned Close `(close_kx,1)` + Close `(1,3)` + Erode `(1, 2·ky+1)`; `close_kx = max(3, bar_w/25)`, `ky = max(1, bar_w/80)`) | adaptive morph scales with bar width; auto-erode slims line |
| **v6** | H1 0–14, H2 158–180, S≥50, V≥30 | 3-rule UNION: main + dark + hi-sat (A≥150, B 80–180) | (empty) | (none — same adaptive bar-aligned chain as v5) | bar via Canny+Hough primary, white+green fallback |
| **v7** | same as v6 + hi-S extension: `S≥120, V≥20` | 4-rule UNION: main + dark + hi-sat + **very-red** (a*≥145 alone) | (empty) | (none — same adaptive chain as v5/v6) | drone-tether reject (`w/h ≥ 1.8`, `w ≥ 12 % bar_w`, no extend above bar); box expires after 7 misses |

Notes on the morph column:
- v1, v2 use the analyzer's `rgb_pipeline` directly (visible in their JSON).
- v3 reduces the JSON's `rgb_pipeline` to a single `Close 3×3`.
- v4–v7 leave the JSON's `rgb_pipeline` **empty** because the program runs its own bar-aligned morph AFTER rotation (which has to happen first).

## Detection methods per version

| ver | bar finder | rotation | wrap-count method | drone-wire filter | crop expire |
|----:|---|:-:|---|:-:|:-:|
| v1 | — | no | `min(L_strands, R_strands)` at crop middle | — | — |
| v2 | — (fixed band) | no | row-cluster line count on `y∈[0.15h, 0.35h]` | — | — |
| v3 | argmax(row_red) in upper 35 % | no | row-cluster on `[Y* ± 30]` | — | — |
| v4 | white-only horizontal opening + `fitLine` | **yes** (bar angle) | row-cluster on rotated ROI + topology holes (max-fused, cap 2) | — | — |
| v5 | white-only horizontal opening + `fitLine (Huber)` | yes | row-cluster + topology on rotated ROI | — | — |
| v6 | Canny + `HoughLinesP` (primary) / white+green (fallback) | yes | row-cluster + topology on rotated ROI | — | — |
| v7 | Canny + Hough / white+green fallback | yes | row-cluster + topology on **wire-filtered** rotated ROI | **yes** | **yes (7 misses)** |

## Numbers (smoothed peak ≥ 2 across 21 recordings)

| version | hit |
|---:|---:|
| v1 | 0 / 21 |
| v2 | 5 / 21 |
| v3 | 12 / 21 |
| v4 | 20 / 21 *(noisy — counted white-bar edges as wraps)* |
| v5 | 16 / 21 |
| v6 | 13 / 21 |
| v7 | **10 / 21 (strictest, most honest — rejects drone tethers)** |

Pitch median ~ 27 zoom-crop pixels (≈ 7 source-pixels at 4× zoom).
Range 8–271 px — the spread captures the non-uniform downwash gap.

## Files produced today
- `cable_wrap_counter_v[1–7].py` — 7 programs.
- `analyzer_config_v[1–7].json` — 7 GUI-loadable configs.
- `analyzer_pipeline_lib.py` — auto-generated once from `vision_analyzer/2026_05_26/export_mixin._EXPORT_LIB`.
- `run_v[3–7]_batch.py` — single `python` invocations that fan out across all 21 videos.
- `outputs_v[1–7]/` — demo mp4 + per-frame csv per recording.
- Writeups:
  - `SUMMARY_May25_26.md` (initial cable-detection work)
  - `SUMMARY_May27_v[2–7].md` (per-version details)
  - `SUMMARY_v1_to_v7.md` (long-form comparison)
  - `WEEKLY_REPORT_v1_to_v7.md` (bullet-only overview)
  - `DAILY_REPORT_2026_05_27.md` (this file)

## Next move
- Train `yolo11n-seg` on two classes (`cable_on_t-hook`, `t-hook_silhouette`).
- v7's rotation + ROI + line-cluster + low-pass keeps working — only `cable_mask_for()` and `detect_white_bar()` get replaced.
- That unlocks the 4 recordings (164259, 174248, 175817, 175944) where the cable fully covers the bar and color/edge can't see it.
