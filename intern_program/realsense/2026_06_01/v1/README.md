# 1 Jun **v1** — wrap-state analyzer (V9 front-view edition)

> Two versions live under `2026_06_01/`: **`v1/`** (this one) and
> **`v2/`** which adds a much smoother skeleton. v1 is the baseline
> front-view edition.

This is **V9** (`../../2026_05_29/v9/`) kept intact and extended — nothing
was removed. It still loads the **vision_analyzer config + auto-generated
pipeline lib every run** (`_load_lib()` regenerates
`../../2026_05_27/analyzer_pipeline_lib.py` from
`vision_analyzer/2026_05_26/export_mixin._EXPORT_LIB`, and reads
`analyzer_config.json`).

Run (conda env `intern_muroranIT_py312`):

```bash
python wrap_state_analyzer.py 20260427_152214   # single clip
python wrap_state_analyzer.py                    # batch all clips
python inspect_frames.py outputs/20260427_152214_wrap_state.mp4 \
       --csv outputs/20260427_152214_wrap_state.csv
```

## What 1-Jun adds

**A. Front-view (NON-rotated) measurement** — `frontview_wraps()`.
Wraps + pitch are measured directly on the un-rotated red mask, in the
raw image coordinates the user analyses. **Panel 1** now shows that raw
front view (bar drawn at its true ~23° tilt), not the rotated crop.

**B. Drape vs. wrap (the "2-shape" fix).** When the cable is first laid
over the top of the hook it makes two hanging strands that the old
counter read as *2 wraps*. A real wrap **encloses** the bar (a closed
background hole behind the loop); a drape encloses nothing. So a wrap is
only counted when it encloses the bar (`require_enclosure_for_wrap`).
The drape is reported as the new state **PLACED** with `front_wraps=0` —
never as 2 wraps. The visible strand count is still reported separately
as `front_crossings` (incl. the drape) so nothing is hidden.

**C. Per-wrap pitch (front view).** Spacing along the bar between
consecutive wraps (or, until a full loop resolves, between the visible
strand crossings). Drawn as `NN px` labels under each gap in Panel 1 and
logged as `front_pitch_px`.

**D. Stronger box low-pass / high-pass anti-shake.** The front view shook
because the YOLO box wobbled every frame. `HookFinder` now uses a slower
centre EMA, a larger size-median window, **and a jitter dead-band**
(high-pass: sub-threshold motion is dropped). On `20260427_152214` the
emitted crop box is now **identical frame-to-frame in 99.4 % of frames**
(median Δ = 0 px). Tunable in `analyzer_config.json → box_stabilizer`.

**E. Panel 3 skeleton fix.** The skeleton is computed on the *rotated*
mask; it used to be drawn on the *un-rotated* crop, so it never lined up.
**Panel 3 now shows the rotated crop** (rotated only at display time) so
the skeleton overlay matches the cable in the image.

**F. Side projection (Panel 2) — no rotation.** It now counts straight on
the un-rotated front view, **relative to the real (tilted) bar**: per
column, cable pixels *higher* than the bar = HIGH/above (yellow, up),
*lower* than the bar = BELOW (blue, down). `axial_side_view_front()`.

**G. Panel 3 anti-shake.** The rotated skeleton wobbled because the bar
angle/centre jittered a degree or two per frame. `BarStabilizer`
low-passes (EMA) + dead-bands the bar geometry before the rotation, so
the de-rotated picture holds still — bar angle is now identical
frame-to-frame in **98.9 %** of frames. Tunable in `bar_stabilizer`.

**H. Skeleton in its own video + snapshots.** Panel 3 is also written as
`outputs/<name>_skeleton.mp4`, plus PNG snapshots in
`outputs/<name>_skeleton_frames/` (every state change + every
`skeleton_video.snapshot_every` frames) for frame-by-frame analysis.

**I. Smartphone analyzer removed.** `smartphone_analyzer.py`, its config
block, and the `run_batch.py` call were deleted — we don't process the
phone clip anymore.

## New CSV columns

`front_wraps, front_placed, front_crossings, front_holes, front_pitch_px`
(in addition to all the V9 columns, which are unchanged). The old rotated
count is still logged as `wraps_consensus` and shown as `rot=` in the HUD.

## Note on this clip

Under the stricter "a wrap must go *around* the bar" definition, the
`20260427_152214` clip is mostly **PLACED (drape)** — the cable rarely
forms a fully enclosed loop at this resolution, so `front_wraps` stays
low while the old rotated method reported `rot=2`. That is the requested
behaviour (don't count the 2-strand drape as 2 wraps). To instead count
the visible strand crossings as wraps, set
`wrap_state.frontview.require_enclosure_for_wrap = false`.
