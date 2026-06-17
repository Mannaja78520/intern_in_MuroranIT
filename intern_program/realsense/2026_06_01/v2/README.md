# 1 Jun **v2** — wrap-state analyzer (V9 front-view, smooth skeleton)

> ## Config model (important)
> Cable **detection is GUI-driven**. The cable mask is now produced *entirely*
> by the vision-analyzer pipeline from **`analyzer_config.json`** (HSV/LAB
> mode + params + RGB pipeline + branches + combine) — there is no bespoke
> colour code in the program anymore (the old `hsv/lab/green-recovery`
> helpers were removed). Tune the cable detection in the GUI
> (**`vision_analyzer/2026_06_02`** — adds directional GaussBlur KX/KY),
> save, and the program detects exactly the same thing. The program
> regenerates its pipeline lib from that GUI's export
> (`analyzer_pipeline_lib.py`, created on first run).
>
> - **`analyzer_config.json`** = GUI-owned **detection** only. Safe to load &
>   save in the vision analyzer.
> - **`program_config.json`** = program-only **logic** (kept separate so a GUI
>   save can never wipe it): `cable_mask_key`, `box_stabilizer`,
>   `bar_stabilizer`, and the whole `wrap_state` block (frontview, state
>   machine, side projection, skeleton, panels, smooth_skeleton).
> - **`cable_mask_key`** (in `program_config.json`) picks which GUI output is
>   the cable mask: `"rgb_mask"`, `"combined"`, or `"up_<branch>"`. So you can
>   build separate **branches** in the GUI (e.g. cable, MOG/motion, T-hook),
>   **combine** them, and point the program at the result.
>
> Run: `python wrap_state_analyzer.py 20260427_152214`
> (add `--config <file>` / `--program-config <file>` to override).
>
> ---
> **v2 difference vs `../v1/`:** the skeleton (panel 3) is smoother but
> still sits **ON the cable** (v1's skeleton is on the cable but spiky and
> broken into fragments). It is now found on the **RAW (non-rotated) red
> mask — the same image the cable is detected in — and then rotated with
> the crop** (same matrix), so image + skeleton turn together and the line
> stays on the cable (no rotate-then-skeletonise artefacts).
> `SmoothSkeleton`: small local close → skeletonise → prune short spurs →
> **directional gap-bridging** → thicken → drop specks → **total-area gate**
> (so start-up frames with only scattered red show NO skeleton instead of
> noise everywhere).
>
> The bridging is the key part. Instead of a big isotropic close (which
> fattened the mask and merged a *different* cable passing nearby, yet
> still couldn't jump the larger gaps where the red is lost over the green
> hook), we link two skeleton fragment **ends only when they are collinear
> end-to-end** (`bridge_max_angle_deg`), up to `max_bridge_px` apart:
>   - a cable that simply passes **sideways** nearby is never joined (it
>     fails the angle test no matter how close), and
>   - the **same cable** is re-linked across a gap even when the next piece
>     is far away (as long as it's in line).
> This reconnects the cable through the green-occlusion dropouts without
> over-merging. It is NOT a centroid/fit line (an earlier attempt did that
> and drifted into the gap *between* the two strands — off the cable — so
> it was scrapped). Tunable in `program_config.json →
> wrap_state.smooth_skeleton`. Everything else is identical to `../v1/`.
>
> **Cable over the green hook:** the bespoke `cable_over_green` recovery was
> **removed** (detection is GUI-driven now). Recover the cable over the
> green by tuning the detection in the GUI — lower `S_min`/`V_min` to catch
> the desaturated cable on the green, or put it in its own branch — and the
> directional skeleton bridge still spans whatever gap remains.
>
> **Screenshots**: besides the skeleton video/frames, the 4 main views
> (raw / front / side / skeleton) are saved per snapshot to
> `outputs/<name>_panels/` (`wrap_state.panel_shots`).
>
> Limit: bridging needs at least a *little* cable on each side of a gap to
> get the direction; if the red detection drops out completely for a long
> stretch there's nothing to line up, so a gap can remain. Raise
> `max_bridge_px` / `bridge_max_angle_deg` to bridge more (at the risk of
> wrong joins).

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
