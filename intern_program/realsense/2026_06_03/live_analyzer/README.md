# 3-Jun **live_analyzer** — run it yourself: full-frame depth focused on the T-hook, measure any pixel

> **New on 3-Jun:** the bar finder is now **`hybrid`** — it borrows the
> **`2026_06_01/v2`** finder's reliable bar **line / angle** (searched in the
> *upper* box, so it ignores the base) and then **trims the L/R endpoints along
> that line using depth**, keeping only the near-foreground on-bar run. That
> fixes v2's habit of running the ends into the **background**, tolerates the
> **T-hook rotating** (a foreshortened bar is just a shorter run), and rejects
> the **base / other objects**. Plus a **low-pass** (EMA + dead-band) so the bar
> and its measurements **don't shake** (`l`), and the YOLO box grown to **110 %**.
>
> Earlier feedback: *run it myself; use the 2026_06_01/v2 config; full-frame
> depth focused on the T-hook; measure the pixel I want.*

## What it does

- **Runs interactively by default** — you open the window and drive it. It
  does **not** auto-export a video (use `--render` if you want the file).
- Cable detection uses the **`2026_06_01/v2` GUI config** (its HSV/LAB
  `params` + the YOLO model in `export_yolo`).
- **Depth-Anything runs on the WHOLE frame** every frame; the right panel
  shows that full-frame depth with the **T-hook (YOLO) outlined as the
  focus** — nothing is masked to white.
- **Every measurement is shown in TWO types** (cursor, clicked points, and the
  bar): **XYZ** — the full 3-D back-projection `(X,Y,Z)` and the straight-line
  3-D distance — and **rel (depth only)** — computed from the camera distance
  alone: for a point that's its depth `Z`, for a distance it's the depth
  difference `|ΔZ|`. Both are always shown, not just one.
- **Move the cursor anywhere** over the left view to measure that pixel — `px`,
  `XYZ (X,Y,Z) mm`, `XYZ dist`, and `rel (depth only)`.
- **A clicked point FOLLOWS its feature** — it is a *point of interest* that is
  tracked frame-to-frame, so when the spot it sits on **moves** (the cable, a
  hook tip) the marker moves with it and its measured depth / 3-D keeps
  describing the **same physical point as it changes over time**. Click one
  point to watch its `XYZ` + `rel (depth only)` change; click two to watch the
  **XYZ distance** and the **rel (depth only)** distance `|ΔZ|` between two
  moving points change. Toggle following with **`f`**.
- Works on **any clip**. Metric scale: if the recording has a RealSense
  depth still it is anchored exactly; clips without one (like
  `20260427_152214`) borrow a May-20 still's scale and are labelled
  **APPROX** (or pass `--relative` for raw relative depth).

## Window

All the **text is in a header banner ABOVE the video**, laid out in well-spaced
rows so nothing overlaps: **title** (name · frame · zoom), **status** (depth
anchor · bar mode), the **BAR** row (`L (x,y)  R (x,y)  NNN px`), the **L-R
length** row (the bar's real length from the camera distance + each end's
distance), and **pitch**; with the live **CURSOR** and **POINT(S)** read-outs in
their own column on the right (POINT shows `TRACK ON/OFF` and, per tracked
point, the match score / `LOST` flag). The image itself stays clean so you can
see exactly where the T-hook is.

```
+-----------------------------------------------------+
|  HEADER: name f/n zoom anchor | CURSOR .. | POINTS .|
+-----------------------------+-----------------------+
|  RAW + overlay (clean)      |  DA depth (full frame)|
|   T-hook outline, bar,      +-----------------------+
|   cable, wraps, cursor      |  cable mask (v2)      |
+-----------------------------+-----------------------+
```

## Run (conda env `intern_muroranIT_py312`)

```bash
# interactive — YOU drive it (needs a display)
python live_analyzer.py /home/mannaja/intern_in_MuroranIT/intern_program/videos/realsense/recordings/20260427_152214/rgb.mp4
python live_analyzer.py 20260520_180258            # a recording name also works
python live_analyzer.py 20260427_152214 --relative # raw relative depth, no mm

# only if you want a file instead of driving it live:
python live_analyzer.py 20260427_152214 --render [--max-frames N]
```

**Select the video (incl. from source):** a **video slider** + **number keys
1‑9** pick from the pool of recordings (default: **all** recordings under the
recordings root; set another with `--source DIR`), and **`o`** opens a file
dialog to browse to any video anywhere. Switching is instant (shared models).

**Controls:** `SPACE` play/pause · **video slider / `1`‑`9`** pick recording ·
**frame slider** scrub · `←/→` step 1 ·
`,`/`.` step 10 · move mouse over the **left** view → measure · **left-click
= drop a point of interest** that **follows its feature** (1st + 2nd click make
a pair; a 3rd click starts a fresh pair) · **`f` = following on/off** ·
right-click = undo last · **`c` = clear all** · **pick the zoom yourself**:
drag the **zoom slider**, scroll the **mouse wheel** (zooms toward the
cursor), or `+`/`-` (and `z` jumps to the next 1/2/4/8× preset) · **click the
depth overview** (right) to pan the zoom · `0` reset pan to the T-hook ·
`s` save screenshot · `q` quit.

**Points of interest that move with the scene:** each clicked point grabs a
small image patch as a template and is **re-located every frame** by template
matching in a local window (`tracker` block in `analyzer_config.json`:
`template_half_px`, `search_radius_px`, `match_threshold`), so it stays on the
**same physical spot** as that spot moves and its readout updates accordingly.
A single point shows its **live 3-D / depth**; two points show **each point's
own 3-D (X,Y,Z)** plus the **3-D distance** and **depth gap** between them —
all changing frame-to-frame. If a match is too weak the point **holds its last
position** and is drawn **orange / `LOST`** (raise `search_radius_px` for fast
motion, or lower `match_threshold` to hold on harder). Turn following off with
**`f`** to pin points to fixed pixels instead; `c` clears everything.

**The bar finder is `hybrid` (default) — v2 line angle + depth-trimmed ends
(cycle with `m`).** The **`2026_06_01/v2`** finder (`_bar_hough` /
`_bar_white_green`) gives a **reliable bar line / angle**, searched only in the
**upper** part of the box so it **ignores the base/pyramid** — but its endpoints
sometimes run into the **background**. So we take that line's angle + centre and
**walk along it, trimming the L/R ends by depth**: keep the contiguous
**near-foreground (on-bar)** run; where the depth drops to the background marks
each end (`bar_fg_frac`, `bar_depth_band_frac`, `bar_walk_gap`). Result:
- the ends sit on the **real bar**, not the background overrun;
- it **tolerates the T-hook rotating** — a foreshortened bar is just a shorter
  on-bar run, so the T-point is still found;
- it **rejects the base / other objects** — the upper-box search skips the base,
  and the foreground gate (`bar_fg_frac`) drops a line that isn't on the near bar.

The two points are marked **`L`** and **`R`** on the bar, and the header shows
their pixel + XYZ. **`m`** cycles **`hybrid` → `depth` → `v2line`**: `depth` is
the DA-foreground top-bar finder (top edge per column, `top_bar_band_px` band,
blob at the topmost pixel — `tilt-proof`); `v2line` is the raw v2 Hough line.
Each falls back to the next. If there's **no T-hook box** the bar isn't found
(`bar: not found (no t-hook box)`).

**The bar LINE follows, is steadied, and is low-passed so it doesn't shake.**
The endpoints are re-detected **every frame**, steadied by a **median over a
small window** (`bar_smooth_win`, ±2), then passed through a **low-pass**
(EMA + dead-band, `bar_lowpass`) so sub-threshold wobble never reaches the
screen — the drawn bar **and its measurements hold still**. Toggle the low-pass
with **`l`** (`LP` in the title); toggle follow/held with **`h`** (`bar:HELD` =
one frozen static line). The title shows the mode, finder, and `LP`/`STAB`.

**When the T-hook leaves view, the bar HOLDS briefly then UNHOLDS.** If the YOLO
box isn't found, the last-seen bar is held for only **`bar_hold_frames`** frames
(~5–10, default 8) so a brief dropout coasts; if the T-hook is still gone after
that, the bar is **dropped** (`BAR not found (no t-hook box in view)`) rather
than freezing a stale line.

**Bar endpoints + length in both types.** The header reports, for each end, its
**pixel** location and its **XYZ** 3-D location (mm):
`BAR  L  px (lx,ly)  XYZ (x,y,z) mm` / `R  px (rx,ry)  XYZ (x,y,z) mm`. Then the
L-R line gives the length in two ways: **`XYZ`** — the straight-line 3-D distance
between the endpoints (the real bar length) — and **`rel (depth only)`** — the
depth difference `|Z_L − Z_R|` (how much one end is farther from the camera than
the other; ≈0 for a frontal bar, grows when the bar tilts in depth), plus the
pixel length. The depth is sampled just inside each end so it reads the bar, not
the edge/background. Needs a metric anchor; in `--relative` mode it shows `n/a`.

**Pitch scale.** `bar.length_mm` (185 mm) sets the wrap-pitch scale (mm/px =
`185 mm ÷ the followed bar's pixel length`, so it updates with the bar's apparent
size); it does **not** affect the depth or the L-R length. For an exact spot
check of either end, click it with the **point** tool. (The on-bar depth filter
from before still guards the held-mode measurement: it keeps only the nearest
consistent-depth samples so the **background behind the bar isn't measured** —
`bar.depth_band_mm` / `min_inlier_frac`.)

The left view starts at **1× (full frame)** (`zoom_default` in
`analyzer_config.json`); zoom in yourself with the slider/wheel/`+`. Zoom
only magnifies the *display* — the cursor still maps back to true pixels, so
the measured depth / 3-D are unaffected.

## Why the distance drifts over time (and how to stop it)

Depth-Anything is **monocular and normalised per frame** — it computes
*relative* depth independently each frame and we pin it to mm with one fixed
anchor, so the **same static point's mm value floats frame-to-frame** (worse
on 152214, where the anchor is borrowed/approx, and whenever the cable/drone/
lighting changes the scene). Within one frame the numbers are consistent;
only *across* frames do they breathe. A real RealSense sensor (the May-20
clips) doesn't drift like this.

**Fix — `t` (or `--stabilize`):** rescales each frame's depth so the static
**T-hook region holds a constant depth**, cancelling the per-frame breathing
for everything static (the moving cable still moves). Measured on 152214 at a
fixed structure point, the depth spread over a span of frames dropped from
**±262 mm to ±54 mm** (~5×). Assumes the camera + T-hook don't move. The
title shows `STAB` when it's on. Or just **pause and measure on one frame** —
no drift within a frame.

## Notes

- The interactive window needs a display. On a headless machine it prints a
  message and exits (it won't silently export) — use `--render` there.
- `20260427_152214` has **no RealSense depth**, so its metric scale is
  **APPROX** (borrowed from `20260520_180258`, same camera; fit R²≈0.98).
  Relative depth comparisons (which pixel is nearer) are always valid.
- T-hook box + bar are detected **per frame** (no calibration still needed),
  so it runs on clips that have none. The YOLO box is grown to **110 %**
  (`yolo_box_scale`) about its centre so the T-hook isn't clipped at the edges.
- `bar.length_mm` is the **measured 185 mm** (affects only the wrap pitch,
  not the cursor depth) — change it in `analyzer_config.json` if it differs.
- Detection params live in `../../2026_06_01/v2/analyzer_config.json`
  (path in this folder's `analyzer_config.json → v2_config`); the
  Depth-Anything model in `../../2026_06_01/depth_anything_test/`.
