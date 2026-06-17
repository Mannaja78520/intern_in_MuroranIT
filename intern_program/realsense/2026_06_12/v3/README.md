# 12-Jun **v3** — manual bar-pitch tool (= v1 + L/M/R marker toggle)

> **v3 is the MANUAL tool** (same as v1). The only addition: press **`k`** to
> cycle the **L/M/R markers** between **full → small dot → hidden**, so the big
> markers don't cover the bar / cable. **v4** is the AUTOMATIC twin (YOLO-pose +
> cable detection) and reuses this file's maths.

Runs like `../../2026_06_01/v2` (by recording name, on the RGB clip), but
the **bar is the keypoint**: it **focuses (zooms) on the T-hook** (top-left,
the only area you click) and shows the **RAW frame BESIDE it** (top-right, with
the focus box) — the raw image never overlaps the markable view. The whole
window is **fitted to the screen** so the HUD and the side panel are never cut
off (lower `display.interactive_max_h` if your screen is small).

## What you do (manual)

1. **Mark the bar** — click its **Left (`1`)**, **Right (`3`)** and a third
   point **M (`2`)** that lies **on the bar**. `M` is what lifts the answer
   into **3-D** — with only `L` and `R` you can only see the 2-D line.
2. **Tell it where `M` sits on the bar** — `m_pos_frac` (default **0.5** = the
   centre; `,`/`.` nudge ±0.05, or `--m-frac`). This is `M`'s **physical**
   position from `L`, **not** where it lands in the image: because the bar is
   tilted in 3-D, the physical centre can *project* near `L` or near `R`, and
   that off-centre projection is exactly the foreshortening that gives the
   depth + tilt. The program must know the physical fraction — 3 collinear
   image points alone can't find 3-D without it.
3. **Set the bar length** — physical crossbar length, default **185 mm**
   (`[` / `]` nudge ±5 mm, or `--bar-length-mm`).
4. **Mark where the cable touches** the bar — `0` for cable mode, then click
   each touch point.

## What it computes (pure geometry — **no RealSense depth, no Depth-Anything**)

Everything is from the **3 marked points + the known 185 mm + the camera
intrinsics** (pinhole). No depth pixel is ever read.

- **Bar slope + depth tilt (the bar's geometry).** The bar's **slope** is its
  in-image angle. The **depth tilt** (out-of-plane, + which end is nearer)
  comes from the 3-point foreshortening: `M`'s **physical** position on the
  bar is `s = m_pos_frac`, its **image** position is `t = |Lm|/|LR|`, and the
  gap between them gives the depth **ratio**:

  ```
  t/(1−t) = (s/(1−s))·(Z_R/Z_L)   ⇒   Z_L/Z_R = (s/(1−s))·((1−t)/t)
  ```

  *We do NOT report the absolute camera→bar distance* — the pitch only needs
  the **ratio** (tilt) + the slope + the known 185 mm, not how far the camera
  is. *Mark only `L` and `R` (no `M`) → fronto-parallel (ratio = 1, no tilt).*
- **Cable pitch — ONE linear list along the bar.** Because the bar's slope and
  depth ratio are known, every cable mark maps to its **real position in mm**
  along the bar with one continuous (perspective-correct) calculation:

  ```
  s = t·Z_L / (Z_R·(1−t) + t·Z_L)     pos_mm = s · 185
  ```

  **Pitch = the spacing in mm between consecutive marks** — a single list
  (linear along the real bar). No before-M/after-M split is needed; the 3-D
  geometry already handles the perspective. The HUD shows **both** the
  `pitch tilt (M)` (this perspective-correct one, uses M) **and** `pitch linear`
  (positions straight from the linear scale, no tilt) so you can compare — each
  is **labelled** which method / whether M is used. (With no `M` the ratio is 1,
  so the two are identical, shown as one `PITCH … [linear, no M]` line.)
- **Scale display ("1 px = X mm") + a mm-ruler that shows it changing.** The
  scale is **not constant** along a tilted bar — 1 px covers **more mm** toward
  the farther / compressed end. The HUD shows the **two local scales**
  `L-M 1px=… mm` and `M-R 1px=… mm` (you see it grow, e.g. bigger on the right
  when the right is farther / `M` is near the right), and a **mm-ruler is drawn
  along the bar** with ticks every `ruler_mm` (20 mm) at their perspective-
  correct pixel positions — the ticks **bunch up** on the compressed side,
  showing the scale visually.
- **Side panel ("show like 2").** Built **only** from your cable marks — each
  is plotted along the **bar range (0…185 mm)**, lifted off the centreline by
  its **perpendicular distance to the bar line in pixels** (above the line =
  up/warm, below = down/cool). The **M tick sits where YOU marked M**
  (`M_mm = m_pos_frac·185`) — *not* a fixed 92.5. "Pixels above the line" =
  that perpendicular height.

## Run (conda env `intern_muroranIT_py312`)

```bash
# interactive — you click (needs a display)
python bar_pitch_manual.py 20260427_152214 --interactive
python bar_pitch_manual.py 20260427_152214 --interactive --frame 120

# headless / scriptable — pass the points, get a screenshot + JSON
python bar_pitch_manual.py 20260427_152214 --frame 120 \
       --bar  "318,191 348,176 378,166" \
       --cable "332,182 350,172 364,170 376,164"

python run_batch.py        # headless demo over a few clips
```

Coordinates in `--bar` / `--cable` are **original-image pixels** (`u,v`).
`--bar` takes **2 points** (L R, fronto-parallel) or **3 points** (L M R).

## Keys (interactive)

| key | action | key | action |
|-----|--------|-----|--------|
| `1`/`2`/`3` | place **L / M / R** | `0` | cable-touch mode |
| left-click | place current point | right-click | undo last cable / clear bar pt |
| `z` | clear bar points | `x` | clear cable points |
| `[` / `]` | bar length −5 / +5 mm | `,` / `.` | M-fraction −0.05 / +0.05 |
| `-` / `=` | zoom out / in | `f` | full frame ↔ zoom-to-T-hook |
| `w`/`a`/`s`/`d` | pan | `n` / `b` | next / previous frame |
| `k` | **L/M/R markers: full → small → hidden** | `i` | **hide / show description** |
| `p` | save (new numbered file) | `h` / `q` | toggle help / quit |

**Layout (one compact row):** the **marked** focus and the **clean FOCUS (no
overlay)** **side by side** · RAW + description on the right · side panel
(bottom). `k` hides/shrinks the L/M/R markers and `i` hides the description.

## Outputs (`outputs/<name>_fNNNNN_barpitch[_NN].*`)

Each interactive **`p`** save writes a **new numbered file** (`…_barpitch_01`,
`_02`, `_03`, …) so you can save **as many shots as you like** without
overwriting. (Headless runs use the plain overwriting name.)

- `…_barpitch.png` — focused view + overlays, the RAW thumb, the HUD, the side
  panel.
- `…_barpitch.json` — the marked points, the bar geometry (slope `in_plane_deg`,
  `mm_per_px`, `M_mm`, the depth ratio `Z_L/Z_R`, out-of-plane tilt, nearer
  end), the per-mark cable info (`pos_mm` tilt-corrected + `pos_mm_linear`),
  and `pitch_mm` (tilt) + `pitch_mean_mm` + `pitch_linear_mm`.

## Config (`config.json`)

`bar_length_mm` (185), `m_pos_frac` (where M sits, 0.5), `intrinsics` (D435i
640×480; auto-rescaled if the frame differs), `side_panel` bands/height,
`display` (fit-to-screen caps — **lower `interactive_max_h` if the bottom is
cut off**), `zoom` (auto-YOLO crop + caps), `video` default recording/frame,
`yolo` (only used to zoom to the T-hook and to auto-place the headless-demo
bar — never for measurement).

## Notes / limits

- The out-of-plane tilt is the **foreshortening** signal (the `s` vs `t` gap),
  so it is **sensitive to click precision** and to *where* you put `M`:
  - placing `M` near the **far** end makes the gap tiny → a 1–2 px click error
    can throw the tilt off by several degrees (a synthetic check at frac 0.3
    read 18° for a true 25°);
  - placing `M` at the **centre** (default) or toward the **near** end gives
    the most stable tilt.
  - The **3-D length is always pinned to 185 mm** and **which end is nearer**
    is robust; it's the tilt *magnitude* that is the delicate part.
  - You **must** give the correct `m_pos_frac` — mislabelling where `M` sits
    on the bar produces a wrong tilt. Mark only `L`/`R` if you just want the
    angle + a fronto-parallel depth.
- YOLO (`models/drone_t_hook.pt`) is **optional** — it only frames the view.
  `--no-yolo` skips it and shows the full frame.
- This is the **raw** (from-the-image) method the user asked for: it works on
  the plain RGB frame and needs no depth recording, so it runs on **any** clip
  — unlike `../../2026_06_01/depth_pitch` & `point_inspector` (RealSense depth)
  or `../../2026_06_02/` (Depth-Anything).
