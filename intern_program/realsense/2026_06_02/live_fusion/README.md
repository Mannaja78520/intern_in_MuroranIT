# 2-Jun **live_fusion** — RealSense to make stability, Depth-Anything for the depth

> *RealSense is seen only once (the calibration stills) and the scene isn't
> static every time — so don't keep using it as the depth. Use it only at the
> start to make stability, then use DA.* This version does exactly that.

## How it works (default)

RealSense is used **only to make stability**, never as the live depth:

1. it **anchors DA to metric** (`disp = a/Z + b`, R²≈0.98), and
2. it builds a **base** = per-pixel median of all 10 RealSense stills
   (+ DA-filled rod holes) used as a **stability target**.

Then **every frame the depth is Depth-Anything** (so it adapts when the scene
changes), but each frame's DA is **re-scaled so it matches the RealSense base
on the static pixels** (base valid AND not cable). RealSense keeps it from
drifting; DA gives the per-frame depth (incl. the moving cable).

### Drift at a fixed structure point (20260520_180258)

| depth source | drift over frames 200‑2300 |
|--|--|
| DA only (`../live_analyzer`) | **95 mm** (jumps more when the scene changes) |
| **default (RealSense-anchored, DA per-frame, base-matched)** | **40 mm** |
| `--freeze` (static scene frozen to RealSense) | **0 mm** (but doesn't adapt) |

## `--freeze` (the old behaviour)

If the scene really is static, `--freeze` is steadier: it **freezes the
static scene to the RealSense base** and uses DA only for the moving cable
(0 mm drift on static points). The default doesn't freeze, so it follows real
changes at the cost of a little residual DA wobble.

## Needs a RealSense still

Only the **May-20** recordings carry one, so the input must be one of those
(default `20260520_180258`). On `20260427_152214` (no RealSense) it stops
with a message — use `../live_analyzer/` there (DA-only, or its `t` stabilise
toggle).

## Run (conda env `intern_muroranIT_py312`)

```bash
python live_fusion.py                 # 20260520_180258
python live_fusion.py 20260520_180930
python live_fusion.py <clip> --render
```

Once it's open you can **switch between the 4 May-20 videos** with the
**video slider** or **number keys 1‑4** — no restart, instant (shared models).
Window, **zoom**, **cursor 3-D**, **pair measurement** are all reused from
`../live_analyzer/` (same controls). The title shows
`[metric (RealSense+DA fusion)]`, and the cursor no longer says "approx"
because the static depth is the real sensor. The depth overview panel is the
RealSense base.

## Notes / limits

- The base is the **empty rig** (still has no cable), so behind where the
  cable hangs the base holds the *background* depth; the cable's own pixels
  are swapped to DA, so the cable reads correctly while the static scene
  stays put.
- If the **red mask misses** part of the cable, those pixels show the
  background (base) depth; tune the cable mask in
  `../../2026_06_01/v2/analyzer_config.json`.
- Assumes the **camera + T-hook don't move** between the still and the video
  (true for these tripod clips). If they move, re-record the still.
- The moving cable still comes from DA, so it carries DA's usual per-frame
  wobble — but it's the thing that's actually moving.
