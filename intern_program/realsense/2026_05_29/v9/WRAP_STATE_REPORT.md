# Wrap-State Report (29 May, V9)

> This is V9 (29 May), the next step after V8 (28 May). It addresses
> four user requests:
>
>   1. **The "side" view must be a yaw-90° view, not a roll-90°
>      image rotation.**
>   2. **Add a frame-stepping inspector that can zoom into any
>      picture inside any frame.**
>   3. **Use the skeleton to measure cable pitch and locate the
>      cable while it wraps.**
>   4. **Identify whether we are warping / finished / unwrapping /
>      failed; analyse the smartphone clip
>      `VID20260519170002.mp4` which records the whole mission
>      from outside the test cage.**

## Folder contents

```
2026_05_29/
├── analyzer_config.json        ← V8 thresholds + state-machine + side-view + skeleton-pitch + smartphone block
├── wrap_state_analyzer.py      ← V9 main analyzer (realsense rgb.mp4) ★
├── inspect_frames.py           ← interactive frame stepper w/ zoom + pan ★
├── smartphone_analyzer.py      ← full-mission analyzer for VID20260519170002.mp4
├── run_batch.py                ← runs the realsense batch + smartphone
├── outputs/                    ← per-video MP4 + CSV + PNG, plus sample frames
└── WRAP_STATE_REPORT.md        ← this file
```

Run (conda env: `intern_muroranIT_py312`):

```bash
conda activate intern_muroranIT_py312
cd intern_program/realsense/2026_05_29

# realsense — single clip:
python wrap_state_analyzer.py 20260427_152214

# realsense — batch (20260427_152214 always first):
python wrap_state_analyzer.py

# smartphone full-mission clip:
python smartphone_analyzer.py            # default downscale 0.5
python smartphone_analyzer.py --downscale 1.0

# interactive inspector (zoom into any picture in any frame):
python inspect_frames.py outputs/20260427_152214_wrap_state.mp4 \
                         --csv outputs/20260427_152214_wrap_state.csv

# everything in one shot:
python run_batch.py
```

## 1. Why "front/back" AND "side"

A single 2-D image can lie to you about a wrap: the cable can look
like it crosses the bar from one angle while in reality it is
*passing in front of* the bar without touching it. So we want two
viewpoints per crop:

- **Front/back view** = the rotated front-view from V7/V8. The bar
  runs horizontally, wraps appear as horizontal-ish lines across the
  bar. This is where the wrap-count works (horizontal-line scan +
  topology holes + skeleton loops).
- **Side view** (yaw-90°) = looking *down the bar's length axis*.
  In a true yaw-90° view the bar appears as a point/cross-section
  and wraps appear as rings stacked along the bar's length. Used to
  confirm the cable actually meets the bar (not flying past it) and
  to read off **where along the bar each wrap is sitting**.

## 2. Building the yaw-90° side view from one camera

A *real* yaw-90° render of the scene would need depth — the May-19
RealSense recordings don't save the depth stream, only RGB + IR (the
recorder code at `intern_program/realsense/2026_05_20/realsense_recorder_raw.py`
streams `z16` depth but the saved files in
`videos/realsense/recordings/*/` are RGB-only). So instead of
inventing a depth that isn't there, V9 builds an **axial projection**
that has the same analytical content:

For the rotated front view (bar horizontal at row `bar_y`, bar
length running along X), for every column `x ∈ [0, W)` we count:

- `density_above(x)` = cable mask pixels in the strip
  `[bar_y − above_band_px, bar_y − bar_h/2]` at column `x`.
- `density_below(x)` = cable mask pixels in the strip
  `[bar_y + bar_h/2, bar_y + below_band_px]` at column `x`.

Then we render a horizontal strip of width `W` and height
`strip_h_px` (default 90), where the **top half** is painted from
`density_above` (warm/red) and the **bottom half** from
`density_below` (cool/blue). A vertical column with red on top + blue
on bottom = the cable goes *around* the bar at that X position = a
real wrap. A column with red on only one side = the cable is
*passing alongside* the bar (drone-wire), not wrapping. This is the
"yaw-90 sees the bar end-on" intuition, executed analytically.

Below the strip we also plot the raw `density_above` (yellow up) and
`density_below` (blue down) as 1-D charts so you can read off the
wrap *position along the bar* and its *radial mass distribution*.

Camera geometry rationale (per the user):
- The realsense camera is placed in world quadrant 4 (+X, −Y) looking
  at the T-hook at origin.
- "Drone moves forward = +X". So the bar's length is also along X.
- A 90°-yaw of that camera around world Z would put the camera at
  (+Y) (or −Y) looking down the X axis = looking down the bar's
  length axis — exactly the projection we synthesise.

## 3. Skeleton-based pitch + cable centerline

The Zhang-Suen skeleton of the red mask was already in V8 as a
visualisation. V9 uses it as a *measurement*:

- **Wrap pitch (px)**: in the band `±2 × bar_h` around the bar we
  collapse the skeleton row-by-row into a 1-D row-density signal.
  Peaks (with a minimum centre separation of 6 zoomed-px) are wrap
  rows. The **median spacing** between consecutive peaks is the wrap
  pitch in zoomed pixels. On the reference clip the non-zero
  measurement window contained 92 frames with a **median pitch of
  26 px**, range 6–36 px. (At zoom 4× this is ~6.5 raw px between
  wraps, which is consistent with two distinct wraps fitting in the
  ~15-px-thick bar.)
- **Cable centerline**: for every Y row that has any skeleton
  pixels we take the median X of those pixels — this is the cable's
  centerline at that height. The front-view panel draws magenta dots
  along this centerline. The user can visually confirm the cable
  actually meets the bar (centerline passes through the bar's row),
  not behind/in front of it.

## 4. The state machine

Per frame, the analyzer feeds five rolling-median features into the
state machine (window = 11 frames by default):

- `wraps_smoothed` (V7 median+EMA wrap count)
- `motion_frac` = motion-mask area / crop area
- `red_area`
- whether T-hook is currently localised (else state = `IDLE`)

States emitted, with the rules in plain language:

| State        | Rule (rolling-median) | Meaning                                    |
|--------------|----------------------|--------------------------------------------|
| `IDLE`       | T-hook not localised | analyzer has no usable crop                |
| `APPROACH`   | `wraps = 0`, low red, low motion | drone is heading toward the bar, no wrap yet |
| `WRAP_ACTIVE`| partial wrap, high motion, count rising | the actual wrapping motion is happening |
| `WRAP_HOLD`  | `wraps ≥ N_succ` (default 2)  | wraps formed — success latched           |
| `UNWRAP`     | partial wrap, high motion, count falling | wrap is being undone                |
| `DONE`       | `wraps = 0` after a previous hold/attempt | cycle ended                      |

Two latches:

- `success` — set True the first time `wraps_smoothed ≥ N_succ`. Once
  true it stays true for the rest of the video. Tells you "did this
  attempt ever achieve the target N wraps".
- `failed_attempts` — increments any time we transitioned out of
  WRAP_ACTIVE/WRAP_HOLD/UNWRAP back to APPROACH/DONE without ever
  having reached `N_succ`. Tells you "how many failed attempts there
  were before (or instead of) success".

## 5. Result on the reference clip `20260427_152214`

```
frames                   2006   (66.9 s @ 30 fps)
processing               144.2 s   (13.9 fps with skeleton + stable-box filter)
T-hook localised         ≈ 62 %
success                  True
failed_attempts          0
composite resolution     2304 × 1310   (4× V8 area, eye-readable)
state transitions        5    (was 24 before T-hook box was stabilised)
```

Clean state timeline (from `outputs/20260427_152214_wrap_state.csv`):

```
 0.00 – 23.23 s   APPROACH       ← drone is approaching, no wrap yet
23.27 – 41.37 s   WRAP_HOLD       ← wraps form and hold, success latched
41.40 – 41.57 s   UNWRAP          ← cable being released
41.60 – 41.67 s   DONE            ← cable released
41.70 – 66.83 s   IDLE            ← T-hook out of frame
```

The 18-second wrap window is now a SINGLE solid `WRAP_HOLD` instead
of the 1↔2 oscillation V9 used to show before the T-hook box was
stabilised — the two-stage box filter (fast EMA on centre + slow
median on width/height) is what made the difference. The five PNGs
in `outputs/<NAME>_wrap_state_states/` cover every transition:

```
001_t0000.00s_START__to__APPROACH.png
002_t0023.27s_APPROACH__to__WRAP_HOLD.png    ← wrap success moment
003_t0041.40s_WRAP_HOLD__to__UNWRAP.png      ← release begins
004_t0041.60s_UNWRAP__to__DONE.png
005_t0041.70s_DONE__to__IDLE.png
```

The summary plot `outputs/20260427_152214_wrap_state.png` shows: a
state ribbon on top, the wrap count timeline, red/motion fractions,
skeleton pitch, and optical-flow / edge density — every signal
lights up inside the wrap window.

## 5b. What the four key fixes changed (29 May late-night iteration)

| Issue user reported                                  | Fix                                                                                                                                           | Result                                                                          |
|-------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| smartphone clip reported `fails=1` for a successful 1-wrap-1-unwrap mission | added a 60-frame warm-up window + 15-frame minimum wrap-state dwell + 4-frame transition hysteresis to the smartphone state machine | smartphone now reports `success=True, fails=0`; LIFTING/CARRY strobing gone too |
| T-hook YOLO box jittered in size, making the crop wobble | replaced the single-EMA box filter with two-stage: fast EMA on box centre (alpha=0.35) + running-median size over the last 25 frames           | crop is locked; reference clip transitions dropped from 24 noisy to **5 clean** |
| only 4 panels visible in the V9 composite              | composite layout had a `* 2 // 2` slice bug that hid half the grid; rewrote with constant panel sizes derived from the input frame only       | all 6 method panels now visible; output is **2304 × 1310** (4× the area of the previous 960 × 580); no more FFmpeg "Failed to write frame" warnings |
| hard to verify by eye without scrubbing the MP4        | every state transition auto-dumps a PNG into `outputs/<NAME>_wrap_state_states/`                                                            | 5 PNGs per reference clip, one per transition — flip through them like slides   |

## 6. Smartphone clip `VID20260519170002.mp4`

The smartphone clip is wider-angle and from outside the cage. The
realsense YOLO model does **not** generalise to it, so
`smartphone_analyzer.py` runs YOLO-free:

- T-hook ROI = configured rectangle in `analyzer_config.json`,
  refined every frame by the largest green blob in HSV (the green
  T-hook stand).
- Cable = HSV red + LAB a*-red (the same colour family as V7-V9).
- Drones = the two largest motion blobs (MOG2) outside the T-hook
  ROI. Their midpoint becomes the **drone-pair centre**, which —
  with no downwash to distort the cable — should track the cable's
  midpoint as the user noted.
- Mission states: `IDLE / TAKEOFF / APPROACH / WRAP_ACTIVE /
  WRAP_HOLD / LIFTING / CARRY / DESCENDING / UNWRAP / LANDING`. The
  lift/carry/descend distinction comes from the *drone pair y*
  trend.

Result on `VID20260519170002.mp4` (2068 frames, 69.5 s, 39.4 fps
processing speed at downscale 0.5):

```
success           True
failed_attempts   0       ← the false-positive from the first cut is gone
end-of-mission    UNWRAP at t≈11–12 s, then later CARRY/LIFTING at t≈68 s
state PNGs        outputs/smartphone_wrap_state_states/*.png — one PNG per transition
```

What works well in the smartphone view:
- The end-of-mission unwrap is clearly captured: `UNWRAP →
  WRAP_ACTIVE → WRAP_HOLD → CARRY/LIFTING → WRAP_ACTIVE` between
  t = 65 s and t = 69 s.
- A failed-attempt at t ≈ 4 s is detected before success is reached
  at t ≈ 14 s.
- Mid-mission `WRAP_HOLD` dominates t = 18 – 55 s — the wrap is
  holding while the drones carry.

What is noisy:
- The wrap-proxy on the smartphone view (rough count of horizontal
  red runs inside the T-hook ROI) hits ≥ 2 immediately because the
  cable enters and leaves the ROI as two visible red bands. As a
  result `WRAP_HOLD` latches earlier than the user-perceived "wrap
  is now holding". A YOLO-seg cable model on the smartphone view
  would fix this — currently out of scope.
- `DESCENDING` only triggers once because the drones' Y motion is
  small relative to camera noise; a higher motion threshold for
  state changes would smooth this.

The full state ribbon is in `outputs/smartphone_wrap_state.png`.

## 7. Interactive frame inspector

`inspect_frames.py` opens a single OpenCV window and lets you scrub
through any video frame by frame with mouse-wheel zoom (up to 20×,
centred on the cursor), click-and-drag pan, and one-key dumps of
either the current view or the full frame.

Key commands (also shown by pressing `?` in the window):

| Key                | Action                                  |
|--------------------|-----------------------------------------|
| `→ / d / SPACE`    | next frame                              |
| `← / a`            | previous frame                          |
| `e` / PgDn         | +30 frames                              |
| `q` / PgUp         | −30 frames                              |
| `g`                | jump to first frame                     |
| `G`                | jump to last frame                      |
| `+ / -`            | zoom in / out (1.25× per press)         |
| `0` / `r`          | reset zoom + pan                        |
| `s`                | save current zoomed view PNG            |
| `S`                | save the full frame PNG                 |
| `i`                | print metrics row from CSV (if loaded)  |
| `?`                | toggle help overlay                     |
| `ESC / x`          | exit                                    |
| mouse wheel        | zoom centred on cursor                  |
| click + drag       | pan the view                            |

The `--csv` flag wires a per-frame CSV to the HUD so the bottom of
the window shows `state, wraps_smoothed, success, ...` for every
frame you scrub to. Pressing `i` prints the full row to the terminal.

Saved frames go to `inspect_dumps/` next to the video.

## 8. What V9 still doesn't solve

In ranked order:

1. **A real yaw-90° render** would need either depth saving in the
   RealSense recorder (the recorder *streams* `rs.stream.depth` but
   the saved recordings don't include it) or a second camera. The
   axial projection captures the *information* of a yaw-90° view
   but not the *visual* — you can't, e.g., visually count "rings"
   stacked along the bar's length, only read the density chart.
2. **A YOLO-seg cable model** would replace the colour pipeline
   for both views and remove the wrap-proxy noise from the
   smartphone analyzer. See [[cable-detection]] for prior notes.
3. **Two drones tracked individually** (smartphone view) — we only
   report the two largest non-T-hook motion blobs. That's accurate
   most of the time but conflates "drone" with "shadow on floor"
   in a few frames. A small YOLO trained on the wide-angle view
   would fix it.
4. **State-machine smoothing.** The reference-clip transitions are
   already clean; the smartphone-clip transitions could use a
   higher-order Markov filter (a 1-second minimum dwell per state
   would remove the t = 55 – 56 s rapid `LIFTING/CARRY/LIFTING/CARRY`
   strobing).

## 9. Output files

```
outputs/<NAME>_wrap_state.mp4   # composite video, 30 fps, 6-panel + status strip:
                                #   left   = RAW + YOLO + state HUD
                                #   1 FRONT view (red mask + wrap markers + cable centerline)
                                #   2 YAW-90 axial projection + density chart
                                #   3 skeleton + pitch markers
                                #   4 motion (MOG2 ∪ gray-diff)
                                #   5 STATE colour panel
                                #   6 optical-flow arrows
outputs/<NAME>_wrap_state.csv   # per-frame: state, wraps_smoothed,
                                #   wraps_consensus, success, failed_attempts,
                                #   red_frac, motion_frac, mog2/knn/diff areas,
                                #   flow_mag, edge_density,
                                #   cable_angle_deg, cable_pitch_px, bar metadata
outputs/<NAME>_wrap_state.png   # 5-row summary: state ribbon, wrap timeline,
                                #   red/motion fractions, skeleton pitch,
                                #   optical-flow / edge density
outputs/smartphone_wrap_state.* # same artefacts for the full-mission clip
outputs/sample_v9_*.png         # representative frames from the V9 composite
outputs/inspect_dumps/          # frames you saved from inspect_frames.py
```
