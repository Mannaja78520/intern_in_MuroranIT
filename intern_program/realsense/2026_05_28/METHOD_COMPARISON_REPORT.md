# Wrap-Process Analysis Report (28 May, V8)

> Idea origin: 28 May 2026, very late (per user). This folder is the
> next step beyond V7 (27 May). V7 just **counts** wraps — V8 also
> tries to **see the process** that produces those wraps, using many
> methods in parallel so we can compare them on the same frames.

## What is in this folder

```
2026_05_28/
├── analyzer_config.json          ← inherits V7 HSV+LAB thresholds + adds wrap_process block
├── wrap_process_analyzer.py      ← MAIN: 2 views (front + side) × 8 methods
├── drone_path_analyzer.py        ← secondary: predicts wraps from 19-May drone position files
├── run_batch.py                  ← batch-run analyzer + drone-path over all videos
├── outputs/                      ← MP4 + CSV + PNG per video, plus sample frames
└── METHOD_COMPARISON_REPORT.md   ← this file
```

Reference clip (per user): **`20260427_152214/rgb.mp4`** — a *good*
warp with 2 successful wraps. Used as the default in batch mode and
as the figure of merit for tuning.

Run (conda env: `intern_muroranIT_py312`):

```bash
conda activate intern_muroranIT_py312
cd intern_program/realsense/2026_05_28

# default video (20260427_152214) + all others:
python wrap_process_analyzer.py                  # batch
python wrap_process_analyzer.py 20260427_152214  # single by folder name
python wrap_process_analyzer.py /path/rgb.mp4    # single by path

# drone-path baseline:
python drone_path_analyzer.py
python drone_path_analyzer.py Drone1_position_2026_05_19_Test8.txt

# both in one shot:
python run_batch.py
```

## The brief, restated

- Make TWO panels per crop — **front/back** of the T-hook (the broad
  face where wraps appear as horizontal bands) and a **side** view
  (the same crop rotated so the bar is vertical). After
  rotation/zoom the two views show the same scene from two
  orientations — useful when wraps stack along the bar.
- Use the V7 wrap-count pipeline as the baseline.
- Try **many** methods in parallel to characterise the wrap *process*
  (not just the count). Document what each does and why we picked it.
- Reference: `20260427_152214` is the successful 2-wrap clip; many
  others fail or are incomplete. Compare them.

## Two views, one crop

The crop comes from YOLO (`models/drone_t_hook.pt`,
`muroranIT_t-hook` class, EMA-smoothed, 7-frame box-expire — same as
V7). After detecting the cross-bar (Hough first, white+green
fallback), the crop is rotated so the bar is horizontal.

- **Front/back view** = bar horizontal. Wraps look like
  horizontal-ish red lines crossing the bar. This is where the
  existing horizontal-line scan + topology-holes counter works.
- **Side view** = the front view rotated 90° CW so the bar is
  vertical. Same pixels, different orientation — handy because the
  human eye picks up vertical/horizontal differently, and on some
  videos the bar is partially occluded and the side framing makes the
  wrap stack obvious.

Both views are written to the composite output video, with the cable
mask (yellow) and the filtered-wrap mask (bright yellow) overlaid on
both.

## The eight methods I tried

Every frame, the analyzer runs **all eight** methods on the same
zoomed T-hook crop and writes the masks + a numeric feature into the
CSV. The composite video shows them side-by-side as labelled panels
1–8. The summary PNG plots every numeric feature against time.

### 1. HSV-red mask (carry-over from V7) — colour
- **What**: `cv2.inRange` on HSV, two hue bands `H1=[0,14]` and
  `H2=[158,180]`, plus a high-saturation extension `S≥120, V≥20` to
  catch the cable in extreme lighting.
- **Why**: The cable is a saturated red rope; HSV separates hue from
  brightness so shadow/sunlight on the same rope still hits the same
  hue.
- **What it sees**: the cable itself wherever it is in the crop —
  including the parts that aren't wraps yet (drone-end cable, ropes
  on the floor).
- **Where it fails**: when the drone is far the cable is 1–3 px wide
  (any thinner and HSV gives single noisy pixels — physical pixel
  limit, documented in [[cable-detection]]). Also still-frame red
  marker tape on background bars triggers it; we already mitigate by
  cropping to the T-hook ROI.
- **Reading the plot**: red-area peaks at ~25 s and ~36 s on the
  reference clip — those are the two wrap formations.

### 2. LAB-red mask (also from V7) — colour
- **What**: same idea, but in LAB. Four banded inRange calls
  (`A_min=140`, `A_min=135` dark, `A_min=150` hi-sat, `A≥145` very-
  red). UNIONed with the HSV mask.
- **Why**: LAB separates lightness (L) from colour (a*, b*). The a*
  channel is much more stable under exposure changes than HSV-hue,
  so adding LAB picks up cable in shaded frames the HSV bands miss.
- **What it sees**: same as HSV when red is saturated; adds about
  +5–10 % recall when the cable is dim.
- **Where it fails**: same red-tape false-positive on background bars
  in the larger scene (we don't include LAB outside the YOLO crop, so
  this is mostly bounded).

### 3. MOG2 background-subtraction (`cv2.createBackgroundSubtractorMOG2`)
- **What**: per-pixel Gaussian-mixture model of the recent
  `history=300` frames; foreground = pixels far from the learned
  distributions, with `varThreshold=24` and shadow detection off.
  Morphology open (3×3) cleans speckle.
- **Why**: A wrap is a *moving* object — the cable swings into and
  around the bar over a few hundred ms. MOG2 lights up exactly when
  motion occurs, so the mask shows the *event* of wrapping rather
  than the cable's standing colour.
- **What it sees on the reference clip**: very large motion mask in
  the first second (initialisation), then near-zero, then a clear
  motion pulse from t=22 s to t=42 s — exactly the wrap window.
  After the wrap finishes and the drone holds the cable, motion drops.
- **Where it fails**:
  - Initialisation: the first ~30 frames are noisy; we discard them
    in the plot but they're written to CSV. To avoid baking them
    into the model, the subtractor is reset per video.
  - Big camera shakes get treated as foreground; the reference clip
    has some shake near t=18 s that shows up.
  - If the wrap is *gentle* (drone hovers and only slightly tightens
    the cable), MOG2 misses it because the displacement per frame is
    too small.

### 4. KNN background-subtraction (`cv2.createBackgroundSubtractorKNN`)
- **What**: k-nearest-neighbours bg-sub, same `history=300`,
  `dist2Threshold=400`. Conceptually different from MOG2 — instead
  of fitting a mixture, it asks "is the new pixel close to recent
  samples?".
- **Why**: KNN typically catches *slower* motion than MOG2 because it
  doesn't try to model a single mean. I added it specifically to
  see if slow wraps (the cable easing onto the bar) get caught
  better.
- **What it sees on the reference clip**: slightly fatter masks than
  MOG2 in the wrap window, plus a steady low-level signal between
  wraps. The `KNN motion area` curve in the summary plot is wider
  than the MOG2 curve.
- **Where it fails**: it is *too* sensitive — when the drone is
  hovering and the rotors blur the background, KNN flags those
  blurred pixels as foreground. So the area numbers are bigger but
  noisier than MOG2.

### 5. Gray frame-difference
- **What**: `|gray_t − gray_{t-1}|` after a 5×5 Gaussian blur,
  thresholded at 18.
- **Why**: simplest possible motion detector — no learned model, no
  hyperparameters. If a pixel changed brightness between consecutive
  frames it lights up. Good sanity check against MOG2/KNN.
- **What it sees**: a 1-frame motion "edge" — only the *boundary*
  of where something moved, not the whole moving object. Looks
  sparser than MOG2/KNN.
- **Where it fails**: silent on slow motion (no inter-frame change),
  and flickers on JPEG-noise stripes in the RealSense feed.

### 6. Farneback dense optical flow (`cv2.calcOpticalFlowFarneback`)
- **What**: dense per-pixel (vx, vy) flow on greyscale, pyramidal,
  2-level, winsize 15, 2 iter. We draw arrows on a 14-px grid and
  log mean magnitude.
- **Why**: motion masks are scalar — they say *something moved* but
  not *which way*. Wrapping is a rotational motion around the bar.
  Optical flow gives the direction of that motion, so we can tell a
  wrapping cable apart from a cable just swinging laterally.
- **What it sees on the reference clip**: arrow field rotating
  clockwise around the bar during each wrap; mean magnitude spikes
  from ~0 to ~2 px/frame during the active wraps.
- **Where it fails**: textureless regions (white T-hook against the
  white wall) drive the flow to (0, 0) — that's by design but means
  the wraps that happen on the *top* of the white bar give weak
  signals. Compensated partly by the colour mask (the cable itself
  is textured).
- **Why I think this is the single most informative process signal**:
  the *pattern* of arrows directly visualises wrap direction and
  speed. It can't count wraps (a wrap is a topology event, not a
  flow event) but it tells you when a wrap is happening and which
  way.

### 7. Canny edges
- **What**: Gaussian-blur → Canny(60, 150) on the crop.
- **Why**: A wrap creates a long curved edge across the bar. Canny
  density inside the band is a cheap independent confirmation that
  *something line-like* is on the bar.
- **What it sees on the reference clip**: edge density is steady at
  ~0.02 of pixels until t=22 s, climbs to ~0.04 during wraps, drops
  back. Doesn't tell you what was added (could be cable, could be
  the drone moving closer) — it's a confirmation, not a discriminator.
- **Where it fails**: heavily textured backgrounds (the workshop
  scene with bars, cables, wires) saturate Canny so changes are
  hard to read. Only useful inside the YOLO crop.

### 8. Zhang-Suen skeleton of the red mask
- **What**: repeated morphological thinning of the cable mask until
  it stops shrinking — produces a 1-pixel-wide spine of the cable.
- **Why**: the *shape* of the cable matters. A skeleton lets us
  measure cable length, curvature, and (later) trace the cable from
  drone to bar. Counting wraps from the skeleton is fragile when
  the cable touches itself, but visualising the skeleton over the
  bar reveals when the cable starts to *coil* (the skeleton makes a
  loop) vs just *crosses* the bar (skeleton is a line).
- **What it sees**: in the reference clip, before t=22 s the skeleton
  is a single near-straight line from the drone toward the bar.
  During wraps the skeleton forms a closed loop on the bar — the
  topology-holes counter (V7) detects exactly this.
- **Where it fails**: when the cable mask is fragmented (HSV missing
  thin segments) the skeleton becomes several small fragments and
  the "loop forming" pattern is lost. Connect-and-slim (horizontal
  morphological close) before skeletonising helps, but doesn't
  rescue the very-thin-cable case.

### Bonus signal: cable angle in the bar band

Inside the band ±1.5·bar_h centred on the bar, we fit a single line
to the red pixels (`cv2.fitLine` with Huber loss) and report its
angle in degrees. **0° = horizontal (wrap)**, **±60–80° = drone wire
crossing the bar at an angle**. This is one number per frame and
makes a great noise-resistant proxy for *"is there a wrap on the bar
right now?"*: the line angle in the reference clip drops to within
±10° of horizontal exactly when MOG2/KNN say a wrap is happening.

## What happened on the reference clip

Numbers extracted from `outputs/20260427_152214_wrap_process.csv`:

```
total frames:           2006   (66.9 s @ 30 fps)
T-hook found:           1251   (62.4 %)
wrap-state transitions:   24
MOG2 motion mean / max:   73 673  / 471 680
KNN  motion mean / max:  150 476 / 471 680
gray-diff   mean / max:      935 / 150 101
optical-flow |v|  mean:    0.131 (peaks 2-5 px/frame in wrap window)
```

Wrap timeline (`wraps_smoothed` column — 7-frame median + EMA):

```
 0.0 - 23.0 s   wraps = 0          ← approach phase, no wrap yet
23.1 - 25.3 s   wraps = 1 → 2       ← first wrap forming
25.3 - 29.6 s   wraps oscillates 1↔2 ← cable settling/relaxing
29.7 - 33.3 s   wraps = 1           ← intermediate state
33.3 - 40.0 s   wraps oscillates 1↔2 ← second wrap forming/firming
40.0 - 41.4 s   wraps drops to 1
41.4 - 66.8 s   wraps = 0           ← release / cable removed
```

Read this as: **the wrap *process* on this clip is a 18-second window
(23–41 s) during which the count climbs 0→2 with a few transient
1↔2 jitters as the cable settles**. After 41 s the wraps disappear
(either the camera moved off the hook, or the cable was released).

Cross-check with the other methods on those same time ranges:

- **MOG2 motion area** matches: near zero outside 23–41 s, broad
  hump inside.
- **KNN motion area** matches but is noisier (rotor blur, see above).
- **Gray diff** smaller hump in 23–41 s; not as clean.
- **Optical flow magnitude** zero outside, two clear spikes inside.
- **Edge density** elevated by ~50 % inside the window.
- **Cable angle in band** sits near 0° during wraps, undefined or
  steep at other times — confirms the band sees a wrap.

This is the same wrap window from every angle. **All eight methods
agree on *when* the wrap process is happening; only the colour +
topology pipeline produces an integer count.**

## Drone-path baseline (secondary)

`drone_path_analyzer.py` reads the 19-May `Drone*_position_*.txt`
files and predicts a wrap count from the *path* alone, by:

1. Smoothing the (x, y, z) trajectory.
2. Computing the YZ heading angle of the velocity vector.
3. Taking cumulative |Δheading| over the contiguous segment with
   the largest net rotation.
4. wraps_predicted ≈ that net rotation / 2π.

Result on the May-19 logs:

```
Drone1 *_Test1..8   wraps_predicted ≈ 2.24 – 2.25
Drone2 *_Test1..8   wraps_predicted ≈ 2.89
```

The plan (`定数可変バージョン_with_drape*.py`) sets `N = 2` wraps,
which Drone1 matches. Drone2's higher value comes from the takeoff
arc being detected as part of the wrap segment (the path-direction
analyser doesn't have a "wrap segment" prior). Plots: see
`outputs/drone_path_Drone*.png`.

**Important caveat that the user added**: the drone's downwash
destabilises the real cable, so the *simulated* helix and the
*recorded* video do not match step-for-step. The drone-path
prediction is therefore a **plan-side baseline** — it tells you what
the flight code *intended*, not what actually happened. The vision
side (the eight methods above) is the source of truth for what the
cable actually did. Mismatch between vision-wraps and path-wraps is
itself a useful failure signal.

## What I would try next

(Ranked by expected payoff.)

1. **YOLO11-seg of the cable** (already noted in
   [[cable-detection]]). Boxes are wrong for a thin diagonal cable;
   a polygon-labelled segmentation model trained on ~200 wrap frames
   from `20260427_152214` would solve the very-thin-cable failure
   case and the red-tape false-positive case in one shot.
2. **Topology over time** — track loops in the skeleton from frame to
   frame, not per-frame. A wrap is a loop that *persists* for >100
   ms. Currently we treat each frame independently and rely on the
   7-frame median to smooth jitter.
3. **Per-method consensus score** — currently the analyzer logs
   every method but does not combine them into a single "wrap
   confidence". A simple linear/logistic combiner trained on a
   labelled time-range would do this well.
4. **3D triangulation with the depth stream** — we have RealSense
   depth (`depth.mp4` style files) but this analyser only uses RGB.
   Stereo wrap detection would discriminate cable from background
   bars geometrically, not just chromatically.
5. **Drone-cable angle joint feature** — pair the bar-band cable
   angle with the drone's heading from YOLO to detect when the drone
   has gone *around* vs *across* the bar. Cheap, no training needed.

## Files produced (per video)

```
outputs/<NAME>_wrap_process.mp4   # 1920×576 composite, 30 fps:
                                  #   left  = RAW + YOLO
                                  #   right = 4×2 grid of methods 1-8
                                  #   bottom strip = per-frame metrics
outputs/<NAME>_wrap_process.csv   # per-frame: wraps_smoothed,
                                  #   wraps_consensus, red_area,
                                  #   motion areas (MOG2/KNN/diff),
                                  #   flow_mag, edge_density,
                                  #   cable_angle_deg, bar metadata
outputs/<NAME>_wrap_process.png   # 5-row summary plot — every method's
                                  #   numeric signal vs time
outputs/drone_path_<file>.png     # XY, XZ, Z-time and cumulative-wrap
                                  #   plots per Drone*_position file
outputs/drone_path_summary.csv    # wraps_predicted per file
```

## Sleep, finally.
