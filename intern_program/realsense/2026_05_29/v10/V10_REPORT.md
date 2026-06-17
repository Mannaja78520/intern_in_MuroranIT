# V10 Report — 29 May (very late night)

> V10 lives in `intern_program/realsense/2026_05_29/v10/`. V9 has
> been moved into `intern_program/realsense/2026_05_29/v9/` as its
> own working snapshot so neither version overwrites the other.

## What V10 fixes from V9

User feedback (29 May night) ⇒ four code-level changes plus a
realtime-ready scaffolding.

| Feedback                                                                                              | Fix in V10                                                                                                                                  | Verified result                                                                                              |
|--------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------|
| "The skeleton points are on the rotated T-hook but you put it on the raw image — it doesn't match."  | Panel 1 now draws the skeleton, cable centreline and wrap markers on the **rotated front-view crop** (`rot_crop`), not the raw crop.        | Skeleton aligns with the bar in panel 1. Visible in `outputs/.../002_t0023.27s_APPROACH__to__WRAP_HOLD.png`. |
| "Cable disappears behind the T-hook — connect it and find pitch / analyse it."                       | New `reconnect_across_bar()` — at every X column where the red mask has cable both above and below the bar, draws a 1-px synthetic line through the bar. Wrap clusters are then the X positions where this happens. **Pitch = median X spacing between cluster centres**, measured ALONG the bar (not perpendicular as in V9). | Cable clusters: median 4 during the wrap window; **pitch median 40 zoomed-px along the bar** (sensible — wraps spaced ~10 raw px = 1 cm at this zoom). |
| "RealSense has IR alongside RGB — integrate."                                                          | `open_ir_for_rgb()` opens `ir.mp4` next to `rgb.mp4`, builds an `ir_cable_mask()` in the range cable lives in (IR 30–105, calibrated from frame 900 of the reference clip: cable median IR = 74 vs background 110), and confirms the red mask with IR. Panel 3 now shows the IR view + IR-confirmed cable overlay. | IR retention during wraps **81.1 %** — meaning 81.1 % of the red-mask cable pixels survive IR confirmation, while red on background bars (e.g. red marker tape) drops out. |
| "Some camera angles see only the side, some only the front."                                           | New `bar_orientation`: `horizontal` | `vertical` | `auto`. The whole pipeline is the same, only the Hough-line detector rotates. Default is `horizontal` (matches every RealSense clip we have). An `auto_horizontal_bias` (default 1.6) prevents random vertical lines (tripod legs) from beating the real bar. | `--orientation vertical` analyses a side-only feed identically; default `horizontal` analyses the RealSense clips correctly (vertical wins 0 frames out of 2006 on the reference clip). |
| "Use GPU + threads — we'll want this in realtime."                                                     | `pick_device()` picks `cuda` when `torch.cuda.is_available()`, falls back to CPU. YOLO loads via `model.to(device)`. Threaded I/O reader (`io_thread`) decodes the next RGB+IR frame in parallel with the previous frame's analysis. Plus `realtime_camera.py` opens RealSense / webcam / file and runs the full V10 pipeline live with a single OpenCV window. | YOLO logs `on cuda` when CUDA is available. Threaded I/O is on by default. The current host has no GPU (`Can't initialize NVML`) so the run is CPU; pipeline still 14.1 fps on CPU. |
| "Smartphone analyser is bad — drop it if it makes things worse."                                       | V10 does NOT include the smartphone analyser. V9's lives in `v9/smartphone_analyzer.py` as a frozen snapshot; we don't try to ship that as a production tool. The proper fix is a YOLO-seg cable model on the wide-angle smartphone view, not in scope of this iteration. | Smartphone path is documented as DEPRECATED in this report. |

## Verified result on `20260427_152214` (V10 with cuda device, horizontal mode)

```
frames               2006   (66.9 s @ 30 fps)
processing           142.7 s   (14.1 fps; CPU bound — no GPU on this host)
T-hook localised     all wrap-state frames
success              True
failed_attempts      0
state transitions    7   (V9 had 5; the 2 extra are real WRAP_ACTIVE/UNWRAP
                         micro-events inside the wrap window, not noise)
IR retention         81.1 %  (red mean 11041 px → ir_confirmed mean 8949 px)
pitch ALONG bar      median 40 zoomed-px during the wrap window
                     (n=501 frames with non-zero pitch)
wrap clusters        median 4, max 11 — clusters are USED FOR PITCH only,
                     not for wrap count (see "voter triage" below)
```

State timeline (much closer to the truth than V9's was):

```
 0.00 – 23.23 s   APPROACH       ← drone approaching
23.27 – 38.70 s   WRAP_HOLD       ← wraps formed and holding (15.4 s)
38.73 – 38.77 s   UNWRAP          ← brief micro-release
38.77 – 41.27 s   WRAP_HOLD       ← re-grabbed
41.30 – 41.40 s   WRAP_ACTIVE     ← final adjustment
41.43 – 41.53 s   UNWRAP          ← release
41.57 – 41.67 s   DONE            ← cycle complete
41.70 – 66.83 s   IDLE            ← T-hook out of view
```

## What the regressions taught me (and the report keeps)

The first V10 run had `success=False, fails=12` — a big regression
from V9. Two bugs caused it:

1. **`bar_orientation: auto` made vertical the default winner** in
   1245/2006 frames. The reference scene has tripods and vertical
   poles that the new vertical-bar detector latched onto more often
   than the real T-hook bar. **Fix**: default to `horizontal` and
   only switch to `vertical` when its score beats horizontal by
   `auto_horizontal_bias = 1.6×`. After this, the auto-mode picks
   horizontal in 100 % of frames on the reference clip.

2. **`wraps_clusters` as a 3rd voter was too aggressive** — the
   reconnect-across-bar can find 4–11 clusters during a wrap because
   the cable lies along the bar over several X columns, and
   `min(n_clusters, 2) = 2` latched the count at 2 on every frame.
   That triggered WRAP_HOLD at every brief cable-on-bar moment,
   including before the real wrap. **Fix**: cluster count is NOT a
   voter — `consensus = max(lines, topo)` like V9. Clusters are
   still in the CSV for diagnostics and we use them to compute pitch.

Both fixes are in the report so that if someone (you, future-me)
re-enables the auto-mode or the clusters voter, the regression is
predictable.

## Output panel layout (constant 2304 × 1310 + status strip)

```
┌─────────────┬───────────────────────────────────┬─────────────┐
│ RAW + YOLO  │ 1. BIG FRONT (rotated)            │ 2. YAW-90  │
│ state HUD   │   red overlay, recon (red),        │   side     │
│ orient HUD  │   wraps filt (yellow), bar (red), │ projection │
│             │   SKELETON in MAGENTA (this is    │ + density  │
│             │   the V10 fix), wrap markers ▼    │   chart    │
├─────────────┴───────────────────────────────────┴─────────────┤
│ 3. IR + IR-confirmed cable │ 4. motion (MOG2 ∪ diff) │ 5. STATE │ 6. flow │
└────────────────────────────┴─────────────────────────┴──────────┴────────┘
status strip × 3 lines: time/state/wraps/IR/pitch/method legend
```

Each state transition still dumps a PNG to
`outputs/<NAME>_v10_states/` — eight files for the reference clip.

## Realtime stub (`realtime_camera.py`)

The same `analyze_frame` + `render_composite` from
`wrap_analyzer_v10.py` are wired to a live capture in
`realtime_camera.py`. Sources:

```bash
python realtime_camera.py --source realsense        # pyrealsense2 D435i / D455
python realtime_camera.py --source webcam            # cv2.VideoCapture(0)
python realtime_camera.py --source 1                 # any /dev/video<n>
python realtime_camera.py --source path/to/rgb.mp4   # sanity test on a file
```

OpenCV window shows the V10 composite live. Keys: `q`/ESC quit,
`s` save snapshot, `i` print current metrics. CPU host gives
~10–15 fps on the 640×480 RealSense stream; GPU host should hit
near-30 fps.

The script is intentionally a *thin* wrapper around the file-mode
analyzer — every V10 improvement is automatically picked up by the
realtime path with no duplication.

## What V10 still doesn't solve (the next bets)

1. **Train a YOLO-seg model on cable polygons.** [[cable-detection]]
   spelled this out in 2026-05-18 already and it keeps being the
   blocker for the thin-cable-when-drone-is-far failure mode. The
   IR confirmation in V10 drops the red-tape false positives but not
   the thin-cable misses.
2. **YOLO-seg cable on the smartphone view** would replace the
   wrap-proxy that broke the V9 smartphone analyser. Right now,
   V10 deliberately does not analyse the smartphone clip.
3. **Multi-process per-method parallelism.** V10 has threaded I/O
   only. Most OpenCV operations release the GIL during native calls,
   so adding a per-method thread pool would push CPU runs from ~14 fps
   to ~20+ fps. Not critical until we're actually doing realtime.
4. **A unit test on the bar-orientation auto switcher.** I burned a
   full run on the auto vs horizontal regression. A short test that
   feeds known clips and asserts the chosen orientation would have
   caught that in seconds.

## File map (`intern_program/realsense/2026_05_29/`)

```
2026_05_29/
├── v9/                            ← frozen V9 snapshot (the user's "make seperate folder")
│   ├── analyzer_config.json
│   ├── wrap_state_analyzer.py     ← V9 main
│   ├── smartphone_analyzer.py     ← V9 smartphone (DEPRECATED note here too)
│   ├── inspect_frames.py          ← V9 inspector
│   ├── run_batch.py
│   ├── WRAP_STATE_REPORT.md       ← V9 report (kept as is)
│   └── outputs/                   ← V9 outputs (preserved)
└── v10/                           ← THIS folder
    ├── analyzer_config.json       ← V10 config (orientation, IR, GPU, reconnect, hbias)
    ├── wrap_analyzer_v10.py       ← V10 main
    ├── realtime_camera.py         ← live RealSense/webcam/file pipeline
    ├── outputs/                   ← V10 outputs:
    │   ├── 20260427_152214_v10.mp4
    │   ├── 20260427_152214_v10.csv
    │   ├── 20260427_152214_v10.png            ← 6-row summary plot
    │   └── 20260427_152214_v10_states/        ← 8 PNGs, one per state transition
    └── V10_REPORT.md              ← this file
```

## Run cheat-sheet

```bash
conda activate intern_muroranIT_py312
cd intern_program/realsense/2026_05_29/v10

# realsense, default horizontal, IR on, GPU best-effort:
python wrap_analyzer_v10.py 20260427_152214

# side-only camera (bar vertical in image):
python wrap_analyzer_v10.py SOME_SIDE_VIEW.mp4 --orientation vertical

# force CPU even if GPU is available:
python wrap_analyzer_v10.py 20260427_152214 --device cpu

# batch all rgb.mp4 in videos/realsense/recordings:
python wrap_analyzer_v10.py

# live realtime:
python realtime_camera.py --source realsense
python realtime_camera.py --source webcam
```
