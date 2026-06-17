# 2-Jun **point_inspector** — point anywhere on the VIDEO → 3-D (Depth-Anything)

> Reworks `../../2026_06_01/point_inspector/` per your ask: *"everywhere I
> put the mouse, find the 3-D of it — the 3-D from Depth-Anything; make it a
> video I can start/stop or slide to where I want."*

## What changed vs 1-Jun

| | 1-Jun | **2-Jun** |
|--|-------|-----------|
| Source | a RealSense **still** (depth on 10 frames only) | the **video** (`rgb.mp4`) |
| Depth | RealSense emitter (thin rod/cable = **holes**, cable absent) | **Depth-Anything-V2 on every frame** — dense, includes the **cable** |
| Metric | per-pixel RealSense mm | DA anchored to metric with one RealSense still (`disp=a/Z+b`, R²≈0.98) |
| UI | static still + scripted demo | **video player: play/pause + frame slider + step**, mouse → 3-D |

Because DA gives depth on every frame, you can now point at the **moving
cable** and get its real 3-D — the emitter never had depth there. Demo
numbers: on `20260520_180258` the cable reads **≈1.4 m** while the net right
behind it reads **≈2.4 m** (≈1 m gap) — *"if the cable is on top of the
T-hook, the distance changes"*, measured on the cable itself.

## Run (conda env `intern_muroranIT_py312`)

```bash
# interactive player (needs a display) — YOU drive it
python point_inspector.py 20260520_180258 --interactive

# headless demo — scrubs the cable-drape window, probes cable/bar/net per
# frame, records the video + screenshots (runs when there is no display)
python point_inspector.py 20260520_180258
python point_inspector.py                       # batch demo, all recordings
```

**Player controls:** `SPACE` play/pause · **frame slider** to scrub ·
`←/→` step 1 · `,`/`.` step 10 · left-click marker · right-click undo ·
`c` clear · `s` save screenshot · `q` quit. Two markers show the 3-D
distance + depth gap between them.

At each pixel: `(u,v)`, depth **Z (mm)**, **3-D (X,Y,Z) mm**, **distance
(m)**, all from the DA depth of the current frame.

## Outputs (`outputs/<name>_…`)

- `…_inspect_demo.mp4` — scrub of the cable window with the probe (M1 cable,
  M2 bar, M3 net-behind) and the live readout.
- `…_shots/01..04_*.png` — screenshots along the scrub.
- `…_inspect.png` — summary still with the cable(M1)-vs-net(M3) comparison.
- `…_fNNNNN_manual.png` — saved on demand with `s` in interactive mode.

## Notes

- DA is monocular/relative; the metric scale comes from one RealSense
  calibration still per recording (`disp=a/Z+b`). If a recording has no
  still, depth is **relative** (3-D uncalibrated) and the tool says so.
- DA's per-image scale can drift slightly frame-to-frame, so the metric 3-D
  is **approximate** (validated to ~24 mm on the still) — good for analysis,
  not survey-grade.
- The bar probe point uses the YOLO T-hook box + bright crossbar; the cable
  probe uses the red mask centroid.
- Depth frames are cached so scrubbing back is instant.

Shares the Depth-Anything model with `../../2026_06_01/depth_anything_test/`
via `da_depth.py`.
