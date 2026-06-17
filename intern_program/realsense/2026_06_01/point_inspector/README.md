# 1-Jun **point_inspector** — point the mouse, read the 3-D position & distance

> **Second of the two 1-Jun folders.** *"Read the picture and, when I point
> the mouse at a position, show that position in the image — I want to point
> it myself. If the cable is on top of the T-hook, the distance changes."*

A hand-driven probe over a RealSense still that carries an **aligned depth
map** (`calibration/frame_NN.jpg` + `frame_NN_depth.png`, depth in mm,
registered to the colour pixels). Point at any pixel and it reads:

```
pixel (u, v)
depth Z (mm)                    median of a small window (holes → n/a)
3-D point (X, Y, Z) mm          back-projected with the camera intrinsics
distance from camera = |X,Y,Z|  in metres
```

**Left-click drops a numbered marker.** With two markers it draws the line
between them and prints the real **3-D distance** and the **depth gap** —
that is the *"the distance changes"* part: put one marker **on the bar**
(where a draped cable rests = the near foreground) and one on the **net
just behind it**, and the depth jumps (≈ **816 mm → 1762 mm**, a ~950 mm
gap on `20260520_180258`). That jump is how you tell something is sitting
**on top of / in front of** the hook. You can also click the two **bar
ends** to read the bar length and feed
`../depth_pitch/analyzer_config.json → bar.manual_endpoints`.

## Run (conda env `intern_muroranIT_py312`)

```bash
# interactive — YOU move the mouse (needs a display)
python point_inspector.py 20260520_180258 --frame 1 --interactive

# scripted demo — glides a cursor across bar / net-behind / floor, records
# the video + a screenshot at each stop (runs automatically when there is
# no display, so there is ALWAYS a video + screenshots)
python point_inspector.py 20260520_180258 --frame 1
python point_inspector.py                       # batch: every May-20 recording
```

`--frame N` chooses the calibration still (1‑10). Interactive keys:
**left-click** add marker · **right-click** undo · **c** clear · **n** next
still · **s** save screenshot · **q** quit.

## Outputs (`outputs/<name>_fNN_…`)

- `…_inspect_demo.mp4` — the cursor gliding between the probe points with
  the live readout overlay.
- `…_shots/01..03_*.png` — a screenshot held at each stop (bar / net-behind
  / floor); the **net-behind** shot carries the bar-vs-net depth-gap panel.
- `…_inspect.png` — summary still with all probe markers and the headline
  **bar (M1) vs net-behind (M2)** comparison.
- `…_fNN_manual.png` — saved on demand with **s** in interactive mode.

## Notes

- **Depth exists only on the calibration stills** (the RealSense recorded
  depth only there, not for every `rgb.mp4` frame). The cable itself only
  appears in `rgb.mp4`, so the demo proves the effect on the **bar**: the
  bar is the same near foreground a draped cable sits on, and the net right
  behind it is far — exactly the "cable on top → distance changes" jump,
  measured against real depth.
- The "bar" probe point is found with the **YOLO T-hook box** + the bright
  silver crossbar inside it; if the model is missing it falls back to the
  box top / image centre. Works on every May-20 recording, including the
  oblique ones.
- Intrinsics: D435i 640×480 colour (`fx=fy=615, cx=320, cy=240`).
