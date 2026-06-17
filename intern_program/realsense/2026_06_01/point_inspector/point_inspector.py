"""1-Jun Folder 2 - POINT INSPECTOR (mouse -> 3-D position + distance).

The user's request:

    "Make a program that reads the picture and, when I point the mouse at a
     position, shows that position in the image -- I want to point it
     myself.  If the cable is on top of the T-hook, the distance changes.
     Every process has its own screenshot and a video."

So this is a hand-driven probe over a RealSense still that carries an
ALIGNED depth map (the `calibration/frame_NN.jpg` + `frame_NN_depth.png`
pairs, depth in millimetres registered to the colour pixels).  Point at
any pixel and it reads:

    pixel (u, v)
    depth Z (mm)                       (median of a small window; holes -> n/a)
    3-D point (X, Y, Z) mm             (back-projected with the intrinsics)
    distance from camera = |X,Y,Z|     (m)

Left-click drops a numbered marker.  With two markers it also draws the
line between them and prints the real 3-D distance and the depth gap -
that is the "the distance changes" part: put one marker ON the bar (where
a draped cable rests = the near foreground) and one on the net just behind
it, and you see the depth jump that tells you the cable is sitting on top
of / in front of the hook.  (You can also measure the bar length this way
to feed `depth_pitch/analyzer_config.json -> bar.manual_endpoints`.)

Two ways to run (conda env: intern_muroranIT_py312):

  # interactive - you move the mouse (needs a display)
  python point_inspector.py 20260520_180258 --frame 1 --interactive

  # headless demo - scripts a cursor across bar / cable-spot / background,
  # records the video + a screenshot at each stop (this is what the batch
  # runs, so there is always a video + screenshots even with no display)
  python point_inspector.py 20260520_180258 --frame 1
  python point_inspector.py            # batch: every May-20 recording

Keys (interactive):  left-click add marker | c clear | n next still |
                      s save screenshot | q quit.
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_INTERN = _HERE
while (os.path.basename(_INTERN) != "intern_program"
       and os.path.dirname(_INTERN) != _INTERN):
    _INTERN = os.path.dirname(_INTERN)
MAY20_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings",
                          "2026_05_20", "recordings")
OUT_DIR = os.path.join(_HERE, "outputs")

# RealSense D435i colour stream, 640x480 (depth aligned to colour).
K = {"fx": 615.0, "fy": 615.0, "cx": 320.0, "cy": 240.0}
SAMPLE_WIN = 2          # half-window for the median depth read
FONT = cv2.FONT_HERSHEY_SIMPLEX
MARKER_COLOURS = [(0, 220, 255), (255, 200, 0), (0, 255, 120), (255, 120, 255)]


# ---------------------------------------------------------------- depth maths
def read_depth(depth, u, v, win=SAMPLE_WIN):
    """Median valid depth (mm) in a small window, or None if all holes."""
    if depth is None:
        return None
    h, w = depth.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return None
    p = depth[max(0, v - win):min(h, v + win + 1),
              max(0, u - win):min(w, u + win + 1)]
    vals = p[p > 0]
    return float(np.median(vals)) if vals.size else None


def backproject(u, v, z):
    X = (u - K["cx"]) * z / K["fx"]
    Y = (v - K["cy"]) * z / K["fy"]
    return X, Y, z


def point_info(depth, u, v):
    z = read_depth(depth, u, v)
    if z is None:
        return {"u": u, "v": v, "z": None}
    X, Y, Z = backproject(u, v, z)
    return {"u": u, "v": v, "z": z, "X": X, "Y": Y, "Z": Z,
            "dist": float(np.sqrt(X * X + Y * Y + Z * Z))}


# ------------------------------------------------------------------- drawing
def _panel(img, lines, org, scale=0.5, fg=(255, 255, 255)):
    x, y = org
    w = max(cv2.getTextSize(s, FONT, scale, 1)[0][0] for s in lines) + 12
    h = int((len(lines)) * (scale * 38 + 4)) + 8
    over = img.copy()
    cv2.rectangle(over, (x - 6, y - 18), (x - 6 + w, y - 18 + h), (0, 0, 0), -1)
    cv2.addWeighted(over, 0.55, img, 0.45, 0, img)
    yy = y
    for s in lines:
        cv2.putText(img, s, (x, yy), FONT, scale, fg, 1, cv2.LINE_AA)
        yy += int(scale * 38 + 4)


def fmt_pt(info, label=""):
    if info["z"] is None:
        return [f"{label}({info['u']},{info['v']})  depth: n/a (hole)"]
    return [f"{label}px ({info['u']},{info['v']})",
            f"{label}depth Z : {info['z']:.0f} mm  ({info['z']/1000:.3f} m)",
            f"{label}3-D mm  : ({info['X']:.0f}, {info['Y']:.0f}, {info['Z']:.0f})",
            f"{label}distance: {info['dist']/1000:.3f} m"]


def render(base, depth, cursor, markers, note="", compare=(-2, -1)):
    img = base.copy()
    # crosshair + live readout at the cursor
    if cursor is not None:
        u, v = cursor
        cv2.line(img, (u, 0), (u, img.shape[0]), (60, 60, 60), 1)
        cv2.line(img, (0, v), (img.shape[1], v), (60, 60, 60), 1)
        cv2.circle(img, (u, v), 5, (255, 255, 255), 1)
        info = point_info(depth, u, v)
        _panel(img, fmt_pt(info), (10, 28))
    # placed markers
    for i, (mu, mv) in enumerate(markers):
        c = MARKER_COLOURS[i % len(MARKER_COLOURS)]
        cv2.drawMarker(img, (mu, mv), c, cv2.MARKER_CROSS, 18, 2)
        cv2.circle(img, (mu, mv), 10, c, 2)
        cv2.putText(img, str(i + 1), (mu + 12, mv - 8), FONT, 0.6, c, 2,
                    cv2.LINE_AA)
    # two-marker measurement (which two is configurable via `compare`)
    if len(markers) >= 2:
        i, j = compare
        (au, av), (bu, bv) = markers[i], markers[j]
        cv2.line(img, (au, av), (bu, bv), (0, 255, 255), 1)
        ia, ib = point_info(depth, au, av), point_info(depth, bu, bv)
        mi = i % len(markers) + 1
        mj = j % len(markers) + 1
        lines = [f"MARKER {mi} vs {mj}"]
        if ia["z"] and ib["z"]:
            d3 = np.linalg.norm(np.array(backproject(au, av, ia["z"])) -
                                np.array(backproject(bu, bv, ib["z"])))
            lines += [f"3-D distance : {d3:.0f} mm",
                      f"depth gap    : {abs(ia['z']-ib['z']):.0f} mm",
                      f"  M{mi} {ia['z']:.0f} mm / M{mj} {ib['z']:.0f} mm"]
        else:
            lines += ["one marker on a depth hole"]
        _panel(img, lines, (10, img.shape[0] - 110), 0.5, (0, 255, 255))
    if note:
        cv2.rectangle(img, (0, 0), (img.shape[1], 24), (30, 30, 30), -1)
        cv2.putText(img, note, (8, 17), FONT, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return img


# --------------------------------------------------------------- scene probing
_YOLO = None
_MODEL_PATH = os.path.join(_INTERN, "models", "drone_t_hook.pt")


def _thook_box(rgb):
    """YOLO T-hook box, or None (model missing / nothing found)."""
    global _YOLO
    if _YOLO is None:
        if not os.path.isfile(_MODEL_PATH):
            return None
        try:
            from ultralytics import YOLO
            _YOLO = YOLO(_MODEL_PATH)
        except Exception:
            _YOLO = False
    if not _YOLO:
        return None
    res = _YOLO(rgb, conf=0.25, verbose=False)[0]
    best = None
    for b in res.boxes:
        if _YOLO.names[int(b.cls[0])] != "muroranIT_t-hook":
            continue
        c = float(b.conf[0])
        if best is None or c > best[1]:
            best = ([int(v) for v in b.xyxy[0]], c)
    return best[0] if best else None


def detect_bar_centre(rgb):
    """Centre of the bright silver crossbar inside the YOLO T-hook box -
    a good 'where the cable rests' probe point. Falls back to the box top
    or the image centre."""
    h, w = rgb.shape[:2]
    box = _thook_box(rgb)
    if box is None:
        return (w // 2, h // 3)
    x1, y1, x2, y2 = box
    band_b = y1 + int(0.45 * (y2 - y1))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, (0, 0, 150), (180, 70, 255))
    strip = np.zeros((h, w), np.uint8)
    strip[y1:band_b, x1:x2] = 255
    bright = cv2.bitwise_and(bright, strip)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(bright)
    if n > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[big, cv2.CC_STAT_AREA] > 30:
            return (int(cent[big][0]), int(cent[big][1]))
    return ((x1 + x2) // 2, y1 + int(0.15 * (y2 - y1)))


def demo_stops(rgb, depth):
    """Pick the named probe points the demo cursor will visit."""
    h, w = depth.shape[:2]
    bar = detect_bar_centre(rgb)
    # a point on the bar/junction (where a draped cable would rest)
    cable = bar
    if read_depth(depth, *bar) is None:           # rod is a hole -> nudge down
        for dy in range(2, 16):
            if read_depth(depth, bar[0], bar[1] + dy) is not None:
                cable = (bar[0], bar[1] + dy); break
    # net just BEHIND the bar: scan a ring around the bar, keep the nearby
    # pixel with the LARGEST valid depth (the net showing past the thin rod)
    background, best_z = (bar[0], max(0, bar[1] - 18)), -1
    for dx in range(-26, 27, 4):
        for dy in range(-26, 27, 4):
            z = read_depth(depth, bar[0] + dx, bar[1] + dy)
            if z and z > best_z:
                best_z, background = z, (bar[0] + dx, bar[1] + dy)
    # floor in front: nearest valid pixel in the lower band
    lower = depth[int(0.6 * h):, :].astype(np.float32)
    lower[lower == 0] = np.nan
    if np.isfinite(lower).any():
        nv = np.nanargmin(np.nan_to_num(lower, nan=1e9))
        fy, fx = np.unravel_index(nv, lower.shape)
        floor = (int(fx), int(fy + 0.6 * h))
    else:
        floor = (w // 2, int(0.85 * h))
    return [("T-hook bar - cable rests here (NEAR)", cable),
            ("net just BEHIND the bar (FAR)", background),
            ("floor in FRONT of the rig (NEAR)", floor)]


# ------------------------------------------------------------------- IO
def load_still(rec_dir, idx):
    rgb = cv2.imread(os.path.join(rec_dir, "calibration", f"frame_{idx:02d}.jpg"))
    depth = cv2.imread(os.path.join(rec_dir, "calibration",
                                    f"frame_{idx:02d}_depth.png"),
                       cv2.IMREAD_UNCHANGED)
    return rgb, depth


def n_stills(rec_dir):
    return len(glob.glob(os.path.join(rec_dir, "calibration", "frame_*.jpg")))


# ------------------------------------------------------------------- demo mode
def run_demo(rec_dir, idx, out_dir, name):
    rgb, depth = load_still(rec_dir, idx)
    if rgb is None or depth is None:
        print("  no still/depth for frame", idx); return
    stops = demo_stops(rgb, depth)
    note = (f"point_inspector  {name}  still {idx:02d}   "
            "(scripted demo - point yourself with --interactive)")
    shots = os.path.join(out_dir, f"{name}_f{idx:02d}_shots")
    os.makedirs(shots, exist_ok=True)
    for old in glob.glob(os.path.join(shots, "*.png")):   # clear stale shots
        os.remove(old)
    vw = cv2.VideoWriter(os.path.join(out_dir, f"{name}_f{idx:02d}_inspect_demo.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), 30,
                         (rgb.shape[1], rgb.shape[0]))
    markers = []
    cur = stops[0][1]
    for si, (label, target) in enumerate(stops):
        # glide the cursor from the current point to this stop
        for a in np.linspace(0, 1, 18):
            cu = int(round(cur[0] + (target[0] - cur[0]) * a))
            cv = int(round(cur[1] + (target[1] - cur[1]) * a))
            frame = render(rgb, depth, (cu, cv), markers,
                           note + f"   -> {label}")
            vw.write(frame)
        cur = target
        markers.append(target)
        # hold on the stop, then save a screenshot of this step
        held = render(rgb, depth, target, markers, note + f"   -> {label}")
        for _ in range(20):
            vw.write(held)
        cv2.imwrite(os.path.join(shots, f"{si+1:02d}_{_slug(label)}.png"), held)
        print(f"  stop {si+1}: {label:32s} {target}  "
              f"depth={_d(depth, target)}")
    # final summary frame: all probe points, headline = bar (M1) vs net (M2)
    summary = render(rgb, depth, None, markers,
                     note + "   bar(M1) vs net-behind(M2): cable-on-top jump",
                     compare=(0, 1))
    cv2.imwrite(os.path.join(out_dir, f"{name}_f{idx:02d}_inspect.png"), summary)
    for _ in range(40):
        vw.write(summary)
    vw.release()
    print(f"  video -> {name}_f{idx:02d}_inspect_demo.mp4  | "
          f"shots -> {name}_f{idx:02d}_shots/  | summary png")


def _slug(s):
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")[:28]


def _d(depth, pt):
    z = read_depth(depth, pt[0], pt[1])
    return f"{z:.0f}mm" if z else "n/a"


# --------------------------------------------------------------- interactive
def run_interactive(rec_dir, idx, name):
    state = {"cursor": None, "markers": [], "idx": idx,
             "ns": n_stills(rec_dir)}
    rgb, depth = load_still(rec_dir, idx)
    if rgb is None:
        print("no still", idx); return
    win = f"point_inspector  {name}"

    def on_mouse(event, x, y, flags, _):
        state["cursor"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            state["markers"].append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and state["markers"]:
            state["markers"].pop()

    try:
        cv2.namedWindow(win)
    except cv2.error as e:
        print("no display (", e, ") - falling back to --demo")
        run_demo(rec_dir, idx, OUT_DIR, name); return
    cv2.setMouseCallback(win, on_mouse)
    note = (f"{name} still {state['idx']:02d}/{state['ns']}   "
            "click=marker  c=clear  n=next  s=save  q=quit")
    while True:
        frame = render(rgb, depth, state["cursor"], state["markers"], note)
        cv2.imshow(win, frame)
        kk = cv2.waitKey(20) & 0xFF
        if kk == ord("q"):
            break
        if kk == ord("c"):
            state["markers"].clear()
        if kk == ord("s"):
            os.makedirs(OUT_DIR, exist_ok=True)
            p = os.path.join(OUT_DIR, f"{name}_f{state['idx']:02d}_manual.png")
            cv2.imwrite(p, frame); print("saved", p)
        if kk == ord("n"):
            state["idx"] = state["idx"] % state["ns"] + 1
            rgb, depth = load_still(rec_dir, state["idx"])
            note = (f"{name} still {state['idx']:02d}/{state['ns']}   "
                    "click=marker  c=clear  n=next  s=save  q=quit")
    cv2.destroyAllWindows()


# ------------------------------------------------------------------- driver
def process(rec_dir, idx, interactive):
    name = os.path.basename(rec_dir.rstrip("/"))
    print(f"\n[ {name} ]")
    if n_stills(rec_dir) == 0:
        print("  no calibration stills (no depth) - skipped"); return
    os.makedirs(OUT_DIR, exist_ok=True)
    if interactive and not (os.environ.get("DISPLAY") or
                            sys.platform in ("darwin", "win32")):
        print("  --interactive needs a display ($DISPLAY unset) - "
              "running the scripted demo instead.")
        interactive = False
    if interactive:
        run_interactive(rec_dir, idx, name)
    else:
        run_demo(rec_dir, idx, OUT_DIR, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?", help="recording, e.g. 20260520_180258")
    ap.add_argument("--frame", type=int, default=1,
                    help="calibration still index (1..10)")
    ap.add_argument("--interactive", action="store_true",
                    help="hand-driven mouse mode (needs a display)")
    args = ap.parse_args()
    if args.input:
        rec = os.path.join(MAY20_ROOT, args.input)
        if not os.path.isdir(rec):
            sys.exit("not a recording: " + rec)
        process(rec, args.frame, args.interactive); return
    recs = sorted(d for d in glob.glob(os.path.join(MAY20_ROOT, "*"))
                  if os.path.isdir(d))
    if not recs:
        sys.exit("no May-20 recordings under " + MAY20_ROOT)
    print(f"point_inspector demo over {len(recs)} recordings")
    for r in recs:
        process(r, args.frame, False)


if __name__ == "__main__":
    main()
