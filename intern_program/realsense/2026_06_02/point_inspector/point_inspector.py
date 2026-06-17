"""2-Jun point_inspector - point anywhere on the VIDEO -> 3-D (Depth-Anything).

The user's 2-Jun ask:

    "If I run the program, everywhere I put the mouse we can find the 3-D of
     it - the 3-D from Depth-Anything.  Make it a video I can start/stop or
     slide to where I want, to analyse."

So unlike the 1-Jun version (RealSense stills only - depth just on 10 frames,
thin rod = holes, cable absent), this runs on the **video** and gets depth
from **Depth-Anything-V2** on EVERY frame.  DA is monocular/relative, so we
anchor it to metric once with the recording's RealSense calibration still
(fit `disp=a/Z+b`, R^2~0.98, ~24 mm err), then every frame is dense metric
depth - including on the **cable**, which now has a real 3-D position.

Point the mouse anywhere -> pixel (u,v), depth Z (mm), 3-D (X,Y,Z) mm,
distance (m).  Left-click drops markers; two markers give the 3-D distance
and depth gap (e.g. cable-on-the-bar NEAR vs the net behind FAR).

Player controls (interactive, needs a display):
    SPACE play/pause | frame SLIDER to scrub | <- -> step 1 frame |
    , . step 10 | left-click marker | right-click undo | c clear |
    s save screenshot | q quit.

Run (conda env: intern_muroranIT_py312):
    python point_inspector.py 20260520_180258 --interactive
    python point_inspector.py 20260520_180258           # headless demo video
    python point_inspector.py                            # batch demo, all clips
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

import da_depth

_HERE = os.path.dirname(os.path.abspath(__file__))
_INTERN = _HERE
while (os.path.basename(_INTERN) != "intern_program"
       and os.path.dirname(_INTERN) != _INTERN):
    _INTERN = os.path.dirname(_INTERN)
MAY20_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings",
                          "2026_05_20", "recordings")
OUT_DIR = os.path.join(_HERE, "outputs")
MODEL_PATH = os.path.join(_INTERN, "models", "drone_t_hook.pt")

K = {"fx": 615.0, "fy": 615.0, "cx": 320.0, "cy": 240.0}
WIN = 2                       # half-window for the depth read
FONT = cv2.FONT_HERSHEY_SIMPLEX
MARKER_COLOURS = [(0, 220, 255), (255, 200, 0), (0, 255, 120), (255, 120, 255)]


# ----------------------------------------------------------------- depth maths
def backproject(u, v, z):
    return ((u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z)


def read_Z(Z, u, v, win=WIN):
    h, w = Z.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return None
    p = Z[max(0, v - win):min(h, v + win + 1), max(0, u - win):min(w, u + win + 1)]
    vals = p[p > 0]
    return float(np.median(vals)) if vals.size else None


def point_info(Z, u, v):
    z = read_Z(Z, u, v)
    if z is None:
        return {"u": u, "v": v, "z": None}
    X, Y, Zz = backproject(u, v, z)
    return {"u": u, "v": v, "z": z, "X": X, "Y": Y, "Z": Zz,
            "dist": float(np.sqrt(X * X + Y * Y + Zz * Zz))}


# ------------------------------------------------------------ Depth-Anything 3D
class DAVideo:
    """Video + per-frame Depth-Anything depth, anchored to metric from the
    recording's RealSense calibration still."""

    def __init__(self, rec_dir):
        self.rec_dir = rec_dir
        self.cap = cv2.VideoCapture(os.path.join(rec_dir, "rgb.mp4"))
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.W = int(self.cap.get(3)); self.H = int(self.cap.get(4))
        self.da = da_depth.DA()
        self.ab, self.fit_err, self.fit_r2 = self._anchor()
        self._frame_cache = {}
        self._depth_cache = {}

    def _anchor(self):
        rgb = cv2.imread(os.path.join(self.rec_dir, "calibration", "frame_01.jpg"))
        rs = cv2.imread(os.path.join(self.rec_dir, "calibration",
                                     "frame_01_depth.png"), cv2.IMREAD_UNCHANGED)
        if rgb is None or rs is None:
            return None, None, None
        disp = self.da.disp(rgb)
        ab = da_depth.fit_metric(disp, rs)
        if ab is None:
            return None, None, None
        err, r2 = da_depth.fit_quality(disp, rs, ab)
        return ab, err, r2

    def frame(self, idx):
        idx = max(0, min(self.n - 1, idx))
        if idx not in self._frame_cache:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, im = self.cap.read()
            self._frame_cache[idx] = im if ok else np.zeros(
                (self.H, self.W, 3), np.uint8)
            if len(self._frame_cache) > 400:
                self._frame_cache.pop(next(iter(self._frame_cache)))
        return self._frame_cache[idx]

    def depth(self, idx):
        idx = max(0, min(self.n - 1, idx))
        if idx not in self._depth_cache:
            disp = self.da.disp(self.frame(idx))
            self._depth_cache[idx] = (da_depth.disp_to_Z(disp, self.ab)
                                      if self.ab else disp.astype(np.float32))
            if len(self._depth_cache) > 400:
                self._depth_cache.pop(next(iter(self._depth_cache)))
        return self._depth_cache[idx]


# ------------------------------------------------------------------- overlay
def _panel(img, lines, org, scale=0.5, fg=(255, 255, 255)):
    x, y = org
    w = max(cv2.getTextSize(s, FONT, scale, 1)[0][0] for s in lines) + 12
    h = int(len(lines) * (scale * 38 + 4)) + 8
    over = img.copy()
    cv2.rectangle(over, (x - 6, y - 18), (x - 6 + w, y - 18 + h), (0, 0, 0), -1)
    cv2.addWeighted(over, 0.55, img, 0.45, 0, img)
    yy = y
    for s in lines:
        cv2.putText(img, s, (x, yy), FONT, scale, fg, 1, cv2.LINE_AA)
        yy += int(scale * 38 + 4)


def fmt_pt(info, label=""):
    if info["z"] is None:
        return [f"{label}({info['u']},{info['v']}) depth n/a"]
    return [f"{label}px ({info['u']},{info['v']})",
            f"{label}Z {info['z']:.0f} mm ({info['z']/1000:.3f} m)",
            f"{label}3-D ({info['X']:.0f},{info['Y']:.0f},{info['Z']:.0f}) mm",
            f"{label}distance {info['dist']/1000:.3f} m"]


def render(rgb, Z, cursor, markers, note="", compare=(-2, -1)):
    img = rgb.copy()
    if cursor is not None:
        u, v = cursor
        cv2.line(img, (u, 0), (u, img.shape[0]), (60, 60, 60), 1)
        cv2.line(img, (0, v), (img.shape[1], v), (60, 60, 60), 1)
        cv2.circle(img, (u, v), 5, (255, 255, 255), 1)
        _panel(img, fmt_pt(point_info(Z, u, v)), (10, 30))
    for i, (mu, mv) in enumerate(markers):
        c = MARKER_COLOURS[i % len(MARKER_COLOURS)]
        cv2.drawMarker(img, (mu, mv), c, cv2.MARKER_CROSS, 18, 2)
        cv2.circle(img, (mu, mv), 10, c, 2)
        cv2.putText(img, str(i + 1), (mu + 12, mv - 8), FONT, 0.6, c, 2, cv2.LINE_AA)
    if len(markers) >= 2:
        i, j = compare
        (au, av), (bu, bv) = markers[i], markers[j]
        cv2.line(img, (au, av), (bu, bv), (0, 255, 255), 1)
        ia, ib = point_info(Z, au, av), point_info(Z, bu, bv)
        mi, mj = i % len(markers) + 1, j % len(markers) + 1
        lines = [f"MARKER {mi} vs {mj}"]
        if ia["z"] and ib["z"]:
            d3 = np.linalg.norm(np.array(backproject(au, av, ia["z"])) -
                                np.array(backproject(bu, bv, ib["z"])))
            lines += [f"3-D distance {d3:.0f} mm",
                      f"depth gap    {abs(ia['z']-ib['z']):.0f} mm",
                      f"  M{mi} {ia['z']:.0f} / M{mj} {ib['z']:.0f} mm"]
        _panel(img, lines, (10, img.shape[0] - 100), 0.5, (0, 255, 255))
    if note:
        cv2.rectangle(img, (0, 0), (img.shape[1], 24), (30, 30, 30), -1)
        cv2.putText(img, note, (8, 17), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# --------------------------------------------------------------- scene probing
_YOLO = None


def thook_box(rgb):
    global _YOLO
    if _YOLO is None:
        _YOLO = False
        if os.path.isfile(MODEL_PATH):
            try:
                from ultralytics import YOLO
                _YOLO = YOLO(MODEL_PATH)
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


def bar_point(rgb):
    box = thook_box(rgb)
    h, w = rgb.shape[:2]
    if box is None:
        return (w // 2, h // 3)
    x1, y1, x2, y2 = box
    band_b = y1 + int(0.45 * (y2 - y1))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, (0, 0, 150), (180, 70, 255))
    strip = np.zeros((h, w), np.uint8); strip[y1:band_b, x1:x2] = 255
    bright = cv2.morphologyEx(cv2.bitwise_and(bright, strip), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(bright)
    if n > 1:
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[big, cv2.CC_STAT_AREA] > 30:
            return (int(cen[big][0]), int(cen[big][1]))
    return ((x1 + x2) // 2, y1 + int(0.15 * (y2 - y1)))


def cable_point(rgb):
    """Centroid of the red cable mask (or None)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    m = cv2.bitwise_or(cv2.inRange(hsv, (0, 60, 40), (14, 255, 255)),
                       cv2.inRange(hsv, (158, 60, 40), (180, 255, 255)))
    lab = cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)
    m = cv2.bitwise_and(m, cv2.inRange(lab[:, :, 1], 140, 255))
    ys, xs = np.where(m > 0)
    if len(xs) < 40:
        return None
    return (int(np.median(xs)), int(np.median(ys)))


# ------------------------------------------------------------- interactive
def run_interactive(dav, name):
    win = f"point_inspector (DA)  {name}"
    try:
        cv2.namedWindow(win)
    except cv2.error as e:
        print("no display (", e, ") - running headless demo"); run_demo(dav, name); return
    st = {"idx": 0, "play": False, "cursor": None, "markers": [], "guard": False}

    def on_track(pos):
        if not st["guard"]:
            st["idx"] = pos

    def on_mouse(ev, x, y, flags, _):
        st["cursor"] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            st["markers"].append((x, y))
        elif ev == cv2.EVENT_RBUTTONDOWN and st["markers"]:
            st["markers"].pop()

    cv2.createTrackbar("frame", win, 0, max(1, dav.n - 1), on_track)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        if st["play"]:
            st["idx"] = (st["idx"] + 1) % dav.n
            st["guard"] = True; cv2.setTrackbarPos("frame", win, st["idx"])
            st["guard"] = False
        rgb = dav.frame(st["idx"]); Z = dav.depth(st["idx"])
        note = (f"{name}  f{st['idx']}/{dav.n-1}  "
                f"{'PLAY' if st['play'] else 'PAUSE'}  DA depth"
                f"{' (anchored R2=%.2f)' % dav.fit_r2 if dav.fit_r2 else ''}"
                "  space=play slider=scrub click=mark c=clear s=save q=quit")
        cv2.imshow(win, render(rgb, Z, st["cursor"], st["markers"], note))
        k = cv2.waitKey(30 if st["play"] else 20) & 0xFF
        if k == ord("q"):
            break
        elif k == ord(" "):
            st["play"] = not st["play"]
        elif k == ord("c"):
            st["markers"].clear()
        elif k in (81, ord(",")):       # left / ,
            st["idx"] = max(0, st["idx"] - (10 if k == ord(",") else 1))
            cv2.setTrackbarPos("frame", win, st["idx"])
        elif k in (83, ord(".")):       # right / .
            st["idx"] = min(dav.n - 1, st["idx"] + (10 if k == ord(".") else 1))
            cv2.setTrackbarPos("frame", win, st["idx"])
        elif k == ord("s"):
            os.makedirs(OUT_DIR, exist_ok=True)
            p = os.path.join(OUT_DIR, f"{name}_f{st['idx']:05d}_manual.png")
            cv2.imwrite(p, render(rgb, Z, st["cursor"], st["markers"], note))
            print("saved", p)
    cv2.destroyAllWindows()


# ------------------------------------------------------------------ headless demo
def _reddest_window(dav, lo_frac=0.45, hi_frac=0.75, step=20):
    """Scan for the frame with the most red cable (where it drapes the bar)."""
    best = (-1, dav.n // 2)
    for idx in range(int(lo_frac * dav.n), int(hi_frac * dav.n), step):
        rgb = dav.frame(idx)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
        r = int((cv2.bitwise_or(cv2.inRange(hsv, (0, 60, 40), (14, 255, 255)),
                 cv2.inRange(hsv, (158, 60, 40), (180, 255, 255))) > 0).sum())
        if r > best[0]:
            best = (r, idx)
    return best[1]


def run_demo(dav, name):
    """Headless: scrub a window of frames around the cable drape, probe the
    CABLE / bar / background on each (3-D from DA), record a video + a few
    screenshots. Demonstrates 'point anywhere -> 3-D', including on the
    moving cable (which has no RealSense depth)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    centre = _reddest_window(dav)
    frames = [f for f in range(max(0, centre - 200), min(dav.n, centre + 200), 12)]
    if not frames:
        frames = [dav.n // 2]
    shots = os.path.join(OUT_DIR, f"{name}_shots")
    os.makedirs(shots, exist_ok=True)
    for old in glob.glob(os.path.join(shots, "*.png")):
        os.remove(old)
    vw = cv2.VideoWriter(os.path.join(OUT_DIR, f"{name}_inspect_demo.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), 12, (dav.W, dav.H))
    bar = bar_point(dav.frame(centre))
    bg = (int(0.12 * dav.W), int(0.12 * dav.H))
    saved = 0
    for k, idx in enumerate(frames):
        rgb = dav.frame(idx); Z = dav.depth(idx)
        cab = cable_point(rgb) or bar
        markers = [cab, bar, bg]      # M1 cable, M2 bar, M3 background
        note = (f"{name}  f{idx}/{dav.n-1}  DA 3-D demo  "
                "M1=cable  M2=bar  M3=net-behind")
        # headline comparison: cable (M1) vs net-behind (M3)
        frame = render(rgb, Z, cab, markers, note, compare=(0, 2))
        cv2.putText(frame, "cursor follows the CABLE", (cab[0] + 8, cab[1] + 18),
                    FONT, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
        vw.write(frame)
        if k % max(1, len(frames) // 4) == 0 and saved < 4:
            cv2.imwrite(os.path.join(shots, f"{saved+1:02d}_f{idx:05d}.png"), frame)
            saved += 1
            ci = point_info(Z, *cab); gi = point_info(Z, *bg)
            print(f"  f{idx}: cable Z={ci['z'] and round(ci['z'])}mm  "
                  f"net Z={gi['z'] and round(gi['z'])}mm")
    # summary still at the reddest frame
    rgb = dav.frame(centre); Z = dav.depth(centre)
    cab = cable_point(rgb) or bar
    summ = render(rgb, Z, None, [cab, bar, bg],
                  f"{name}  DA point-inspector  cable(M1) vs net(M3)",
                  compare=(0, 2))
    cv2.imwrite(os.path.join(OUT_DIR, f"{name}_inspect.png"), summ)
    for _ in range(24):
        vw.write(summ)
    vw.release()
    print(f"  video -> {name}_inspect_demo.mp4 ({len(frames)} frames) | "
          f"shots -> {name}_shots/ | summary png")


# ------------------------------------------------------------------- driver
def process(rec_dir, interactive):
    name = os.path.basename(rec_dir.rstrip("/"))
    print(f"\n[ {name} ]")
    if not os.path.isfile(os.path.join(rec_dir, "rgb.mp4")):
        print("  no rgb.mp4 - skipped"); return
    dav = DAVideo(rec_dir)
    if dav.ab is None:
        print("  WARNING: no RealSense still to anchor DA - depth is RELATIVE, "
              "not metric (3-D numbers are uncalibrated).")
    if interactive and not (os.environ.get("DISPLAY") or
                            sys.platform in ("darwin", "win32")):
        print("  --interactive needs a display ($DISPLAY unset) - headless demo.")
        interactive = False
    run_interactive(dav, name) if interactive else run_demo(dav, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?")
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()
    if args.input:
        rec = os.path.join(MAY20_ROOT, args.input)
        if not os.path.isdir(rec):
            sys.exit("not a recording: " + rec)
        process(rec, args.interactive); return
    recs = sorted(d for d in glob.glob(os.path.join(MAY20_ROOT, "*"))
                  if os.path.isdir(d))
    print(f"point_inspector (DA) demo over {len(recs)} recordings")
    for r in recs:
        process(r, False)


if __name__ == "__main__":
    main()
