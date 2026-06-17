"""16-Jun v2 — cable detection only.

Full-frame cable detection using HSV+LAB color + MOG2+frame-diff motion.
YOLO bounding box used only to suppress T-hook motion noise.
No bar geometry, no pitch, no arrow annotations.

Run (conda env: intern_muroranIT_py312):
  python cable_detector.py 20260427_152214
  python cable_detector.py 20260427_152214 --frame 120
  python cable_detector.py 20260427_152214 --interactive
  python cable_detector.py                        # default from config
"""
import argparse
import importlib.util
import json
import os
import sys

import cv2
import numpy as np

_HERE    = os.path.dirname(os.path.abspath(__file__))
_INTERN  = _HERE
while os.path.basename(_INTERN) != "intern_program" and os.path.dirname(_INTERN) != _INTERN:
    _INTERN = os.path.dirname(_INTERN)

FONT    = cv2.FONT_HERSHEY_SIMPLEX
OUT_DIR = os.path.join(_HERE, "outputs")
CFG_PATH = os.path.join(_HERE, "config.json")

_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# ─── config ───────────────────────────────────────────────────────────────────
def load_config(path=CFG_PATH):
    with open(path) as f:
        return json.load(f)

# ─── video helpers ────────────────────────────────────────────────────────────
def find_rgb(name):
    """Find rgb.mp4 for a recording name."""
    for root, _, files in os.walk(_INTERN):
        for fn in files:
            if fn == "rgb.mp4" and name in root:
                return os.path.join(root, fn)
    return None

def load_frame(video, fidx=0):
    cap = cv2.VideoCapture(video)
    n   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(fidx, n - 1)))
    ok, frame = cap.read()
    cap.release()
    return (frame, n) if ok else (None, n)

# ─── YOLO T-hook box (for motion suppression only) ────────────────────────────
_YOLO_BOX = None
def load_yolo_box(cfg):
    global _YOLO_BOX
    if _YOLO_BOX is None:
        from ultralytics import YOLO
        _YOLO_BOX = YOLO(cfg["models"]["thook_box"])
    return _YOLO_BOX

def detect_thook_box(frame, model, conf_thr):
    """Return [x1,y1,x2,y2] of highest-confidence T-hook detection, or None."""
    res = model(frame, conf=conf_thr, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return None
    confs = res.boxes.conf.cpu().numpy()
    i     = int(np.argmax(confs))
    return [int(v) for v in res.boxes.xyxy[i].cpu().numpy()]

# ─── cable pipeline (Vision Analyzer, inside T-hook) ─────────────────────────
def load_cable_pipeline(cfg):
    lib_file = os.path.join(_HERE, "analyzer_pipeline_lib.py")
    spec = importlib.util.spec_from_file_location("_pipe_lib_16v2", lib_file)
    lib  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    cfg_path = os.path.join(_HERE, cfg["cable"].get("config", "analyzer_config.json"))
    return lib.load_pipeline(cfg_path)

# ─── full-frame detector ──────────────────────────────────────────────────────
def _red_mask(bgr, ac):
    """HSV two-range OR LAB a* color mask for red cable."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lo1 = tuple(ac["hsv_lo_1"]); hi1 = tuple(ac["hsv_hi_1"])
    lo2 = tuple(ac["hsv_lo_2"]); hi2 = tuple(ac["hsv_hi_2"])
    llo = tuple(ac["lab_lo"]);   lhi = tuple(ac["lab_hi"])
    m = cv2.bitwise_or(cv2.inRange(hsv, lo1, hi1),
                       cv2.inRange(hsv, lo2, hi2))
    m = cv2.bitwise_or(m, cv2.inRange(lab, llo, lhi))
    return m

def _drop_small(mask, min_area):
    if min_area <= 0:
        return mask
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lbl == i] = 255
    return keep

def _clean(mask, min_area=10):
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K5)
    mask = cv2.dilate(mask, _K3)
    return _drop_small(mask, min_area)


class FullFrameDetector:
    """Full-frame cable: HSV+LAB color UNION MOG2+frame-diff motion."""

    def __init__(self, cfg):
        mc = cfg.get("motion", {})
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=mc.get("history", 300),
            varThreshold=mc.get("var_threshold", 40),
            detectShadows=False)
        self.prev_gray    = None
        self.graydiff_thr = mc.get("graydiff_thr", 16)
        self.flood_frac   = mc.get("flood_frac", 0.45)
        self.ac           = cfg.get("approach", {})

    def detect(self, bgr, thook_box=None):
        """Returns (full_cable_mask, motion_mask, flooded)."""
        ac  = self.ac
        red = _red_mask(bgr, ac)

        fg   = self.bg.apply(bgr)
        fg   = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None:
            diff = np.zeros_like(gray)
        else:
            diff = cv2.absdiff(gray, self.prev_gray)
            diff = cv2.threshold(diff, self.graydiff_thr, 255, cv2.THRESH_BINARY)[1]
        self.prev_gray = gray

        motion  = cv2.bitwise_or(fg, diff)
        motion  = cv2.morphologyEx(motion, cv2.MORPH_OPEN, _K3)
        flooded = motion.mean() > 255 * self.flood_frac
        if flooded:
            motion = np.zeros_like(motion)

        # Suppress T-hook box from motion (T-hook itself moves)
        if thook_box is not None and not flooded:
            h, w = motion.shape[:2]
            x1, y1, x2, y2 = thook_box
            pad = 10
            motion[max(0, y1-pad):min(h, y2+pad),
                   max(0, x1-pad):min(w, x2+pad)] = 0

        lab_a      = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 1]
        motion_red = cv2.bitwise_and(
            motion, (lab_a >= ac.get("a_reddish", 135)).astype(np.uint8) * 255)
        full_cable = _clean(cv2.bitwise_or(red, motion_red),
                            min_area=ac.get("min_area", 10))
        return full_cable, motion, flooded

# ─── rendering (no arrows) ────────────────────────────────────────────────────
def _overlay(bgr, mask, color_bgr, alpha):
    out = bgr.copy()
    sel = mask > 0
    if sel.any():
        out[sel] = (out[sel] * (1 - alpha) + np.array(color_bgr) * alpha).astype(np.uint8)
    return out

def render(frame, full_mask, motion_mask, thook_box, flooded, cfg, fidx, nframes, name):
    dc  = cfg.get("display", {})
    col = dc.get("color_mask_bgr",  [0, 80, 255])
    mcol= dc.get("motion_mask_bgr", [0, 165, 255])
    alp = dc.get("mask_alpha", 0.50)

    out = _overlay(frame, full_mask, col, alp)

    # Highlight moving cable pixels brighter
    if motion_mask is not None:
        moving = cv2.bitwise_and(full_mask, motion_mask)
        out    = _overlay(out, moving, mcol, 0.55)

    # T-hook bounding box (rectangle only, no label arrows)
    if thook_box is not None and dc.get("show_thook_box", True):
        x1, y1, x2, y2 = thook_box
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2)

    # Status bar
    n_cable = int(cv2.countNonZero(full_mask))
    status  = "f%d/%d  cable_px=%d" % (fidx, nframes, n_cable)
    if flooded:
        status += "  [CAM MOVED]"
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, status, (6, 15), FONT, 0.48, (200, 200, 200), 1, cv2.LINE_AA)

    # Scale to fit display
    mw = dc.get("max_w", 1280)
    mh = dc.get("max_h", 720)
    s  = min(1.0, mw / out.shape[1], mh / out.shape[0])
    if s < 1.0:
        out = cv2.resize(out, None, fx=s, fy=s)
    return out

# ─── run modes ────────────────────────────────────────────────────────────────
def _open_csv(name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "%s_cable.csv" % name)
    f    = open(path, "w")
    f.write("frame,thook_detected,cable_px,moving_px,flooded\n")
    return f, path

def _write_csv(f, fidx, thook_box, full_mask, motion_mask, flooded):
    cable_px  = int(cv2.countNonZero(full_mask))
    if motion_mask is not None:
        moving_px = int(cv2.countNonZero(
            cv2.bitwise_and(full_mask, motion_mask)))
    else:
        moving_px = 0
    f.write("%d,%d,%d,%d,%d\n" % (
        fidx,
        1 if thook_box is not None else 0,
        cable_px, moving_px, 1 if flooded else 0))


def run_video(video, name, cfg):
    cap     = cv2.VideoCapture(video)
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    ok, frame = cap.read()
    if not ok:
        print("could not read", video); return

    yolo    = load_yolo_box(cfg)
    ff_det  = FullFrameDetector(cfg)
    conf    = cfg["models"]["thook_conf"]
    every   = max(1, int(cfg["video"].get("every", 1)))
    cap_max = int(cfg["video"].get("max_frames", 0))
    snap_ev = int(cfg["video"].get("snapshot_every", 30))
    fps     = cfg["video"].get("fps", 30)

    os.makedirs(OUT_DIR, exist_ok=True)
    snap_dir = os.path.join(OUT_DIR, "%s_frames" % name)
    os.makedirs(snap_dir, exist_ok=True)
    vw      = None
    csv_f, csv_path = _open_csv(name)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fidx = -1;  processed = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fidx += 1
        if fidx % every:
            continue

        thook_box = detect_thook_box(frame, yolo, conf)
        full_mask, motion_mask, flooded = ff_det.detect(frame, thook_box)
        canvas = render(frame, full_mask, motion_mask, thook_box,
                        flooded, cfg, fidx, nframes, name)

        if vw is None:
            oh, ow = canvas.shape[:2]
            vw = cv2.VideoWriter(
                os.path.join(OUT_DIR, "%s_cable.mp4" % name),
                cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
        vw.write(canvas)
        _write_csv(csv_f, fidx, thook_box, full_mask, motion_mask, flooded)

        if processed % snap_ev == 0:
            cv2.imwrite(os.path.join(snap_dir, "%05d.png" % fidx), canvas)
        processed += 1
        if cap_max and processed >= cap_max:
            break

    cap.release()
    if vw: vw.release()
    csv_f.close()
    print("  video -> %s_cable.mp4  (%d frames)" % (name, processed))
    print("  csv   -> %s" % csv_path)


def run_single(video, name, cfg, fidx=0):
    frame, nframes = load_frame(video, fidx)
    if frame is None:
        print("could not read frame"); return

    yolo      = load_yolo_box(cfg)
    ff_det    = FullFrameDetector(cfg)
    conf      = cfg["models"]["thook_conf"]

    thook_box = detect_thook_box(frame, yolo, conf)
    full_mask, motion_mask, flooded = ff_det.detect(frame, thook_box)
    canvas = render(frame, full_mask, motion_mask, thook_box,
                    flooded, cfg, fidx, nframes, name)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "%s_f%05d_cable.png" % (name, fidx))
    cv2.imwrite(out_path, canvas)
    print("  saved", out_path)
    print("  cable_px =", cv2.countNonZero(full_mask))
    if flooded:
        print("  [CAM MOVED - motion cleared]")


def run_interactive(video, name, cfg, start_fidx=0):
    frame0, nframes = load_frame(video, 0)
    if frame0 is None:
        print("cannot open", video); return

    yolo   = load_yolo_box(cfg)
    ff_det = FullFrameDetector(cfg)
    conf   = cfg["models"]["thook_conf"]
    every  = max(1, int(cfg["video"].get("every", 1)))
    fps    = cfg["video"].get("fps", 30)
    pdly   = max(1, int(1000.0 / fps))

    win = "cable_detector  %s" % name
    try:
        cv2.namedWindow(win)
    except cv2.error as e:
        print("no display (%s) — running single frame instead" % e)
        run_single(video, name, cfg, start_fidx); return

    os.makedirs(OUT_DIR, exist_ok=True)
    playing = True
    fidx    = start_fidx
    print("  SPACE play/pause  n/b step  p save  q quit")

    while True:
        frame, _ = load_frame(video, fidx)
        if frame is None:
            break

        thook_box = detect_thook_box(frame, yolo, conf)
        full_mask, motion_mask, flooded = ff_det.detect(frame, thook_box)
        canvas = render(frame, full_mask, motion_mask, thook_box,
                        flooded, cfg, fidx, nframes, name)

        tag   = "PLAYING" if playing else "PAUSED"
        shown = canvas.copy()
        cv2.putText(shown, "%s  SPACE n/b p q" % tag,
                    (8, shown.shape[0] - 8), FONT, 0.45,
                    (0, 255, 120) if playing else (0, 200, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, shown)

        k = cv2.waitKey(pdly if playing else 0) & 0xFF
        if   k == ord("q"):                         break
        elif k == ord(" "):                         playing = not playing
        elif k in (ord("n"), ord(".")):
            playing = False;  fidx = min(nframes-1, fidx+every)
        elif k in (ord("b"), ord(",")):
            playing = False;  fidx = max(0, fidx-every)
        elif k == ord("p"):
            p = os.path.join(OUT_DIR, "%s_f%05d_cable.png" % (name, fidx))
            cv2.imwrite(p, canvas);  print("saved", p)
        elif playing:
            fidx += every
            if fidx >= nframes - 1:
                fidx    = nframes - 1
                playing = False

    cv2.destroyAllWindows()

# ─── main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input",       nargs="?", help="recording name e.g. 20260427_152214")
    ap.add_argument("--frame",     type=int,  default=None)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--config",    default=CFG_PATH)
    args = ap.parse_args()

    cfg  = load_config(args.config)
    name = args.input or cfg["video"]["default_recording"]
    video = find_rgb(name)
    if video is None:
        sys.exit("no rgb.mp4 for recording '%s'" % name)
    print("[ %s ]  %s" % (name, video))

    has_display = bool(os.environ.get("DISPLAY")) or sys.platform in ("darwin", "win32")
    if args.interactive and has_display:
        run_interactive(video, name, cfg, args.frame or 0)
    elif args.frame is not None:
        run_single(video, name, cfg, args.frame)
    else:
        if args.interactive:
            print("  --interactive needs a display — running whole clip instead.")
        run_video(video, name, cfg)


if __name__ == "__main__":
    main()
