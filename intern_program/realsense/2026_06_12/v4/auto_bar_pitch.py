"""12-Jun v2 - AUTOMATIC bar-pitch (YOLO-pose bar + GUI cable detection).

This is v1's pitch maths (../v1/bar_pitch_manual.py) made AUTOMATIC:

  * the bar L / M / R are no longer clicked - a YOLO-POSE keypoint model
    (v6-2: models/thook_keypoint_v6-2.pt, 3 keypoints 0=Left 1=Right 2=Middle)
    predicts them every frame;
  * the 3 keypoints are forced COLLINEAR (projected onto their best-fit line)
    before the geometry - "use the collinear method to move the point" - since
    the real bar is straight, this removes the across-bar prediction jitter and
    gives the clean collinear L/M/R the 3-point method needs;
  * the cable touch points are no longer clicked - the cable mask comes from the
    vision-analyzer GUI pipeline (analyzer_pipeline_lib.py + analyzer_config.json,
    exactly like 2026_06_01/v2), and where the cable crosses the bar = a touch.

Everything downstream (bar slope + depth tilt from the 3 points, the
perspective + linear pitch, the "1 px = X mm" scale, the mm-ruler, the side
panel) is the SAME code as v1, imported from ../v1.

Run (conda env: intern_muroranIT_py312):

  python auto_bar_pitch.py 20260427_152214                # whole clip -> mp4 + csv
  python auto_bar_pitch.py 20260427_152214 --frame 120    # one frame -> png + json
  python auto_bar_pitch.py 20260427_152214 --interactive  # live player (SPACE play/pause, n/b step, p save, q quit)
  python auto_bar_pitch.py                                 # batch default clip
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_INTERN = _HERE
while (os.path.basename(_INTERN) != "intern_program"
       and os.path.dirname(_INTERN) != _INTERN):
    _INTERN = os.path.dirname(_INTERN)
OUT_DIR = os.path.join(_HERE, "outputs")
CONFIG_PATH = os.path.join(_HERE, "config.json")

# reuse ALL of the manual lib's geometry + rendering (same maths). v4 uses
# v3's lib (v3 = v1 + the 'k' marker toggle), so the alias `v1` below is v3's
# bar_pitch_manual.py.
_LIB_DIR = os.path.abspath(os.path.join(_HERE, "..", "v3"))
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)
import bar_pitch_manual as v1   # noqa: E402  (this is v3's lib)

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ------------------------------------------------------------------- loaders
def load_config(path):
    with open(path) as f:
        return json.load(f)


def find_rgb(name):
    return v1.find_rgb(name)


_POSE = None


def load_pose(cfg):
    global _POSE
    if _POSE is None:
        from ultralytics import YOLO
        _POSE = YOLO(cfg["pose"]["model_path"])
    return _POSE


def load_cable_pipeline(cfg):
    """The GUI cable pipeline (analyzer_pipeline_lib.py + analyzer_config.json)."""
    lib_file = os.path.join(_HERE, "analyzer_pipeline_lib.py")
    spec = importlib.util.spec_from_file_location("analyzer_pipeline_lib_v2",
                                                  lib_file)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    cfg_path = os.path.join(_HERE, cfg["cable"].get("config", "analyzer_config.json"))
    return lib.load_pipeline(cfg_path)


# ------------------------------------------------------- pose -> collinear L/M/R
def pose_bar(frame, model, cfg):
    """Return (L, R, M, box, conf, kpt_min) in original px, or None.
    Keypoints: 0=Left, 1=Right, 2=Middle."""
    res = model(frame, conf=cfg["pose"]["conf"], verbose=False)[0]
    if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
        return None
    confs = res.boxes.conf.cpu().numpy()
    i = int(np.argmax(confs))
    kp = res.keypoints.data[i].cpu().numpy()        # (3,3): x, y, conf
    if kp.shape[0] < 3:
        return None
    kmin = float(np.min(kp[:, 2]))
    if kmin < cfg["pose"]["kpt_conf"]:
        return None
    box = [int(v) for v in res.boxes.xyxy[i].cpu().numpy()]
    return kp[:, :2].astype(float), box, float(confs[i]), kmin


def collinear_fix(pts3):
    """Move the 3 keypoints onto their best-fit line (PCA / total-least-squares),
    keeping index order (0=L, 1=R, 2=M). Returns the projected points."""
    P = np.asarray(pts3, float)
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c)
    d = vt[0]                                        # unit line direction
    return c + np.outer((P - c) @ d, d)


# --------------------------------------------------- cable touches on the bar
def cable_mask(frame, pipe, cfg):
    key = cfg["cable"].get("cable_mask_key", "rgb_mask")
    m = pipe.final_mask(frame, key=key)
    if m is None:
        return np.zeros(frame.shape[:2], np.uint8)
    if m.ndim == 3:
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    return m


def cable_touches(mask, L, R, cfg):
    """Where the cable crosses the bar -> touch marks. Scan along the bar; a run
    of columns with cable within near_band_px perpendicular of the bar is one
    touch, placed at the cable's highest point (within above_scan_px) so the
    side panel shows how high the cable sits."""
    if mask is None or L is None or R is None:
        return []
    h, w = mask.shape[:2]
    lu, lv = L
    ru, rv = R
    dx, dy = ru - lu, rv - lv
    blen = math.hypot(dx, dy)
    if blen < 2:
        return []
    ux, uy = dx / blen, dy / blen                    # along-bar unit
    nx, ny = dy / blen, -dx / blen                   # normal, +ve = above (up)
    c = cfg["cable"]
    near = int(c.get("near_band_px", 6))
    scan_up = int(c.get("above_scan_px", 80))
    min_run = int(c.get("min_run_px", 4))
    min_gap = int(c.get("min_gap_px", 10))

    def cable_at(bx, by, o):
        x, y = int(round(bx + nx * o)), int(round(by + ny * o))
        return 0 <= x < w and 0 <= y < h and mask[y, x] > 0

    present = []
    s = 0.0
    while s <= blen:
        bx, by = lu + ux * s, lv + uy * s
        present.append(any(cable_at(bx, by, o) for o in range(-near, near + 1)))
        s += 1.0
    # runs -> touch marks (placed at cable's highest point above the bar)
    raw = []
    i, N = 0, len(present)
    while i < N:
        if present[i]:
            j = i
            while j < N and present[j]:
                j += 1
            if (j - i) >= min_run:
                cs = (i + j) / 2.0
                bx, by = lu + ux * cs, lv + uy * cs
                ha = 0
                for o in range(0, scan_up + 1):
                    if cable_at(bx, by, o):
                        ha = o
                raw.append((cs, (int(round(bx + nx * ha)), int(round(by + ny * ha)))))
            i = j
        else:
            i += 1
    # merge touches whose along-bar centres are closer than min_gap
    raw.sort()
    touches = []
    for cs, pt in raw:
        if touches and abs(cs - touches[-1][0]) < min_gap:
            continue
        touches.append((cs, pt))
    return [pt for _, pt in touches]


# ------------------------------------------------------------------- rendering
def tint_mask(disp, mask, crop, scale, color=(0, 0, 255), alpha=0.45):
    x0, y0 = crop[0], crop[1]
    x1 = min(mask.shape[1], int(x0 + disp.shape[1] / scale))
    y1 = min(mask.shape[0], int(y0 + disp.shape[0] / scale))
    sub = mask[y0:y1, x0:x1]
    if sub.size == 0:
        return
    sub = cv2.resize(sub, (disp.shape[1], disp.shape[0]),
                     interpolation=cv2.INTER_NEAREST)
    sel = sub > 0
    if sel.any():
        disp[sel] = (disp[sel] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def fit_to(img, W, H):
    """Scale img to fit inside (W,H) keeping aspect, pad to exactly (W,H). Keeps
    every video frame the SAME size (the focused crop varies per frame)."""
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    r = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
    out = np.zeros((H, W, 3), np.uint8)
    out[:r.shape[0], :r.shape[1]] = r
    return out


def box_crop(box, shape, pad_frac):
    h, w = shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * pad_frac, (y2 - y1) * pad_frac
    return (max(0, int(x1 - pw)), max(0, int(y1 - ph)),
            min(w, int(x2 + pw)), min(h, int(y2 + ph)))


def render(frame, det, cable_pts, mask, g, marks, pitches, cfg, bar_len,
           name, fidx, nframes, marker_mode="full", show_desc=True):
    """Build the v4 canvas, reusing v3's render. marker_mode ('full'/'small'/
    'hidden') hides/shrinks the L/M/R markers; a CLEAN focus (no mask/marks)
    sits beside the annotated one; show_desc=False hides the HUD."""
    if det is not None:
        L, R, M, box, bconf, kmin = det
        crop = box_crop(box, frame.shape, cfg["zoom"]["pad_frac"])
        pts = {"L": L, "M": M, "R": R}
    else:
        crop = (0, 0, frame.shape[1], frame.shape[0])
        pts = {"L": None, "M": None, "R": None}
        bconf = kmin = 0.0
    disp, x0, y0, scale = v1.make_view(frame, crop, cfg["zoom"]["max_display_w"],
                                       cfg["zoom"]["max_display_h"], 1.0)
    clean = disp.copy()                          # focus crop, NO mask / marks
    tint_mask(disp, mask, (x0, y0), scale)
    v1.draw_overlay(disp, x0, y0, scale, pts, cable_pts, g, cfg, bar_len,
                    marker_mode)
    raw = v1.raw_thumb(frame, crop)
    hud = None
    if show_desc:
        lines = v1.hud_lines(g, marks, pitches, bar_len, name, fidx, nframes,
                             "AUTO v6-2")
        if det is not None:
            lines.insert(1, "pose conf %.2f  kpt %.2f   cable touches %d   [collinear]"
                         % (bconf, kmin, len(cable_pts)))
        else:
            lines.insert(1, "no T-hook pose detected this frame")
        hud = v1.text_panel(lines)
    strip = v1.side_strip(marks, bar_len, cfg, g)
    return v1.compose(disp, v1.clean_panel(clean), raw, hud, strip)


# ------------------------------------------------------------------- per-frame
class Smoother:
    """EMA low-pass on the 3 keypoints to steady the bar (and the tilt)."""
    def __init__(self, alpha):
        self.alpha = alpha
        self.prev = None

    def __call__(self, P):
        if self.prev is None or self.alpha >= 1.0:
            self.prev = P
        else:
            self.prev = self.alpha * P + (1 - self.alpha) * self.prev
        return self.prev


def analyze_frame(frame, model, pipe, cfg, bar_len, m_frac, K, smoother):
    det = pose_bar(frame, model, cfg)
    mask = cable_mask(frame, pipe, cfg)
    if det is None:
        return None, [], None, [], [], mask
    kp_xy, box, bconf, kmin = det
    if cfg.get("collinear", True):
        kp_xy = collinear_fix(kp_xy)
    kp_xy = smoother(kp_xy)
    L = (float(kp_xy[0][0]), float(kp_xy[0][1]))
    R = (float(kp_xy[1][0]), float(kp_xy[1][1]))
    M = (float(kp_xy[2][0]), float(kp_xy[2][1]))
    g = v1.bar_geometry(L, M, R, K, bar_len, m_frac)
    cab = cable_touches(mask, L, R, cfg)
    marks, pitches = v1.analyze_cable(cab, L, R, g, bar_len)
    det_full = (L, R, M, box, bconf, kmin)
    return det_full, cab, g, marks, pitches, mask


# ------------------------------------------------------------------- modes
def run_video(video, name, cfg, bar_len, m_frac, K0):
    cap = cv2.VideoCapture(video)
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    ok, frame = cap.read()
    if not ok:
        print("could not read", video); return
    h, w = frame.shape[:2]
    K = v1.fit_intrinsics(K0, w, h)
    model = load_pose(cfg)
    pipe = load_cable_pipeline(cfg)
    smoother = Smoother(cfg["pose"].get("ema_alpha", 1.0))
    os.makedirs(OUT_DIR, exist_ok=True)
    snaps = os.path.join(OUT_DIR, "%s_panels" % name)
    os.makedirs(snaps, exist_ok=True)
    every = max(1, int(cfg["video"].get("every", 1)))
    cap_max = int(cfg["video"].get("max_frames", 0))
    snap_every = int(cfg["video"].get("snapshot_every", 30))
    fps = cfg["video"].get("fps", 30)

    vw = None
    csv = open(os.path.join(OUT_DIR, "%s_auto_barpitch.csv" % name), "w")
    csv.write("frame,detected,pose_conf,bar_angle_deg,out_of_plane_deg,"
              "mm_per_px,n_touches,pitch_tilt_mm,pitch_linear_mm\n")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fidx = -1
    processed = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fidx += 1
        if fidx % every:
            continue
        det, cab, g, marks, pitches, mask = analyze_frame(
            frame, model, pipe, cfg, bar_len, m_frac, K, smoother)
        canvas = render(frame, det, cab, mask, g, marks, pitches, cfg, bar_len,
                        name, fidx, nframes, cfg.get("marker_mode", "full"),
                        cfg.get("show_desc", True))
        if vw is None:
            outh, outw = canvas.shape[:2]
            vw = cv2.VideoWriter(
                os.path.join(OUT_DIR, "%s_auto_barpitch.mp4" % name),
                cv2.VideoWriter_fourcc(*"mp4v"), fps, (outw, outh))
        vw.write(fit_to(canvas, outw, outh))
        plin = v1._linear_pitch(marks)
        csv.write("%d,%d,%.3f,%s,%s,%s,%d,%s,%s\n" % (
            fidx, 1 if det else 0, det[4] if det else 0.0,
            "%.2f" % g["in_plane_deg"] if g else "",
            "%.2f" % g["out_of_plane_deg"] if (g and g["has_tilt"]) else "",
            "%.3f" % g["mm_per_px"] if g else "",
            len(cab),
            " ".join("%.1f" % p for p in pitches),
            " ".join("%.1f" % p for p in plin)))
        if processed % snap_every == 0:
            cv2.imwrite(os.path.join(snaps, "%05d.png" % fidx), canvas)
        processed += 1
        if cap_max and processed >= cap_max:
            break
    cap.release()
    if vw:
        vw.release()
    csv.close()
    print("  video  -> %s_auto_barpitch.mp4  (%d frames)" % (name, processed))
    print("  csv    -> %s_auto_barpitch.csv" % name)
    print("  panels -> %s_panels/" % name)


def run_single(video, name, cfg, bar_len, m_frac, K0, fidx):
    frame, nframes = v1.load_frame(video, fidx)
    if frame is None:
        print("could not read frame"); return
    h, w = frame.shape[:2]
    K = v1.fit_intrinsics(K0, w, h)
    model = load_pose(cfg)
    pipe = load_cable_pipeline(cfg)
    smoother = Smoother(1.0)
    det, cab, g, marks, pitches, mask = analyze_frame(
        frame, model, pipe, cfg, bar_len, m_frac, K, smoother)
    canvas = render(frame, det, cab, mask, g, marks, pitches, cfg, bar_len,
                    name, fidx, nframes, cfg.get("marker_mode", "full"),
                    cfg.get("show_desc", True))
    os.makedirs(OUT_DIR, exist_ok=True)
    stem = "%s_f%05d_auto" % (name, fidx)
    cv2.imwrite(os.path.join(OUT_DIR, stem + ".png"), canvas)
    data = {"recording": name, "frame": fidx, "detected": bool(det),
            "bar_length_mm": bar_len,
            "L": det[0] if det else None, "R": det[1] if det else None,
            "M": det[2] if det else None,
            "pose_conf": det[4] if det else None,
            "cable_touch_px": cab, "bar_geometry": g, "cable_marks": marks,
            "pitch_mm": pitches, "pitch_linear_mm": v1._linear_pitch(marks)}
    with open(os.path.join(OUT_DIR, stem + ".json"), "w") as f:
        json.dump(data, f, indent=2)
    for ln in v1.hud_lines(g, marks, pitches, bar_len, name, fidx, nframes, "AUTO"):
        print("   ", ln)
    print("  saved", os.path.join(OUT_DIR, stem + ".png"))
    print("  saved", os.path.join(OUT_DIR, stem + ".json"))


def run_interactive(video, name, cfg, bar_len, m_frac, K0, fidx):
    frame, nframes = v1.load_frame(video, fidx)
    if frame is None:
        print("no frame"); return
    h, w = frame.shape[:2]
    K = v1.fit_intrinsics(K0, w, h)
    model = load_pose(cfg)
    pipe = load_cable_pipeline(cfg)
    smoother = Smoother(1.0)
    win = "auto_bar_pitch  %s" % name
    try:
        cv2.namedWindow(win)
    except cv2.error as e:
        print("no display (", e, ") - single-frame instead")
        run_single(video, name, cfg, bar_len, m_frac, K0, fidx); return
    mh = cfg.get("display", {}).get("interactive_max_h", 680)
    mw = cfg.get("display", {}).get("interactive_max_w", 1400)
    every = max(1, int(cfg["video"].get("every", 1)))
    fps = cfg["video"].get("fps", 30)
    play_delay = max(1, int(1000.0 / fps))
    playing = True            # start PLAYING (press SPACE to pause)
    marker_mode = cfg.get("marker_mode", "full")
    show_desc = cfg.get("show_desc", True)   # 'i' = the HUD description panel
    show_top = True                          # 't' = the top control banner
    print("  controls:  SPACE play/pause  n/b step  k markers  i description  t top-bar  p save  q quit")
    while True:
        frame, nframes = v1.load_frame(video, fidx)
        det, cab, g, marks, pitches, mask = analyze_frame(
            frame, model, pipe, cfg, bar_len, m_frac, K, smoother)
        canvas = render(frame, det, cab, mask, g, marks, pitches, cfg, bar_len,
                        name, fidx, nframes, marker_mode, show_desc)
        cs = min(1.0, mh / canvas.shape[0], mw / canvas.shape[1])
        shown = cv2.resize(canvas, None, fx=cs, fy=cs) if cs < 1 else canvas
        if show_top:                             # 't' hides ONLY this top banner
            tag = "PLAYING" if playing else "PAUSED"
            cv2.putText(shown, "%s  f%d/%d  SPACE play  n/b step  k mark(%s)  i desc  t top  p save  q quit"
                        % (tag, fidx, nframes, marker_mode), (8, 18), FONT, 0.5,
                        (0, 255, 120) if playing else (0, 200, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, shown)
        k = cv2.waitKey(play_delay if playing else 0) & 0xFF
        if k == ord("q"):
            break
        elif k == ord(" "):
            playing = not playing
        elif k == ord("k"):
            marker_mode = {"full": "small", "small": "hidden",
                           "hidden": "full"}[marker_mode]
        elif k == ord("i"):
            show_desc = not show_desc
        elif k == ord("t"):
            show_top = not show_top
        elif k in (ord("n"), ord(".")):
            playing = False
            fidx = min(nframes - 1, fidx + every)
        elif k in (ord("b"), ord(",")):
            playing = False
            fidx = max(0, fidx - every)
        elif k == ord("p"):
            os.makedirs(OUT_DIR, exist_ok=True)
            p = os.path.join(OUT_DIR, "%s_f%05d_auto.png" % (name, fidx))
            cv2.imwrite(p, canvas); print("saved", p)
        if playing and k not in (ord(" "), ord("k"), ord("i"), ord("t"), ord("n"), ord("."), ord("b"), ord(",")):
            fidx += every
            if fidx >= nframes - 1:        # reached the end -> pause on last frame
                fidx = nframes - 1
                playing = False
    cv2.destroyAllWindows()


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?", help="recording name, e.g. 20260427_152214")
    ap.add_argument("--frame", type=int, default=None, help="single-frame mode")
    ap.add_argument("--interactive", action="store_true", help="live viewer")
    ap.add_argument("--bar-length-mm", type=float, default=None)
    ap.add_argument("--config", default=CONFIG_PATH)
    args = ap.parse_args()

    cfg = load_config(args.config)
    name = args.input or cfg["video"]["default_recording"]
    bar_len = args.bar_length_mm or cfg["bar_length_mm"]
    m_frac = cfg.get("m_pos_frac", 0.5)
    K0 = cfg["intrinsics"]
    video = find_rgb(name)
    if video is None:
        sys.exit("no rgb.mp4 for recording '%s'" % name)
    print("[ %s ]  %s" % (name, video))

    has_display = bool(os.environ.get("DISPLAY")) or sys.platform in ("darwin", "win32")
    if args.interactive and has_display:
        run_interactive(video, name, cfg, bar_len, m_frac, K0, args.frame or 0)
    elif args.frame is not None:
        run_single(video, name, cfg, bar_len, m_frac, K0, args.frame)
    else:
        if args.interactive:
            print("  --interactive needs a display - running the whole clip instead.")
        run_video(video, name, cfg, bar_len, m_frac, K0)


if __name__ == "__main__":
    main()
