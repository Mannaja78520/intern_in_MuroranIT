"""16-Jun — cable approach analyzer.

Combines:
  * 2026_05_18  full-frame cable detection
      HSV+LAB color mask  UNION  MOG2+frame-diff motion mask
      T-hook box (from pose model) suppresses motion noise
  * 2026_06_12/v2  YOLO-pose bar + collinear keypoints + pitch

No separate drone model — pose model only.

Relative measurements BEFORE cable touches bar:
  1. Along-bar  : signed px / mm from bar center M  (+ = toward R,  - = toward L)
  2. Above-bar  : perpendicular px / mm above bar    (+ = above,     0 = on bar)
  Only MOVING cable pixels (cable AND motion mask) are used → static noise ignored.

Run (conda env: intern_muroranIT_py312):
  python cable_approach_analyzer.py 20260427_152214
  python cable_approach_analyzer.py 20260427_152214 --frame 120
  python cable_approach_analyzer.py 20260427_152214 --interactive
  python cable_approach_analyzer.py                        # default from config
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
while os.path.basename(_INTERN) != "intern_program" and os.path.dirname(_INTERN) != _INTERN:
    _INTERN = os.path.dirname(_INTERN)

# Reuse bar geometry + rendering from 06_12/v1
_V1_DIR = os.path.abspath(os.path.join(_HERE, "..", "2026_06_12", "v1"))
if _V1_DIR not in sys.path:
    sys.path.insert(0, _V1_DIR)
import bar_pitch_manual as v1  # noqa: E402

FONT     = cv2.FONT_HERSHEY_SIMPLEX
OUT_DIR  = os.path.join(_HERE, "outputs")
CFG_PATH = os.path.join(_HERE, "config.json")

_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# ══════════════════════════════════════════════════════════ loaders
def load_config(path=CFG_PATH):
    with open(path) as f:
        return json.load(f)

_POSE = None
def load_pose(cfg):
    global _POSE
    if _POSE is None:
        from ultralytics import YOLO
        _POSE = YOLO(cfg["pose"]["model_path"])
    return _POSE

def load_cable_pipeline(cfg):
    lib_file = os.path.join(_HERE, "analyzer_pipeline_lib.py")
    spec = importlib.util.spec_from_file_location("_pipe_lib_16jun", lib_file)
    lib  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    cfg_path = os.path.join(_HERE, cfg["cable"].get("config", "analyzer_config.json"))
    return lib.load_pipeline(cfg_path)

# ══════════════════════════════════════════════════════════ pose bar
def pose_bar(frame, model, cfg):
    """Detect T-hook. Returns (kp_xy[3,2], box[4], box_conf, kpt_min) or None."""
    res = model(frame, conf=cfg["pose"]["conf"], verbose=False)[0]
    if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
        return None
    confs = res.boxes.conf.cpu().numpy()
    i     = int(np.argmax(confs))
    kp    = res.keypoints.data[i].cpu().numpy()   # (3,3) x y conf
    if kp.shape[0] < 3:
        return None
    kmin = float(np.min(kp[:, 2]))
    if kmin < cfg["pose"]["kpt_conf"]:
        return None
    box = [int(v) for v in res.boxes.xyxy[i].cpu().numpy()]
    return kp[:, :2].astype(float), box, float(confs[i]), kmin

def collinear_fix(pts3):
    """Project 3 keypoints onto their best-fit line (PCA / total-least-squares)."""
    P = np.asarray(pts3, float)
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c)
    d = vt[0]
    return c + np.outer((P - c) @ d, d)

class Smoother:
    """EMA low-pass on keypoints."""
    def __init__(self, alpha):
        self.alpha = alpha
        self.prev  = None
    def __call__(self, P):
        if self.prev is None or self.alpha >= 1.0:
            self.prev = P.copy()
        else:
            self.prev = self.alpha * P + (1 - self.alpha) * self.prev
        return self.prev

# ══════════════════════════════════════════════════════════ full-frame detector (05_18 style)
def _red_mask(bgr, ac):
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
    """Full-frame cable detection: HSV+LAB color + MOG2+frame-diff motion (05_18 style)."""
    def __init__(self, cfg):
        mc = cfg.get("motion", {})
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=mc.get("history", 300),
            varThreshold=mc.get("var_threshold", 40),
            detectShadows=False)
        self.prev_gray   = None
        self.graydiff_thr = mc.get("graydiff_thr", 16)
        self.flood_frac   = mc.get("flood_frac", 0.45)
        self.ac           = cfg.get("approach", {})

    def detect(self, bgr, thook_box=None):
        """Returns (full_cable_mask, motion_mask, flooded).
        thook_box [x1,y1,x2,y2] → T-hook area erased from motion mask."""
        ac = self.ac
        red = _red_mask(bgr, ac)

        # MOG2 + grayscale frame-diff
        fg   = self.bg.apply(bgr)
        fg   = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None:
            diff = np.zeros_like(gray)
        else:
            diff = cv2.absdiff(gray, self.prev_gray)
            diff = cv2.threshold(diff, self.graydiff_thr, 255, cv2.THRESH_BINARY)[1]
        self.prev_gray = gray

        motion   = cv2.bitwise_or(fg, diff)
        motion   = cv2.morphologyEx(motion, cv2.MORPH_OPEN, _K3)
        flooded  = motion.mean() > 255 * self.flood_frac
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

# ══════════════════════════════════════════════════════════ inside cable (Vision Analyzer)
def inside_cable_mask(frame, pipe, cfg):
    key = cfg["cable"].get("cable_mask_key", "rgb_mask")
    m   = pipe.final_mask(frame, key=key)
    if m is None:
        return np.zeros(frame.shape[:2], np.uint8)
    if m.ndim == 3:
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    return m

def cable_touches(mask, L, R, cfg):
    """Find where cable crosses the bar (06_12/v2 method)."""
    if mask is None or L is None or R is None:
        return []
    h, w  = mask.shape[:2]
    lu, lv = L;  ru, rv = R
    dx, dy = ru - lu, rv - lv
    blen   = math.hypot(dx, dy)
    if blen < 2:
        return []
    ux, uy = dx / blen, dy / blen
    nx, ny = dy / blen, -dx / blen  # +ve = above bar
    c      = cfg["cable"]
    near   = int(c.get("near_band_px",  6))
    scan_up= int(c.get("above_scan_px", 80))
    min_run= int(c.get("min_run_px",    4))
    min_gap= int(c.get("min_gap_px",    10))

    def cable_at(bx, by, o):
        x = int(round(bx + nx * o));  y = int(round(by + ny * o))
        return 0 <= x < w and 0 <= y < h and mask[y, x] > 0

    present = []
    s = 0.0
    while s <= blen:
        bx, by = lu + ux * s, lv + uy * s
        present.append(any(cable_at(bx, by, o) for o in range(-near, near + 1)))
        s += 1.0

    raw = []
    i, N = 0, len(present)
    while i < N:
        if present[i]:
            j = i
            while j < N and present[j]:
                j += 1
            if (j - i) >= min_run:
                cs     = (i + j) / 2.0
                bx, by = lu + ux * cs, lv + uy * cs
                ha     = 0
                for o in range(0, scan_up + 1):
                    if cable_at(bx, by, o):
                        ha = o
                raw.append((cs, (int(round(bx + nx * ha)),
                                 int(round(by + ny * ha)))))
            i = j
        else:
            i += 1

    raw.sort()
    touches = []
    for cs, pt in raw:
        if touches and abs(cs - touches[-1][0]) < min_gap:
            continue
        touches.append((cs, pt))
    return [pt for _, pt in touches]

# ══════════════════════════════════════════════════════════ relative measurement
def cable_relative(full_mask, motion_mask, L, M, R, g, cfg):
    """Cable position relative to bar BEFORE touching.

    Uses MOVING cable pixels (full_mask AND motion_mask) to ignore static noise.

    Returns dict:
      along_bar_px  signed px from M along bar  (+ = toward R,  - = toward L)
      above_bar_px  perpendicular px above bar   (+ = above bar)
      along_bar_mm  same in mm  (None if no scale)
      above_bar_mm  same in mm  (None if no scale)
      cable_pt      (x, y) centroid pixel
      n_moving_px   number of moving cable pixels used
    """
    result = dict(along_bar_px=None, above_bar_px=None,
                  along_bar_mm=None, above_bar_mm=None,
                  cable_pt=None, n_moving_px=0)
    if L is None or M is None or R is None:
        return result

    # Moving cable pixels only
    if motion_mask is not None:
        moving = cv2.bitwise_and(full_mask, motion_mask)
    else:
        moving = full_mask

    pts = cv2.findNonZero(moving)
    n   = 0 if pts is None else len(pts)
    result["n_moving_px"] = n
    min_px = int(cfg.get("approach", {}).get("min_moving_px", 5))
    if n < min_px:
        return result

    cx = float(np.mean(pts[:, 0, 0]))
    cy = float(np.mean(pts[:, 0, 1]))

    # Bar unit vectors
    lu, lv = L;  ru, rv = R;  mu, mv = M
    dx, dy  = ru - lu, rv - lv
    blen    = math.hypot(dx, dy)
    if blen < 2:
        return result
    ux, uy = dx / blen, dy / blen          # along-bar  (L → R)
    nx, ny = dy / blen, -dx / blen         # normal up  (+ve = above bar in image)

    # 1. Along-bar: signed distance from M  (+ = toward R)
    vx, vy  = cx - mu, cy - mv
    along   = vx * ux + vy * uy

    # 2. Above-bar: perpendicular distance above bar  (+ = above bar / drone side)
    above   = vx * nx + vy * ny

    mm_per_px = (g or {}).get("mm_per_px")

    result["along_bar_px"] = round(float(along), 1)
    result["above_bar_px"] = round(float(above), 1)
    result["cable_pt"]     = (int(round(cx)), int(round(cy)))
    if mm_per_px:
        result["along_bar_mm"] = round(float(along) * mm_per_px, 1)
        result["above_bar_mm"] = round(float(above) * mm_per_px, 1)
    return result

# ══════════════════════════════════════════════════════════ rendering
def _label(img, text, y=14, color=(200, 200, 200)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(img, text, (4, y), FONT, 0.45, color, 1, cv2.LINE_AA)

def _overlay_mask(bgr, mask, color_bgr=(0, 0, 255), alpha=0.5):
    out = bgr.copy()
    sel = mask > 0
    if sel.any():
        out[sel] = (out[sel] * (1 - alpha) + np.array(color_bgr) * alpha).astype(np.uint8)
    return out

def _draw_bar(img, L, R, M, x0, y0, scale):
    def tp(pt):
        return (int(round((pt[0] - x0) * scale)),
                int(round((pt[1] - y0) * scale)))
    if L and R:
        cv2.line(img, tp(L), tp(R), (0, 255, 0), 2, cv2.LINE_AA)
    for pt, col, lbl in [(L, (255, 80, 80), "L"),
                          (R, (80, 80, 255), "R"),
                          (M, (0, 255, 255), "M")]:
        if pt is None:
            continue
        px = tp(pt)
        cv2.circle(img, px, 5, col, -1)
        cv2.putText(img, lbl, (px[0]+6, px[1]-4), FONT, 0.45, col, 1, cv2.LINE_AA)

def _draw_relative(img, rel, L, M, R, x0, y0, scale, g):
    """Draw relative measurement annotation on image."""
    if rel["cable_pt"] is None:
        return
    cx, cy = rel["cable_pt"]
    px = (int(round((cx - x0) * scale)), int(round((cy - y0) * scale)))

    # Cable centroid dot
    cv2.circle(img, px, 6, (0, 165, 255), -1)

    if M is not None:
        mu, mv = M
        mpx = (int(round((mu - x0) * scale)), int(round((mv - y0) * scale)))

        # Horizontal arrow: along-bar (cable centroid → bar center projection)
        if rel["along_bar_px"] is not None:
            lu, lv = L;  ru, rv = R
            dx, dy  = ru - lu, rv - lv
            blen    = math.hypot(dx, dy)
            if blen > 2:
                ux, uy  = dx / blen, dy / blen
                # Project cable centroid onto bar line (find nearest bar point)
                t       = (cx - lu) * ux + (cy - lv) * uy
                bx      = lu + ux * t;  by = lv + uy * t
                bar_px  = (int(round((bx - x0) * scale)),
                           int(round((by - y0) * scale)))
                # Line from bar projection to M (along-bar distance)
                cv2.arrowedLine(img, bar_px, mpx, (0, 200, 255), 2,
                                cv2.LINE_AA, tipLength=0.2)
                # Label
                a_txt = ("%.0fpx" % rel["along_bar_px"]
                         if rel["along_bar_mm"] is None
                         else "%.0fmm" % rel["along_bar_mm"])
                side  = "R" if rel["along_bar_px"] > 0 else "L"
                cv2.putText(img, "%s %s" % (side, a_txt),
                            (bar_px[0]+4, bar_px[1]-6), FONT, 0.45,
                            (0, 200, 255), 1, cv2.LINE_AA)

        # Vertical arrow: above-bar distance (cable centroid → bar projection)
        if rel["above_bar_px"] is not None and rel["above_bar_px"] > 0:
            lu, lv = L;  ru, rv = R
            dx, dy  = ru - lu, rv - lv
            blen    = math.hypot(dx, dy)
            if blen > 2:
                ux, uy  = dx / blen, dy / blen
                t       = (cx - lu) * ux + (cy - lv) * uy
                bx      = lu + ux * t;  by = lv + uy * t
                bar_px  = (int(round((bx - x0) * scale)),
                           int(round((by - y0) * scale)))
                # Arrow from cable centroid down to bar
                cv2.arrowedLine(img, px, bar_px, (0, 255, 180), 2,
                                cv2.LINE_AA, tipLength=0.2)
                b_txt = ("%.0fpx" % rel["above_bar_px"]
                         if rel["above_bar_mm"] is None
                         else "%.0fmm" % rel["above_bar_mm"])
                cv2.putText(img, "^%s" % b_txt,
                            (px[0]+6, (px[1]+bar_px[1])//2), FONT, 0.45,
                            (0, 255, 180), 1, cv2.LINE_AA)

def _draw_thook_box(img, box, x0, y0, scale):
    if box is None:
        return
    x1, y1, x2, y2 = box
    p1 = (int(round((x1-x0)*scale)), int(round((y1-y0)*scale)))
    p2 = (int(round((x2-x0)*scale)), int(round((y2-y0)*scale)))
    cv2.rectangle(img, p1, p2, (0, 220, 0), 2)
    cv2.putText(img, "T-hook", (p1[0]+4, p1[1]+16), FONT, 0.45,
                (0, 220, 0), 1, cv2.LINE_AA)

def render_frame(frame, full_mask, motion_mask,
                 det, inside_mask, touches, g, marks, pitches,
                 rel, cfg, bar_len, name, fidx, nframes, flooded):
    """Build canvas:
      Top-left:  full frame + full cable mask + T-hook box + bar + relative arrows
      Top-right: T-hook crop + inside cable mask + bar + pitch marks
      Bottom:    HUD text
    """
    H, W = frame.shape[:2]

    # ── full frame panel ──────────────────────────────────────────
    full_disp = _overlay_mask(frame, full_mask, color_bgr=(0, 80, 255), alpha=0.45)
    if motion_mask is not None:
        moving = cv2.bitwise_and(full_mask, motion_mask)
        full_disp = _overlay_mask(full_disp, moving, color_bgr=(0, 165, 255), alpha=0.55)

    L = R = M = box = None
    bconf = kmin = 0.0
    if det is not None:
        L, R, M, box, bconf, kmin = det
        _draw_thook_box(full_disp, box, 0, 0, 1.0)
        _draw_bar(full_disp, L, R, M, 0, 0, 1.0)
        _draw_relative(full_disp, rel, L, M, R, 0, 0, 1.0, g)

    # Status tags
    tags = []
    if flooded:
        tags.append("CAM MOVED")
    if rel["above_bar_px"] is not None:
        abv = rel["above_bar_mm"] if rel["above_bar_mm"] is not None else rel["above_bar_px"]
        unit = "mm" if rel["above_bar_mm"] is not None else "px"
        tags.append("above %.0f%s" % (abv, unit))
    if rel["along_bar_px"] is not None:
        aln = rel["along_bar_mm"] if rel["along_bar_mm"] is not None else rel["along_bar_px"]
        unit = "mm" if rel["along_bar_mm"] is not None else "px"
        side = "R" if rel["along_bar_px"] > 0 else "L"
        tags.append("side %s%.0f%s" % (side, abs(aln), unit))
    _label(full_disp, "full-frame  " + ("  ".join(tags) if tags else "(no moving cable)"),
           color=(0, 200, 255))
    MAX_FULL_W, MAX_FULL_H = 640, 480
    sf = min(MAX_FULL_W / W, MAX_FULL_H / H)
    full_disp = cv2.resize(full_disp, (int(W*sf), int(H*sf)))
    full_panel = np.zeros((MAX_FULL_H, MAX_FULL_W, 3), np.uint8)
    full_panel[:full_disp.shape[0], :full_disp.shape[1]] = full_disp

    # ── T-hook crop panel (06_12/v2 style) ───────────────────────
    if det is not None and box is not None:
        crop = v1.box_crop(box, frame.shape, cfg["zoom"]["pad_frac"]) \
               if hasattr(v1, "box_crop") else \
               _box_crop(box, frame.shape, cfg["zoom"]["pad_frac"])
        pts  = {"L": L, "M": M, "R": R}
    else:
        crop = (0, 0, W, H)
        pts  = {"L": None, "M": None, "R": None}

    disp, x0, y0, scale = v1.make_view(
        frame, crop,
        cfg["zoom"]["max_display_w"], cfg["zoom"]["max_display_h"], 1.0)
    disp = _overlay_mask(disp,
                         _crop_mask(inside_mask, crop, disp.shape),
                         color_bgr=(0, 0, 255), alpha=0.45)
    v1.draw_overlay(disp, x0, y0, scale, pts, touches, g, cfg, bar_len)
    _label(disp, "T-hook crop  touches=%d  pitch=%s" % (
        len(touches),
        " ".join("%.0fmm" % p for p in pitches) if pitches else "--"))

    # ── HUD ──────────────────────────────────────────────────────
    lines = v1.hud_lines(g, marks, pitches, bar_len, name, fidx, nframes,
                         "16-Jun approach")
    if det is not None:
        lines.insert(1, "pose conf %.2f  kpt conf %.2f  [collinear]"
                     % (bconf, kmin))
    else:
        lines.insert(1, "no T-hook detected this frame")

    # Relative section
    lines.append("─── relative (moving cable) ───")
    if rel["cable_pt"] is None:
        lines.append("  no moving cable  (n_px=%d)" % rel["n_moving_px"])
    else:
        a_val = ("%.1fmm" % rel["along_bar_mm"]
                 if rel["along_bar_mm"] is not None
                 else "%.1fpx" % rel["along_bar_px"])
        b_val = ("%.1fmm" % rel["above_bar_mm"]
                 if rel["above_bar_mm"] is not None
                 else "%.1fpx" % rel["above_bar_px"])
        side  = ("R (right of center)" if rel["along_bar_px"] > 0
                 else "L (left of center)")
        lines.append("  along-bar: %s  %s" % (a_val, side))
        lines.append("  above-bar: %s  (n_px=%d)" % (b_val, rel["n_moving_px"]))

    hud = v1.text_panel(lines, w=disp.shape[1])

    # ── compose ──────────────────────────────────────────────────
    # Match heights before hstack
    th   = max(full_panel.shape[0], disp.shape[0])
    def _pad_h_panel(img, h):
        if img.shape[0] >= h:
            return img
        pad = np.zeros((h - img.shape[0], img.shape[1], 3), np.uint8)
        return np.vstack([img, pad])
    top  = np.hstack([_pad_h_panel(full_panel, th),
                      _pad_h_panel(_pad_w(disp, MAX_FULL_W), th)])
    side = v1.side_strip(marks, bar_len, cfg, g)
    if hud is not None:
        bh  = max(hud.shape[0], side.shape[0])
        bot = np.hstack([_pad_h_panel(hud,  bh),
                         _pad_h_panel(_pad_w(side, hud.shape[1]), bh)])
    else:
        bot = side
    # Match widths before vstack
    tw = max(top.shape[1], bot.shape[1])
    def _pw(img, w):
        if img.shape[1] >= w: return img
        pad = np.zeros((img.shape[0], w - img.shape[1], 3), np.uint8)
        return np.hstack([img, pad])
    canvas = np.vstack([_pw(top, tw), _pw(bot, tw)])
    return canvas

# ── small helpers ──────────────────────────────────────────────────
def _box_crop(box, shape, pad_frac):
    h, w = shape[:2];  x1, y1, x2, y2 = box
    pw = (x2-x1)*pad_frac;  ph = (y2-y1)*pad_frac
    return (max(0,int(x1-pw)), max(0,int(y1-ph)),
            min(w,int(x2+pw)), min(h,int(y2+ph)))

def _crop_mask(mask, crop, disp_shape):
    if mask is None:
        return np.zeros(disp_shape[:2], np.uint8)
    x0, y0, x1, y1 = crop
    sub = mask[y0:y1, x0:x1]
    if sub.size == 0:
        return np.zeros(disp_shape[:2], np.uint8)
    return cv2.resize(sub, (disp_shape[1], disp_shape[0]),
                      interpolation=cv2.INTER_NEAREST)

def _pad_w(img, target_w):
    h, w = img.shape[:2]
    if w >= target_w:
        return img
    pad = np.zeros((h, target_w - w, 3), np.uint8)
    return np.hstack([img, pad])

def _pad_h(img, target_w):
    h, w = img.shape[:2]
    if w == target_w:
        return img
    if w < target_w:
        return _pad_w(img, target_w)
    return cv2.resize(img, (target_w, int(h * target_w / w)))

# ══════════════════════════════════════════════════════════ per-frame analysis
def analyze_frame(frame, pose_model, pipe, ff_det, smoother, cfg, bar_len, m_frac, K):
    # 1. Pose: T-hook bar keypoints
    det_raw  = pose_bar(frame, pose_model, cfg)
    thook_box = None
    det       = None
    L = R = M = g = None
    marks  = []
    pitches = []

    if det_raw is not None:
        kp_xy, box, bconf, kmin = det_raw
        thook_box = box
        if cfg.get("collinear", True):
            kp_xy = collinear_fix(kp_xy)
        kp_xy = smoother(kp_xy)
        L = (float(kp_xy[0][0]), float(kp_xy[0][1]))
        R = (float(kp_xy[1][0]), float(kp_xy[1][1]))
        M = (float(kp_xy[2][0]), float(kp_xy[2][1]))
        g = v1.bar_geometry(L, M, R, K, bar_len, m_frac)
        det = (L, R, M, box, bconf, kmin)

    # 2. Full-frame cable (05_18 style) — suppress T-hook box
    full_mask, motion_mask, flooded = ff_det.detect(frame, thook_box)

    # 3. Inside cable (Vision Analyzer pipeline)
    in_mask = inside_cable_mask(frame, pipe, cfg)

    # 4. Cable touches on bar (from inside mask)
    touches = cable_touches(in_mask, L, R, cfg) if L is not None else []
    if L is not None:
        marks, pitches = v1.analyze_cable(touches, L, R, g, bar_len)

    # 5. Relative measurement (full-frame moving cable vs bar)
    rel = cable_relative(full_mask, motion_mask, L, M, R, g, cfg)

    return det, full_mask, motion_mask, flooded, in_mask, touches, g, marks, pitches, rel

# ══════════════════════════════════════════════════════════ run modes
def run_video(video, name, cfg, bar_len, m_frac, K0):
    cap     = cv2.VideoCapture(video)
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    ok, frame = cap.read()
    if not ok:
        print("could not read", video); return
    h, w = frame.shape[:2]
    K    = v1.fit_intrinsics(K0, w, h)

    pose_model = load_pose(cfg)
    pipe       = load_cable_pipeline(cfg)
    ff_det     = FullFrameDetector(cfg)
    smoother   = Smoother(cfg["pose"].get("ema_alpha", 1.0))

    os.makedirs(OUT_DIR, exist_ok=True)
    snaps    = os.path.join(OUT_DIR, "%s_panels" % name)
    os.makedirs(snaps, exist_ok=True)
    every    = max(1, int(cfg["video"].get("every", 1)))
    cap_max  = int(cfg["video"].get("max_frames", 0))
    snap_ev  = int(cfg["video"].get("snapshot_every", 30))
    fps      = cfg["video"].get("fps", 30)

    vw  = None
    csv = open(os.path.join(OUT_DIR, "%s_approach.csv" % name), "w")
    csv.write("frame,detected,pose_conf,bar_angle_deg,mm_per_px,"
              "n_touches,pitch_mm,"
              "along_bar_px,along_bar_mm,above_bar_px,above_bar_mm,"
              "n_moving_px\n")

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fidx = -1;  processed = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fidx += 1
        if fidx % every:
            continue
        (det, full_mask, motion_mask, flooded,
         in_mask, touches, g, marks, pitches, rel) = analyze_frame(
            frame, pose_model, pipe, ff_det, smoother, cfg, bar_len, m_frac, K)

        canvas = render_frame(
            frame, full_mask, motion_mask,
            det, in_mask, touches, g, marks, pitches,
            rel, cfg, bar_len, name, fidx, nframes, flooded)

        if vw is None:
            oh, ow = canvas.shape[:2]
            vw = cv2.VideoWriter(
                os.path.join(OUT_DIR, "%s_approach.mp4" % name),
                cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
        vw.write(canvas)

        plin = v1._linear_pitch(marks)
        csv.write("%d,%d,%.3f,%s,%s,%d,%s,%s,%s,%s,%s,%d\n" % (
            fidx,
            1 if det else 0,
            det[4] if det else 0.0,
            "%.2f" % g["in_plane_deg"] if g else "",
            "%.4f" % g["mm_per_px"] if g else "",
            len(touches),
            " ".join("%.1f" % p for p in plin),
            "%.1f" % rel["along_bar_px"] if rel["along_bar_px"] is not None else "",
            "%.1f" % rel["along_bar_mm"] if rel["along_bar_mm"] is not None else "",
            "%.1f" % rel["above_bar_px"] if rel["above_bar_px"] is not None else "",
            "%.1f" % rel["above_bar_mm"] if rel["above_bar_mm"] is not None else "",
            rel["n_moving_px"]))

        if processed % snap_ev == 0:
            cv2.imwrite(os.path.join(snaps, "%05d.png" % fidx), canvas)
        processed += 1
        if cap_max and processed >= cap_max:
            break

    cap.release()
    if vw:
        vw.release()
    csv.close()
    print("  video -> %s_approach.mp4  (%d frames)" % (name, processed))
    print("  csv   -> %s_approach.csv" % name)


def run_single(video, name, cfg, bar_len, m_frac, K0, fidx):
    frame, nframes = v1.load_frame(video, fidx)
    if frame is None:
        print("could not read frame"); return
    h, w = frame.shape[:2]
    K    = v1.fit_intrinsics(K0, w, h)

    pose_model = load_pose(cfg)
    pipe       = load_cable_pipeline(cfg)
    ff_det     = FullFrameDetector(cfg)
    smoother   = Smoother(1.0)

    (det, full_mask, motion_mask, flooded,
     in_mask, touches, g, marks, pitches, rel) = analyze_frame(
        frame, pose_model, pipe, ff_det, smoother, cfg, bar_len, m_frac, K)

    canvas = render_frame(
        frame, full_mask, motion_mask,
        det, in_mask, touches, g, marks, pitches,
        rel, cfg, bar_len, name, fidx, nframes, flooded)

    os.makedirs(OUT_DIR, exist_ok=True)
    stem = "%s_f%05d_approach" % (name, fidx)
    cv2.imwrite(os.path.join(OUT_DIR, stem + ".png"), canvas)
    print("  saved", os.path.join(OUT_DIR, stem + ".png"))
    print("  along-bar : %s" % (
        "%.1fmm" % rel["along_bar_mm"] if rel["along_bar_mm"] is not None
        else ("%.1fpx" % rel["along_bar_px"] if rel["along_bar_px"] is not None
              else "no moving cable")))
    print("  above-bar : %s" % (
        "%.1fmm" % rel["above_bar_mm"] if rel["above_bar_mm"] is not None
        else ("%.1fpx" % rel["above_bar_px"] if rel["above_bar_px"] is not None
              else "no moving cable")))


def run_interactive(video, name, cfg, bar_len, m_frac, K0, start_fidx=0):
    frame0, nframes = v1.load_frame(video, 0)
    nframes = nframes or 1
    if frame0 is None:
        print("cannot open", video); return
    h, w = frame0.shape[:2]
    K    = v1.fit_intrinsics(K0, w, h)

    pose_model = load_pose(cfg)
    pipe       = load_cable_pipeline(cfg)
    ff_det     = FullFrameDetector(cfg)
    smoother   = Smoother(cfg["pose"].get("ema_alpha", 1.0))

    win = "cable_approach_analyzer  %s" % name
    try:
        cv2.namedWindow(win)
    except cv2.error as e:
        print("no display (", e, ") - running single frame instead")
        run_single(video, name, cfg, bar_len, m_frac, K0, start_fidx); return

    mh   = cfg.get("display", {}).get("interactive_max_h", 720)
    mw   = cfg.get("display", {}).get("interactive_max_w", 1400)
    fps  = cfg["video"].get("fps", 30)
    pdly = max(1, int(1000.0 / fps))
    every= max(1, int(cfg["video"].get("every", 1)))
    playing = True
    fidx    = start_fidx
    os.makedirs(OUT_DIR, exist_ok=True)
    print("  SPACE play/pause  n/b step  p save  q quit")

    while True:
        frame, _ = v1.load_frame(video, fidx)
        if frame is None:
            break
        (det, full_mask, motion_mask, flooded,
         in_mask, touches, g, marks, pitches, rel) = analyze_frame(
            frame, pose_model, pipe, ff_det, smoother, cfg, bar_len, m_frac, K)

        canvas = render_frame(
            frame, full_mask, motion_mask,
            det, in_mask, touches, g, marks, pitches,
            rel, cfg, bar_len, name, fidx, nframes, flooded)

        cs = min(1.0, mh / canvas.shape[0], mw / canvas.shape[1])
        shown = cv2.resize(canvas, None, fx=cs, fy=cs) if cs < 1 else canvas
        tag   = "PLAYING" if playing else "PAUSED"
        cv2.putText(shown, "%s  f%d/%d   SPACE  n/b  p  q" % (tag, fidx, nframes),
                    (8, 18), FONT, 0.5,
                    (0, 255, 120) if playing else (0, 200, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, shown)

        k = cv2.waitKey(pdly if playing else 0) & 0xFF
        if   k == ord("q"):                          break
        elif k == ord(" "):                          playing = not playing
        elif k in (ord("n"), ord(".")):
            playing = False;  fidx = min(nframes-1, fidx+every)
        elif k in (ord("b"), ord(",")):
            playing = False;  fidx = max(0, fidx-every)
        elif k == ord("p"):
            p = os.path.join(OUT_DIR, "%s_f%05d_approach.png" % (name, fidx))
            cv2.imwrite(p, canvas);  print("saved", p)
        elif playing:
            fidx += every
            if fidx >= nframes - 1:
                fidx    = nframes - 1
                playing = False

    cv2.destroyAllWindows()

# ══════════════════════════════════════════════════════════ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input",       nargs="?", help="recording name e.g. 20260427_152214")
    ap.add_argument("--frame",     type=int,  default=None)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--bar-length-mm", type=float, default=None)
    ap.add_argument("--config",    default=CFG_PATH)
    args = ap.parse_args()

    cfg     = load_config(args.config)
    name    = args.input or cfg["video"]["default_recording"]
    bar_len = args.bar_length_mm or cfg["bar_length_mm"]
    m_frac  = cfg.get("m_pos_frac", 0.5)
    K0      = cfg["intrinsics"]
    video   = v1.find_rgb(name)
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
            print("  --interactive needs a display - running whole clip instead.")
        run_video(video, name, cfg, bar_len, m_frac, K0)


if __name__ == "__main__":
    main()
