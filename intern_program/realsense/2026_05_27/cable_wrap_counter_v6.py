"""Red cable wrap counter v6 — Canny+Hough bar + white+green fallback.

What's new vs v5 (each from the user's latest feedback):

  1. The T-hook is WHITE AND GREEN (not just white).  v5 fit only on
     white-bar pixels, so when the cable lay across the bar the
     remaining white was a sparse fragment and the bar angle came
     out wrong.

     v6 bar detection works in two stages:
       PRIMARY:  Canny edges on the upper 40 % of the YOLO crop,
                 HoughLinesP, keep lines within ±35° of horizontal,
                 pick the longest line closest to the TOP of the
                 crop.  Colour-agnostic, robust to cable occlusion.
       FALLBACK: white + green horizontal opening (when Hough finds
                 no long line — usually a far/small T-hook).

  2. Cable detection LOOSENED so faint cable on top of the bar still
     gets into the mask:
         HSV  H1 0-14, H2 158-180,  S >= 50 (was 70),  V >= 30 (was 40)
       + LAB main  A>=140, B 90-170     (excludes white)
       + LAB dark  L 5-110, A>=135, B 85-175
       + LAB hi-S  A>=150, B 80-180     (any saturated red even dark)

  3. Bar Y is taken from the HOUGH LINE's midpoint, not the white
     component centroid -- the Hough line is the actual bar's
     ground truth, so rotation is anchored on the right pixels.

Everything else (adaptive morph, auto-erode, band-restricted line
counter, topology cross-check, low-pass) carries over from v5.

Usage (unchanged):
    python cable_wrap_counter_v6.py photo.png
    python cable_wrap_counter_v6.py rgb.mp4 --zoom 4
    python run_v6_batch.py
"""
import argparse
import csv
import glob
import importlib.util
import json
import math
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

# ---------------------------------------------------------------- paths
_HERE       = os.path.dirname(os.path.abspath(__file__))
_INTERN     = os.path.dirname(os.path.dirname(_HERE))
ANALYZER    = os.path.join(_INTERN, "vision_analyzer", "2026_05_26")
LIB_FILE    = os.path.join(_HERE, "analyzer_pipeline_lib.py")
DEFAULT_CFG = os.path.join(_HERE, "analyzer_config_v6.json")
DEFAULT_VID = os.path.join(_INTERN, "videos", "realsense", "recordings")
YOLO_PATH   = os.path.join(_INTERN, "models", "drone_t_hook.pt")
THOOK_NAME  = "muroranIT_t-hook"
DRONE_NAME  = "crazyfile-drone"
IMG_EXTS    = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

PLAUS_MAX = 2


# ============================================================= export lib
def _ensure_export_lib():
    if not os.path.exists(LIB_FILE):
        if ANALYZER not in sys.path:
            sys.path.insert(0, ANALYZER)
        from export_mixin import _EXPORT_LIB
        header = ('"""Auto-generated from analyzer export_mixin._EXPORT_LIB."""\n'
                  'import os\nimport json\nimport cv2\nimport numpy as np\n')
        with open(LIB_FILE, "w") as f:
            f.write(header + _EXPORT_LIB.replace(
                "THIS_LIB.py", os.path.basename(LIB_FILE)))
        print("auto-generated:", LIB_FILE)
    spec = importlib.util.spec_from_file_location(
        "analyzer_pipeline_lib", LIB_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================= mask
def lab_aug_mask(bgr, cfg):
    """Three LAB rules UNIONed: main red, dark red, hi-saturation red."""
    aug = cfg.get("cable_lab_aug", {}) or {}
    if not aug.get("enabled"): return None
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    main = cv2.inRange(
        lab,
        (aug.get("L_min",   0), aug.get("A_min", 140), aug.get("B_min", 90)),
        (aug.get("L_max", 255), aug.get("A_max", 255), aug.get("B_max", 170)))
    dark = cv2.inRange(
        lab,
        (aug.get("dark_L_min",   5), aug.get("dark_A_min", 135),
         aug.get("dark_B_min",  85)),
        (aug.get("dark_L_max", 110), aug.get("dark_A_max", 255),
         aug.get("dark_B_max", 175)))
    hisat = cv2.inRange(
        lab,
        (aug.get("hisat_L_min",   0), aug.get("hisat_A_min", 150),
         aug.get("hisat_B_min",  80)),
        (aug.get("hisat_L_max", 255), aug.get("hisat_A_max", 255),
         aug.get("hisat_B_max", 180)))
    return cv2.bitwise_or(cv2.bitwise_or(main, dark), hisat)


def drop_small(mask, min_area):
    if min_area <= 0 or mask is None: return mask
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lbl == i] = 255
    return keep


def cable_mask_for(crop, pipe, cfg):
    m1 = pipe.final_mask(crop, key="rgb_mask")
    if m1 is None or m1.ndim != 2:
        m1 = np.zeros(crop.shape[:2], np.uint8)
    m2 = lab_aug_mask(crop, cfg)
    m  = m1 if m2 is None else cv2.bitwise_or(m1, m2)
    return drop_small(m, int(cfg.get("params", {}).get("Min_area", 0)))


# ============================================================= YOLO + EMA
class HookFinder:
    def __init__(self, model_path, conf, ema_alpha=0.4):
        self.model = None
        self.names = {}
        self.conf  = conf
        self.alpha = ema_alpha
        self.last_thook = None
        self.last_drone = None
        self.ema_thook  = None
        try:
            from ultralytics import YOLO
            if os.path.exists(model_path):
                self.model = YOLO(model_path)
                self.names = self.model.names
                print("YOLO loaded:", model_path, self.names)
            else:
                print("YOLO model missing:", model_path)
        except Exception as e:
            print("ultralytics unavailable:", e)

    def _update_ema(self, box):
        if box is None: return self.ema_thook
        b = np.array(box, dtype=np.float32)
        if self.ema_thook is None: self.ema_thook = b
        else:
            a = self.alpha
            self.ema_thook = a * b + (1.0 - a) * self.ema_thook
        return self.ema_thook

    def boxes(self, bgr):
        if self.model is None: return None, None
        try:
            res = self.model(bgr, verbose=False, conf=self.conf)[0]
        except Exception as e:
            print("yolo err:", e)
            return self._box_out(), self.last_drone
        th, dr = None, None
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            nm = self.names.get(int(b.cls[0]), "")
            if nm == THOOK_NAME and th is None: th = (x1, y1, x2, y2)
            if nm == DRONE_NAME and dr is None: dr = (x1, y1, x2, y2)
        if th is not None: self.last_thook = th
        if dr is not None: self.last_drone = dr
        self._update_ema(th or self.last_thook)
        return self._box_out(), dr or self.last_drone

    def _box_out(self):
        if self.ema_thook is None: return self.last_thook
        return tuple(int(round(v)) for v in self.ema_thook)


def expand_box(box, scale, pad, frame_shape):
    x1, y1, x2, y2 = box
    h, w = frame_shape[:2]
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
    return (int(max(0, cx - bw * 0.5 - pad)),
            int(max(0, cy - bh * 0.5 - pad)),
            int(min(w, cx + bw * 0.5 + pad)),
            int(min(h, cy + bh * 0.5 + pad)))


# ============================================================= bar (v6)
def _bar_via_hough(crop, search_frac=0.40):
    """PRIMARY bar detector.  Canny edges on the upper part of the
    YOLO crop, HoughLinesP, return the LONGEST line within ±35° of
    horizontal that sits as high as possible.  None if no line
    qualifies."""
    H, W = crop.shape[:2]
    upper_h = max(20, int(H * search_frac))
    upper = crop[:upper_h]
    gray  = cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY)
    gray  = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 60, 150)
    min_len = max(30, W // 8)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360,
                            threshold=max(40, min_len),
                            minLineLength=min_len,
                            maxLineGap=20)
    if lines is None: return None
    best = None     # (score, length, angle, y_mid, x_mid)
    for ln in lines:
        x1, y1, x2, y2 = ln[0]
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        while ang > 90:  ang -= 180
        while ang < -90: ang += 180
        if abs(ang) > 35: continue
        length = math.hypot(x2 - x1, y2 - y1)
        y_mid  = (y1 + y2) / 2.0
        x_mid  = (x1 + x2) / 2.0
        # Prefer LONG lines that are NEAR THE TOP of the upper crop
        # (the bar sits at the very top; the legs of the tripod are
        # lower and shorter).
        score = length - 0.5 * y_mid
        if best is None or score > best[0]:
            best = (score, length, ang, y_mid, x_mid)
    if best is None: return None
    _, length, ang, y_mid, x_mid = best
    # Approx bar width/height from the qualifying line + neighbourhood.
    # We use the line length as the bar width and a default height = max(15, W//30).
    bar_w = int(length)
    bar_h = max(15, W // 30)
    bar_x = int(x_mid - bar_w * 0.5)
    bar_y = int(y_mid - bar_h * 0.5)
    return {
        "cx":    float(x_mid),
        "cy":    float(y_mid),
        "angle": float(ang),
        "bbox":  (max(0, bar_x), max(0, bar_y), bar_w, bar_h),
        "source": "hough",
    }


def _bar_via_white_green(crop, search_frac=0.50):
    """FALLBACK bar detector.  White+green horizontal opening; takes
    the topmost wide component and fits with cv2.fitLine."""
    H, W = crop.shape[:2]
    upper_h = max(20, int(H * search_frac))
    upper = crop[:upper_h]
    hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
    chosen = None
    lbl_keep = None
    for v_min, s_max, g_smin, g_vmin in ((110, 80, 50, 50),
                                          (90,  90, 40, 40),
                                          (70, 100, 30, 30)):
        white = cv2.inRange(hsv, (0, 0, v_min), (180, s_max, 255))
        green = cv2.inRange(hsv, (35, g_smin, g_vmin), (85, 255, 255))
        hook = cv2.bitwise_or(white, green)
        kx = max(15, W // 20)
        horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1))
        bar_mask = cv2.morphologyEx(hook, cv2.MORPH_OPEN, horiz)
        bar_mask = cv2.dilate(bar_mask,
                              cv2.getStructuringElement(cv2.MORPH_RECT,
                                                        (1, 3)))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(bar_mask, 8)
        candidates = []
        min_w = max(20, W // 12)
        for i in range(1, n):
            x, y, w, h, a = (st[i, cv2.CC_STAT_LEFT],
                             st[i, cv2.CC_STAT_TOP],
                             st[i, cv2.CC_STAT_WIDTH],
                             st[i, cv2.CC_STAT_HEIGHT],
                             st[i, cv2.CC_STAT_AREA])
            if w >= min_w and w >= h * 1.2 and a >= 50:
                candidates.append((y, i, x, y, w, h, a))
        candidates.sort()
        if candidates:
            chosen = candidates[0]
            lbl_keep = lbl
            break
    if chosen is None: return None
    idx = chosen[1]
    bar_x, bar_y, bar_w, bar_h = chosen[2:6]
    comp = (lbl_keep == idx).astype(np.uint8) * 255
    pts = cv2.findNonZero(comp)
    if pts is None or len(pts) < 10:
        cx = bar_x + bar_w * 0.5
        cy = bar_y + bar_h * 0.5
        angle = 0.0
    else:
        [vx, vy, x0, y0] = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
        angle = math.degrees(math.atan2(vy[0], vx[0]))
        while angle > 90:  angle -= 180
        while angle < -90: angle += 180
        if abs(angle) > 35: angle = 0.0   # implausible
        M = cv2.moments(comp)
        if M["m00"] > 0:
            cx = M["m10"] / M["m00"]; cy = M["m01"] / M["m00"]
        else:
            cx = bar_x + bar_w * 0.5; cy = bar_y + bar_h * 0.5
    return {
        "cx":    float(cx),
        "cy":    float(cy),
        "angle": float(angle),
        "bbox":  (int(bar_x), int(bar_y), int(bar_w), int(bar_h)),
        "source": "white+green",
    }


def detect_white_bar(crop):
    """Hough-edge primary, white+green fallback."""
    bar = _bar_via_hough(crop)
    if bar is None:
        bar = _bar_via_white_green(crop)
    return bar


# ============================================================= rotate
def rotate_to_horizontal(crop, mask, bar):
    H, W = crop.shape[:2]
    cx, cy, angle = bar["cx"], bar["cy"], bar["angle"]
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot_crop = cv2.warpAffine(crop, M, (W, H),
                              flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT)
    rot_mask = cv2.warpAffine(mask, M, (W, H),
                              flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0)
    return rot_crop, rot_mask, M, int(round(cy))


# ============================================================= morph
def connect_and_slim(mask, bar_w):
    close_kx = max(3, int(round(bar_w / 25.0)))
    if close_kx % 2 == 0: close_kx += 1
    erode_ky = max(1, int(round(bar_w / 80.0)))
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kx, 1))
    out = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kh)
    kv_close = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kv_close)
    if erode_ky >= 1:
        kv_erode = cv2.getStructuringElement(cv2.MORPH_RECT,
                                             (1, erode_ky * 2 + 1))
        out = cv2.erode(out, kv_erode)
    return out


# ============================================================= counter
def m_top_lines_in_band(mask, by, half_h, margin_frac=0.10,
                        row_red_frac=0.06, gap_merge=4, min_run=1):
    h, w = mask.shape
    y_lo = max(0, by - half_h)
    y_hi = min(h, by + half_h)
    x_lo = int(w * margin_frac)
    x_hi = int(w * (1.0 - margin_frac))
    bar_w = max(1, x_hi - x_lo)
    thr = max(4, int(row_red_frac * bar_w))

    bar = mask[y_lo:y_hi, x_lo:x_hi]
    bh = bar.shape[0]
    row_red = (bar > 0).sum(axis=1)
    active  = row_red >= thr

    runs = []
    start = None; last_end = None; blanks = 0
    for y in range(bh):
        if active[y]:
            if start is None: start = y
            last_end = y; blanks = 0
        else:
            if start is not None:
                blanks += 1
                if blanks > gap_merge:
                    runs.append((start, last_end)); start = None
    if start is not None:
        runs.append((start, last_end))
    runs = [r for r in runs if (r[1] - r[0] + 1) >= min_run]

    centres = [int((s + e) / 2) for (s, e) in runs]
    pitch = 0.0; pitches_all = []
    if len(centres) >= 2:
        pitches_all = [centres[k] - centres[k - 1]
                       for k in range(1, len(centres))]
        pitch = float(np.median(pitches_all))

    return {
        "lines":      int(len(centres)),
        "pitch_px":   pitch,
        "pitches":    pitches_all,
        "centres":    centres,
        "band_y0_y1": (y_lo, y_hi),
    }


def m_topo_holes_centred(mask):
    inv = (mask == 0).astype(np.uint8) * 255
    n, lbl, st, cen = cv2.connectedComponentsWithStats(inv, 8)
    H, W = inv.shape
    border = set()
    border.update(lbl[0, :].tolist())
    border.update(lbl[-1, :].tolist())
    border.update(lbl[:, 0].tolist())
    border.update(lbl[:, -1].tolist())
    min_area = max(20, int(0.0006 * H * W))
    cx_lo, cx_hi = 0.10 * W, 0.90 * W
    cy_lo, cy_hi = 0.10 * H, 0.90 * H
    holes = 0
    for i in range(1, n):
        if i in border: continue
        if int(st[i, cv2.CC_STAT_AREA]) < min_area: continue
        cxi, cyi = cen[i]
        if not (cx_lo <= cxi <= cx_hi and cy_lo <= cyi <= cy_hi):
            continue
        holes += 1
    return holes


def count_wraps_v6(rot_mask, bar_y_in_rot, bar_h):
    half_h = max(20, int(bar_h * 1.2))
    H, W = rot_mask.shape
    y_lo = max(0, bar_y_in_rot - half_h)
    y_hi = min(H, bar_y_in_rot + half_h)
    band_mask = rot_mask.copy()
    band_mask[:y_lo] = 0
    band_mask[y_hi:] = 0
    lines = m_top_lines_in_band(band_mask, bar_y_in_rot, half_h)
    holes = m_topo_holes_centred(band_mask)
    wraps_lines = min(lines["lines"], PLAUS_MAX)
    wraps_topo  = min(holes,            PLAUS_MAX)
    consensus   = max(wraps_lines, wraps_topo)
    return {
        "consensus":     int(consensus),
        "wraps_lines":   int(wraps_lines),
        "wraps_topo":    int(wraps_topo),
        "lines":         int(lines["lines"]),
        "pitch_px":      float(lines["pitch_px"]),
        "pitches":       lines["pitches"],
        "centres":       lines["centres"],
        "band_y0":       int(lines["band_y0_y1"][0]),
        "band_y1":       int(lines["band_y0_y1"][1]),
        "bar_y":         int(bar_y_in_rot),
    }


# ============================================================= low-pass
class LowPass:
    def __init__(self, median_n=7, ema_alpha=0.4):
        self.q = deque(maxlen=median_n)
        self.alpha = ema_alpha
        self.ema = None
    def push(self, v):
        self.q.append(v)
        med = float(np.median(list(self.q)))
        if self.ema is None: self.ema = med
        else: self.ema = self.alpha * med + (1.0 - self.alpha) * self.ema
        return int(round(self.ema))


# ============================================================= drawing
def _letterbox(img, w, h, bg=(0, 0, 0)):
    ih, iw = img.shape[:2]
    if iw == 0 or ih == 0:
        return np.full((h, w, 3), bg, np.uint8)
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    inter = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    canvas = np.full((h, w, 3), bg, np.uint8)
    resized = cv2.resize(img, (nw, nh), interpolation=inter)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def annotate(bgr, thook_box, drone_box, rot_crop, rot_mask, bar, stats,
             smoothed):
    H, W = bgr.shape[:2]
    left = bgr.copy()
    if thook_box is not None:
        x1, y1, x2, y2 = thook_box
        cv2.rectangle(left, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(left, "T-hook", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)
    if drone_box is not None:
        x1, y1, x2, y2 = drone_box
        cv2.rectangle(left, (x1, y1), (x2, y2), (255, 160, 0), 1)

    zp = (rot_crop.copy() if rot_crop is not None
          else np.zeros((40, 40, 3), np.uint8))
    if (rot_mask is not None and zp.size > 0 and
            rot_mask.shape == zp.shape[:2] and rot_mask.any()):
        zp[rot_mask > 0] = (0.25 * zp[rot_mask > 0]
                            + 0.75 * np.array([0, 255, 255])).astype(np.uint8)
        if stats.get("bar_y"):
            cv2.line(zp, (0, stats["bar_y"]),
                     (zp.shape[1] - 1, stats["bar_y"]),
                     (0, 0, 255), 1)
        y0, y1 = stats["band_y0"], stats["band_y1"]
        cv2.rectangle(zp, (0, y0), (zp.shape[1] - 1, y1),
                      (200, 200, 0), 2)
        for cy in stats.get("centres", []):
            yy = y0 + int(cy)
            cv2.line(zp, (0, yy), (zp.shape[1] - 1, yy),
                     (0, 165, 255), 1)
        cv2.putText(zp, f"lines={stats['lines']}", (4, y0 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 1)
    zp_fixed = _letterbox(zp, H, H)
    combo = np.hstack([left, zp_fixed])

    strip = np.zeros((78, combo.shape[1], 3), np.uint8)
    t1 = ("WRAPS smoothed: %d   raw: %d   lines: %d   topo: %d   "
          "pitch %.1f px"
          % (smoothed, stats["consensus"],
             stats["lines"], stats["wraps_topo"], stats["pitch_px"]))
    if bar:
        t2 = ("bar  cx=%.0f cy=%.0f angle=%+.1f°  src=%s  bbox=%s"
              % (bar["cx"], bar["cy"], bar["angle"],
                 bar.get("source", "?"), str(bar["bbox"])))
    else:
        t2 = "no bar detected"
    pitches = stats.get("pitches") or []
    if pitches:
        t3 = "pitches between wraps: " + ", ".join(
            "%.0f" % p for p in pitches) + " px"
    else:
        t3 = "v6  Hough-edge bar + white+green fallback + 3-rule LAB + loose HSV"
    cv2.putText(strip, t1, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1)
    cv2.putText(strip, t2, (8, 44), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (180, 220, 255), 1)
    cv2.putText(strip, t3, (8, 66), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (200, 200, 0), 1)
    return np.vstack([combo, strip])


# ============================================================= per frame
def analyze_frame(frame, finder, pipe, cfg, zoom):
    blank_stats = {"consensus": 0, "wraps_lines": 0, "wraps_topo": 0,
                   "lines": 0, "pitch_px": 0.0, "pitches": [],
                   "centres": [], "band_y0": 0, "band_y1": 0, "bar_y": 0}
    th_box, dr_box = finder.boxes(frame)
    if th_box is None:
        return (None, None, None, blank_stats, None, dr_box)

    scale = float(cfg.get("params", {}).get("YOLO_Box_Scale", 100)) / 100.0
    pad   = int(cfg.get("params", {}).get("YOLO_Box_Pad", 0))
    x1, y1, x2, y2 = expand_box(th_box, scale, pad, frame.shape)
    raw = frame[y1:y2, x1:x2]
    if raw.size == 0:
        return (None, None, None, blank_stats, th_box, dr_box)
    ch, cw = raw.shape[:2]
    crop = cv2.resize(raw, (int(cw * zoom), int(ch * zoom)),
                      interpolation=cv2.INTER_CUBIC)
    mask = cable_mask_for(crop, pipe, cfg)

    bar = detect_white_bar(crop)
    if bar is None:
        return (crop, mask, None, blank_stats, th_box, dr_box)

    rot_crop, rot_mask, _, bar_y_rot = rotate_to_horizontal(crop, mask, bar)
    rot_mask = connect_and_slim(rot_mask, bar["bbox"][2])
    stats = count_wraps_v6(rot_mask, bar_y_rot, bar["bbox"][3])
    return rot_crop, rot_mask, bar, stats, th_box, dr_box


def process_image(in_path, pipe, finder, cfg, zoom, out_path):
    img = cv2.imread(in_path)
    if img is None: print("cannot read:", in_path); return
    rot_crop, rot_mask, bar, stats, th_box, dr_box = analyze_frame(
        img, finder, pipe, cfg, zoom)
    panel = annotate(img, th_box, dr_box, rot_crop, rot_mask, bar,
                     stats, stats["consensus"])
    cv2.imwrite(out_path, panel)
    print("\n=== v6 single-image: %s" % os.path.basename(in_path))
    if th_box is None: print("  ! YOLO did not find T-hook"); return
    if bar is None:    print("  ! could not find cross-bar")
    else:              print("  bar    : cy=%.0f angle=%+.2f° src=%s bbox=%s"
                             % (bar["cy"], bar["angle"],
                                bar.get("source", "?"), str(bar["bbox"])))
    print("  wraps  : %d   lines=%d   topo=%d"
          % (stats["consensus"], stats["lines"], stats["wraps_topo"]))
    print("  pitch  : %.1f px  (per-gap: %s)"
          % (stats["pitch_px"],
             ", ".join("%.0f" % p for p in stats.get("pitches", [])) or "-"))
    print("  out    : %s" % out_path)


def process_video(in_path, pipe, finder, cfg, zoom, out_path, csv_path):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        print("  ! cannot open", in_path); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    csv_f, csv_w = None, None
    if csv_path:
        csv_f = open(csv_path, "w", newline="")
        csv_w = csv.writer(csv_f)
        csv_w.writerow(["frame", "wraps_smoothed", "consensus",
                        "lines", "wraps_topo", "pitch_px",
                        "bar_y", "bar_angle_deg", "bar_w", "bar_h",
                        "bar_src", "thook_box"])
    lp = LowPass(median_n=7, ema_alpha=0.4)
    fi, t0 = 0, time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        rot_crop, rot_mask, bar, stats, th_box, dr_box = analyze_frame(
            fr, finder, pipe, cfg, zoom)
        smoothed = lp.push(stats["consensus"])
        panel = annotate(fr, th_box, dr_box, rot_crop, rot_mask, bar,
                         stats, smoothed)
        if writer is None:
            ph, pw = panel.shape[:2]
            writer = cv2.VideoWriter(
                out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                fps, (pw, ph), True)
        writer.write(panel)
        if csv_w:
            csv_w.writerow([
                fi, smoothed, stats["consensus"],
                stats["lines"], stats["wraps_topo"],
                round(stats["pitch_px"], 2),
                stats["bar_y"],
                round(bar["angle"], 2) if bar else "",
                bar["bbox"][2] if bar else "",
                bar["bbox"][3] if bar else "",
                bar.get("source", "") if bar else "",
                ("%d,%d,%d,%d" % th_box) if th_box else "",
            ])
        fi += 1
    cap.release()
    if writer: writer.release()
    if csv_f:  csv_f.close()
    dt = time.time() - t0
    print("  %s -> %s (%d frames, %.1fs, %.1f fps)" % (
        os.path.basename(in_path), out_path, fi, dt,
        fi / max(1e-3, dt)))


# ============================================================= CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?")
    ap.add_argument("--config", default=DEFAULT_CFG)
    ap.add_argument("--zoom",   type=float, default=4.0)
    ap.add_argument("--out",    default=None)
    ap.add_argument("--csv",    default=None)
    args = ap.parse_args()

    if not os.path.exists(args.config):
        for alt in ("analyzer_config_v5.json", "analyzer_config_v4.json",
                    "analyzer_config_v3.json", "analyzer_config_v2.json",
                    "analyzer_config.json"):
            p = os.path.join(_HERE, alt)
            if os.path.exists(p):
                args.config = p
                print("note: v6 config not found, using:", p)
                break

    lib = _ensure_export_lib()
    pipe = lib.load_pipeline(args.config)
    with open(args.config) as f:
        cfg = json.load(f)
    print("v6 loaded; config:", args.config)
    print("  mode:", cfg.get("strings", {}).get("rgb_detect_mode"),
          " | pre:", len(cfg.get("rgb_pre_pipeline", [])),
          " morph:", len(cfg.get("rgb_pipeline", [])),
          " | LAB-aug:", bool(cfg.get("cable_lab_aug", {}).get("enabled")),
          " | YOLO conf:", cfg.get("params", {}).get("YOLO_Conf"))

    finder = HookFinder(
        YOLO_PATH,
        max(0.01, cfg.get("params", {}).get("YOLO_Conf", 30) / 100.0),
        ema_alpha=0.4)

    if args.input is None:
        vids = sorted(glob.glob(os.path.join(DEFAULT_VID, "*", "rgb.mp4"))) + sorted(
            glob.glob(os.path.join(_INTERN, "realsense", "2026_05_20",
                                   "recordings", "*", "rgb.mp4")))
        if not vids: print("no videos"); return
        out_dir = os.path.join(_HERE, "outputs_v6")
        os.makedirs(out_dir, exist_ok=True)
        print("processing %d video(s) -> %s" % (len(vids), out_dir))
        for v in vids:
            nm = os.path.basename(os.path.dirname(v))
            out = args.out or os.path.join(out_dir, f"{nm}_wrap_v6.mp4")
            csv_path = args.csv or os.path.join(out_dir, f"{nm}_wrap_v6.csv")
            process_video(v, pipe, finder, cfg, args.zoom, out, csv_path)
        return

    ext = os.path.splitext(args.input)[1].lower()
    if ext in IMG_EXTS:
        out = args.out or (os.path.splitext(args.input)[0]
                           + "_wrap_v6.png")
        process_image(args.input, pipe, finder, cfg, args.zoom, out)
    else:
        out = args.out or os.path.join(
            os.path.dirname(args.input), "rgb_cable_wrap_v6.mp4")
        csv_path = args.csv or os.path.join(
            os.path.dirname(args.input), "rgb_cable_wrap_v6.csv")
        process_video(args.input, pipe, finder, cfg, args.zoom,
                      out, csv_path)


if __name__ == "__main__":
    main()
