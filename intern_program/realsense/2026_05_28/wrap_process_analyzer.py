"""Wrap-PROCESS analyzer (28 May).

Goal — go beyond just counting wraps (v7). Try MANY signals at once
and inspect the *process* of the cable wrapping around the T-hook bar.
The reference clip is `20260427_152214/rgb.mp4` (successful warp, 2
wraps); other clips may fail or differ — the analyzer is designed to
run on the whole batch and surface those differences.

For every frame we build TWO views of the cropped T-hook
("front/back" and "side") and run EIGHT methods in parallel:

  1. HSV-red       — colour mask (v7 inheritance)
  2. LAB-red       — colour mask in LAB a*-channel
  3. MOG2 bg-sub   — Gaussian mixture motion mask
  4. KNN  bg-sub   — k-NN motion mask
  5. gray frame-diff — |gray_t − gray_{t-1}| motion
  6. Farneback optical-flow — direction + magnitude near the bar
  7. Canny edges   — high-contrast cable edges
  8. Zhang-Suen skeleton of the red mask — 1-px cable spine

Every method produces (a) an overlay mask and (b) a numeric feature.
The combined feature vector is written to CSV per frame; a side-by-
-side video panel shows every method in one place; a final summary
PNG plots all signals over time.

Output for one input video `XXX/rgb.mp4`:
  outputs/XXX_wrap_process.mp4    # multi-panel video
  outputs/XXX_wrap_process.csv    # per-frame features
  outputs/XXX_wrap_process.png    # final summary plot

Usage (conda env: intern_muroranIT_py312):
  python wrap_process_analyzer.py                       # batch all videos
  python wrap_process_analyzer.py 20260427_152214        # one folder name
  python wrap_process_analyzer.py /path/to/rgb.mp4 --zoom 4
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
_HERE     = os.path.dirname(os.path.abspath(__file__))
_INTERN   = os.path.dirname(os.path.dirname(_HERE))
_V7_DIR   = os.path.join(os.path.dirname(_HERE), "2026_05_27")
ANALYZER  = os.path.join(_INTERN, "vision_analyzer", "2026_05_26")
LIB_FILE  = os.path.join(_V7_DIR, "analyzer_pipeline_lib.py")
CFG_PATH  = os.path.join(_HERE, "analyzer_config.json")
VID_ROOT  = os.path.join(_INTERN, "videos", "realsense", "recordings")
YOLO_PATH = os.path.join(_INTERN, "models", "drone_t_hook.pt")
OUT_DIR   = os.path.join(_HERE, "outputs")

THOOK_NAME = "muroranIT_t-hook"
DRONE_NAME = "crazyfile-drone"
IMG_EXTS   = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

PLAUS_MAX  = 2
BOX_EXPIRE = 7


# ============================================================= analyzer lib
def _load_lib():
    if not os.path.exists(LIB_FILE):
        if ANALYZER not in sys.path:
            sys.path.insert(0, ANALYZER)
        from export_mixin import _EXPORT_LIB
        header = ('"""Auto-generated from analyzer export_mixin._EXPORT_LIB."""\n'
                  'import os\nimport json\nimport cv2\nimport numpy as np\n')
        with open(LIB_FILE, "w") as f:
            f.write(header + _EXPORT_LIB.replace("THIS_LIB.py",
                                                 os.path.basename(LIB_FILE)))
    spec = importlib.util.spec_from_file_location("analyzer_pipeline_lib",
                                                  LIB_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================= colour masks
def hsv_red_mask(bgr, cfg):
    P = cfg.get("params", {})
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h1l, h1h = int(P.get("H1_low", 0)),   int(P.get("H1_high", 14))
    h2l, h2h = int(P.get("H2_low", 158)), int(P.get("H2_high", 180))
    smin = int(P.get("S_min", 50));   smax = int(P.get("S_max", 255))
    vmin = int(P.get("V_min", 30));   vmax = int(P.get("V_max", 255))
    m1 = cv2.inRange(hsv, (h1l, smin, vmin), (h1h, smax, vmax))
    m2 = cv2.inRange(hsv, (h2l, smin, vmin), (h2h, smax, vmax))
    main = cv2.bitwise_or(m1, m2)
    hi1 = cv2.inRange(hsv, (h1l, 120, 20), (h1h, 255, 255))
    hi2 = cv2.inRange(hsv, (h2l, 120, 20), (h2h, 255, 255))
    return cv2.bitwise_or(main, cv2.bitwise_or(hi1, hi2))


def lab_red_mask(bgr, cfg):
    aug = cfg.get("cable_lab_aug", {})
    if not aug.get("enabled"):
        return np.zeros(bgr.shape[:2], np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    main = cv2.inRange(lab,
        (aug.get("L_min", 0),  aug.get("A_min", 140), aug.get("B_min", 90)),
        (aug.get("L_max", 255), aug.get("A_max", 255), aug.get("B_max", 170)))
    dark = cv2.inRange(lab,
        (aug.get("dark_L_min", 5),   aug.get("dark_A_min", 135),
         aug.get("dark_B_min", 85)),
        (aug.get("dark_L_max", 110), aug.get("dark_A_max", 255),
         aug.get("dark_B_max", 175)))
    hisat = cv2.inRange(lab,
        (aug.get("hisat_L_min", 0),  aug.get("hisat_A_min", 150),
         aug.get("hisat_B_min", 80)),
        (aug.get("hisat_L_max", 255), aug.get("hisat_A_max", 255),
         aug.get("hisat_B_max", 180)))
    veryred = cv2.inRange(lab,
        (0, aug.get("vr_A_min", 145), 0),
        (255, 255, 255))
    return cv2.bitwise_or(cv2.bitwise_or(main, dark),
                          cv2.bitwise_or(hisat, veryred))


def drop_small(mask, min_area):
    if min_area <= 0 or mask is None:
        return mask
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lbl == i] = 255
    return keep


def red_mask_union(crop, pipe, cfg):
    m_pipe = pipe.final_mask(crop, key="rgb_mask")
    if m_pipe is None or m_pipe.ndim != 2:
        m_pipe = np.zeros(crop.shape[:2], np.uint8)
    m = cv2.bitwise_or(m_pipe, hsv_red_mask(crop, cfg))
    m = cv2.bitwise_or(m, lab_red_mask(crop, cfg))
    return drop_small(m, int(cfg.get("params", {}).get("Min_area", 0)))


# ============================================================= YOLO
class HookFinder:
    def __init__(self, model_path, conf, ema_alpha=0.4,
                 expire_misses=BOX_EXPIRE):
        self.model = None; self.names = {}; self.conf = conf
        self.alpha = ema_alpha; self.expire_misses = expire_misses
        self.last_thook = None; self.last_drone = None
        self.ema_thook = None;  self.miss_count = 0
        try:
            from ultralytics import YOLO
            if os.path.exists(model_path):
                self.model = YOLO(model_path); self.names = self.model.names
                print("YOLO:", model_path, "classes:", self.names)
            else:
                print("YOLO missing:", model_path)
        except Exception as e:
            print("ultralytics unavailable:", e)

    def _ema(self, box):
        if box is None: return self.ema_thook
        b = np.array(box, np.float32)
        self.ema_thook = b if self.ema_thook is None else (
            self.alpha * b + (1 - self.alpha) * self.ema_thook)
        return self.ema_thook

    def reset(self):
        self.last_thook = self.last_drone = self.ema_thook = None
        self.miss_count = 0

    def boxes(self, bgr):
        if self.model is None: return None, None
        try:
            res = self.model(bgr, verbose=False, conf=self.conf)[0]
        except Exception as e:
            print("yolo err:", e); self.miss_count += 1
            return self._out(), self.last_drone
        th, dr = None, None
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            nm = self.names.get(int(b.cls[0]), "")
            if nm == THOOK_NAME and th is None: th = (x1, y1, x2, y2)
            if nm == DRONE_NAME and dr is None: dr = (x1, y1, x2, y2)
        if th is not None:
            self.last_thook = th; self.miss_count = 0; self._ema(th)
        else:
            self.miss_count += 1
            if self.miss_count >= self.expire_misses:
                self.last_thook = self.ema_thook = None
        if dr is not None: self.last_drone = dr
        return self._out(), dr or self.last_drone

    def _out(self):
        if self.last_thook is None: return None
        if self.ema_thook is None: return self.last_thook
        return tuple(int(round(v)) for v in self.ema_thook)


def expand_box(box, scale, pad, shape):
    x1, y1, x2, y2 = box
    h, w = shape[:2]
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
    return (int(max(0, cx - bw * 0.5 - pad)),
            int(max(0, cy - bh * 0.5 - pad)),
            int(min(w, cx + bw * 0.5 + pad)),
            int(min(h, cy + bh * 0.5 + pad)))


# ============================================================= bar detection (v7 port)
def _bar_hough(crop, search_frac=0.40):
    H, W = crop.shape[:2]
    upper = crop[:max(20, int(H * search_frac))]
    gray = cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 60, 150)
    min_len = max(30, W // 8)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360,
                            threshold=max(40, min_len),
                            minLineLength=min_len, maxLineGap=20)
    if lines is None: return None
    best = None
    for ln in lines:
        x1, y1, x2, y2 = ln[0]
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        while ang > 90:  ang -= 180
        while ang < -90: ang += 180
        if abs(ang) > 35: continue
        length = math.hypot(x2 - x1, y2 - y1)
        y_mid = (y1 + y2) / 2.0; x_mid = (x1 + x2) / 2.0
        score = length - 0.5 * y_mid
        if best is None or score > best[0]:
            best = (score, length, ang, y_mid, x_mid)
    if best is None: return None
    _, length, ang, y_mid, x_mid = best
    bar_w = int(length); bar_h = max(15, W // 30)
    return {"cx": float(x_mid), "cy": float(y_mid), "angle": float(ang),
            "bbox": (max(0, int(x_mid - bar_w * 0.5)),
                     max(0, int(y_mid - bar_h * 0.5)),
                     bar_w, bar_h),
            "source": "hough"}


def _bar_white_green(crop, search_frac=0.50):
    H, W = crop.shape[:2]
    upper = crop[:max(20, int(H * search_frac))]
    hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
    chosen, lbl_keep = None, None
    for v_min, s_max, g_smin, g_vmin in ((110, 80, 50, 50),
                                          (90,  90, 40, 40),
                                          (70, 100, 30, 30)):
        white = cv2.inRange(hsv, (0, 0, v_min), (180, s_max, 255))
        green = cv2.inRange(hsv, (35, g_smin, g_vmin), (85, 255, 255))
        hook = cv2.bitwise_or(white, green)
        kx = max(15, W // 20)
        bar_mask = cv2.morphologyEx(hook, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
        bar_mask = cv2.dilate(bar_mask,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(bar_mask, 8)
        candidates = []
        for i in range(1, n):
            x, y, w, h, a = (st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP],
                             st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT],
                             st[i, cv2.CC_STAT_AREA])
            if w >= max(20, W // 12) and w >= h * 1.2 and a >= 50:
                candidates.append((y, i, x, y, w, h, a))
        candidates.sort()
        if candidates:
            chosen, lbl_keep = candidates[0], lbl
            break
    if chosen is None: return None
    idx = chosen[1]; bar_x, bar_y, bar_w, bar_h = chosen[2:6]
    comp = (lbl_keep == idx).astype(np.uint8) * 255
    pts = cv2.findNonZero(comp)
    if pts is None or len(pts) < 10:
        cx = bar_x + bar_w * 0.5; cy = bar_y + bar_h * 0.5; angle = 0.0
    else:
        [vx, vy, _, _] = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
        angle = math.degrees(math.atan2(vy[0], vx[0]))
        while angle > 90:  angle -= 180
        while angle < -90: angle += 180
        if abs(angle) > 35: angle = 0.0
        M = cv2.moments(comp)
        if M["m00"] > 0:
            cx = M["m10"] / M["m00"]; cy = M["m01"] / M["m00"]
        else:
            cx = bar_x + bar_w * 0.5; cy = bar_y + bar_h * 0.5
    return {"cx": float(cx), "cy": float(cy), "angle": float(angle),
            "bbox": (int(bar_x), int(bar_y), int(bar_w), int(bar_h)),
            "source": "white+green"}


def detect_bar(crop):
    return _bar_hough(crop) or _bar_white_green(crop)


# ============================================================= rotation
def rotate_with_mask(crop, mask, bar):
    H, W = crop.shape[:2]
    cx, cy, angle = bar["cx"], bar["cy"], bar["angle"]
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot_crop = cv2.warpAffine(crop, M, (W, H),
                              flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT)
    rot_mask = cv2.warpAffine(mask, M, (W, H),
                              flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rot_crop, rot_mask, int(round(cy))


def make_side_view(rot_crop, rot_mask):
    """Side view = rotate the front-view 90° clockwise so the bar
    runs vertically. Same scene, different perspective for visual
    inspection of how wraps stack along the bar."""
    side_crop = cv2.rotate(rot_crop, cv2.ROTATE_90_CLOCKWISE)
    side_mask = cv2.rotate(rot_mask, cv2.ROTATE_90_CLOCKWISE)
    return side_crop, side_mask


# ============================================================= morphology
def connect_and_slim(mask, bar_w):
    close_kx = max(3, int(round(bar_w / 25.0)))
    if close_kx % 2 == 0: close_kx += 1
    erode_ky = max(1, int(round(bar_w / 80.0)))
    out = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (close_kx, 1)))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    if erode_ky >= 1:
        out = cv2.erode(out,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, erode_ky * 2 + 1)))
    return out


def reject_drone_wires(mask, bar_y, bar_h, bar_w,
                       min_aspect=1.8, min_w_frac=0.12,
                       max_extend_up_factor=2.5):
    H, W = mask.shape
    bar_top = bar_y - bar_h // 2
    ext_limit_above = bar_top - int(max_extend_up_factor * bar_h)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        x = int(st[i, cv2.CC_STAT_LEFT]);  y = int(st[i, cv2.CC_STAT_TOP])
        w = int(st[i, cv2.CC_STAT_WIDTH]); h = int(st[i, cv2.CC_STAT_HEIGHT])
        if w < max(8, int(min_w_frac * bar_w)): continue
        if h < 1 or (w / float(h)) < min_aspect: continue
        if y < ext_limit_above: continue
        keep[lbl == i] = 255
    return keep


# ============================================================= wrap counting (v7 port, slimmed)
def count_wraps(rot_mask, bar_y, bar_h, bar_w):
    half_h = max(20, int(bar_h * 1.2))
    H, W = rot_mask.shape
    y_lo = max(0, bar_y - half_h); y_hi = min(H, bar_y + half_h)
    band = rot_mask.copy(); band[:y_lo] = 0; band[y_hi:] = 0
    filt = reject_drone_wires(band, bar_y, bar_h, bar_w)

    # horizontal-line scan
    margin = 0.10
    x_lo = int(W * margin); x_hi = int(W * (1.0 - margin))
    bw = max(1, x_hi - x_lo); thr = max(4, int(0.06 * bw))
    bar = filt[y_lo:y_hi, x_lo:x_hi]; bh = bar.shape[0]
    active = (bar > 0).sum(axis=1) >= thr
    runs = []; start = None; last_end = None; blanks = 0
    for y in range(bh):
        if active[y]:
            if start is None: start = y
            last_end = y; blanks = 0
        else:
            if start is not None:
                blanks += 1
                if blanks > 4:
                    runs.append((start, last_end)); start = None
    if start is not None: runs.append((start, last_end))
    runs = [r for r in runs if (r[1] - r[0] + 1) >= 1]
    centres = [int((s + e) / 2) for s, e in runs]
    pitch = float(np.median([centres[i] - centres[i-1]
                             for i in range(1, len(centres))])) if len(centres) >= 2 else 0.0

    # topology holes (centred)
    inv = (filt == 0).astype(np.uint8) * 255
    n, lbl, st, cen = cv2.connectedComponentsWithStats(inv, 8)
    border = set(lbl[0,:].tolist() + lbl[-1,:].tolist()
                  + lbl[:,0].tolist() + lbl[:,-1].tolist())
    min_area = max(20, int(0.0006 * H * W))
    cx_lo, cx_hi = 0.10 * W, 0.90 * W
    cy_lo, cy_hi = 0.10 * H, 0.90 * H
    holes = 0
    for i in range(1, n):
        if i in border: continue
        if int(st[i, cv2.CC_STAT_AREA]) < min_area: continue
        cxi, cyi = cen[i]
        if not (cx_lo <= cxi <= cx_hi and cy_lo <= cyi <= cy_hi): continue
        holes += 1

    wraps_lines = min(len(centres), PLAUS_MAX)
    wraps_topo  = min(holes, PLAUS_MAX)
    return {"consensus": int(max(wraps_lines, wraps_topo)),
            "wraps_lines": int(wraps_lines), "wraps_topo": int(wraps_topo),
            "lines": int(len(centres)), "pitch_px": pitch,
            "centres": centres, "band": (y_lo, y_hi),
            "filt_mask": filt}


# ============================================================= multi-method extras
class MotionStack:
    """Holds the per-video state for MOG2, KNN, gray-diff, optical-flow.

    State has to be reset per video because the background-subtractor
    learns the scene incrementally."""
    def __init__(self):
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=24, detectShadows=False)
        self.knn  = cv2.createBackgroundSubtractorKNN(
            history=300, dist2Threshold=400.0, detectShadows=False)
        self.prev_gray = None
        self.flow_prev = None

    def reset(self):
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=24, detectShadows=False)
        self.knn  = cv2.createBackgroundSubtractorKNN(
            history=300, dist2Threshold=400.0, detectShadows=False)
        self.prev_gray = None
        self.flow_prev = None


def mog2_mask(stack, bgr):
    raw = stack.mog2.apply(bgr)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)[1]


def knn_mask(stack, bgr):
    raw = stack.knn.apply(bgr)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)[1]


def gray_diff_mask(stack, bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    if stack.prev_gray is None or stack.prev_gray.shape != g.shape:
        stack.prev_gray = g
        return np.zeros_like(g)
    d = cv2.absdiff(g, stack.prev_gray)
    stack.prev_gray = g
    _, m = cv2.threshold(d, 18, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return m


def farneback_flow(stack, bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if stack.flow_prev is None or stack.flow_prev.shape != g.shape:
        stack.flow_prev = g
        return None
    flow = cv2.calcOpticalFlowFarneback(stack.flow_prev, g, None,
        pyr_scale=0.5, levels=2, winsize=15,
        iterations=2, poly_n=5, poly_sigma=1.1, flags=0)
    stack.flow_prev = g
    return flow


def flow_overlay(bgr, flow, step=14, scale=3.0):
    out = bgr.copy()
    if flow is None: return out, 0.0
    H, W = flow.shape[:2]
    mag = np.linalg.norm(flow, axis=2)
    mean_mag = float(mag[mag > 0.5].mean()) if (mag > 0.5).any() else 0.0
    for y in range(step // 2, H, step):
        for x in range(step // 2, W, step):
            fx, fy = flow[y, x]
            if math.hypot(fx, fy) < 0.6: continue
            x2 = int(x + fx * scale); y2 = int(y + fy * scale)
            cv2.arrowedLine(out, (x, y), (x2, y2), (0, 255, 255), 1,
                            tipLength=0.35)
    return out, mean_mag


def canny_mask(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    return cv2.Canny(g, 60, 150)


def skeleton_mask(binary):
    """Zhang-Suen via repeated morphological thinning (cv2 ximgproc may
    not be present in 4.x conda builds, so we use a stable open-loop)."""
    img = binary.copy()
    skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(200):
        eroded = cv2.erode(img, elem)
        opened = cv2.dilate(eroded, elem)
        temp = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return skel


def cable_angle_deg(red_mask, bar_y, bar_h):
    """Median orientation of red pixels in the bar band (degrees).
    For a horizontal wrap → near 0°. For a drone-wire crossing → ≠ 0°."""
    H, W = red_mask.shape
    half = max(20, int(bar_h * 1.5))
    band = red_mask[max(0, bar_y - half):min(H, bar_y + half)]
    if cv2.countNonZero(band) < 30: return None
    pts = cv2.findNonZero(band)
    if pts is None or len(pts) < 30: return None
    [vx, vy, _, _] = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
    ang = math.degrees(math.atan2(vy[0], vx[0]))
    while ang > 90:  ang -= 180
    while ang < -90: ang += 180
    return float(ang)


# ============================================================= low-pass smoother
class LowPass:
    def __init__(self, median_n=7, ema_alpha=0.4):
        self.q = deque(maxlen=median_n); self.alpha = ema_alpha; self.ema = None
    def push(self, v):
        self.q.append(v)
        med = float(np.median(list(self.q)))
        self.ema = med if self.ema is None else (
            self.alpha * med + (1 - self.alpha) * self.ema)
        return int(round(self.ema))


# ============================================================= drawing helpers
def _letterbox(img, w, h, bg=(0, 0, 0)):
    if img is None or img.size == 0:
        return np.full((h, w, 3), bg, np.uint8)
    if img.ndim == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    inter = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    canvas = np.full((h, w, 3), bg, np.uint8)
    resized = cv2.resize(img, (nw, nh), interpolation=inter)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas[oy:oy+nh, ox:ox+nw] = resized
    return canvas


def _label(panel, txt, fg=(255, 255, 255)):
    cv2.putText(panel, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(panel, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, fg, 1, cv2.LINE_AA)
    return panel


def _color_mask_overlay(crop, mask, color):
    out = crop.copy()
    if mask is None or mask.size == 0: return out
    if mask.shape != crop.shape[:2]:
        mask = cv2.resize(mask, (crop.shape[1], crop.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    sel = mask > 0
    if sel.any():
        out[sel] = (0.40 * out[sel] + 0.60 * np.array(color)).astype(np.uint8)
    return out


def build_panel_grid(panels, cell_w, cell_h, cols):
    rows = int(math.ceil(len(panels) / cols))
    grid = np.zeros((rows * cell_h, cols * cell_w, 3), np.uint8)
    for i, p in enumerate(panels):
        r, c = divmod(i, cols)
        grid[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w] = \
            _letterbox(p, cell_w, cell_h)
    return grid


# ============================================================= per-frame pipeline
def analyze_frame(frame, finder, pipe, cfg, zoom, stack, history_state):
    """Run every method, return a dict of artefacts + metrics."""
    blank = {"th_box": None, "dr_box": None,
             "front_crop": None, "front_mask_red": None, "bar": None,
             "wraps": None, "metrics": dict(red_area=0, motion_area=0,
                                            mog2_area=0, knn_area=0,
                                            gray_diff_area=0,
                                            flow_mag=0.0, edge_density=0.0,
                                            cable_angle_deg=float("nan"),
                                            wraps_consensus=0)}
    th_box, dr_box = finder.boxes(frame)
    blank["th_box"] = th_box; blank["dr_box"] = dr_box
    if th_box is None:
        # still try motion globally for context
        stack.mog2.apply(frame); stack.knn.apply(frame)
        return blank

    scale = float(cfg.get("params", {}).get("YOLO_Box_Scale", 100)) / 100.0
    pad = int(cfg.get("params", {}).get("YOLO_Box_Pad", 0))
    x1, y1, x2, y2 = expand_box(th_box, scale, pad, frame.shape)
    raw = frame[y1:y2, x1:x2]
    if raw.size == 0: return blank
    ch, cw = raw.shape[:2]
    crop = cv2.resize(raw, (int(cw * zoom), int(ch * zoom)),
                      interpolation=cv2.INTER_CUBIC)

    red_mask = red_mask_union(crop, pipe, cfg)
    m_mog2   = mog2_mask(stack, crop)
    m_knn    = knn_mask(stack, crop)
    m_diff   = gray_diff_mask(stack, crop)
    flow     = farneback_flow(stack, crop)
    edges    = canny_mask(crop)
    skel     = skeleton_mask(red_mask)

    bar = detect_bar(crop)
    if bar is None:
        # bar not found: still compute global metrics
        return {**blank,
                "front_crop": crop, "front_mask_red": red_mask,
                "th_box": th_box, "dr_box": dr_box,
                "metrics": dict(
                    red_area=int(cv2.countNonZero(red_mask)),
                    motion_area=int(cv2.countNonZero(
                        cv2.bitwise_or(m_mog2, m_diff))),
                    mog2_area=int(cv2.countNonZero(m_mog2)),
                    knn_area=int(cv2.countNonZero(m_knn)),
                    gray_diff_area=int(cv2.countNonZero(m_diff)),
                    flow_mag=float(np.linalg.norm(
                        flow, axis=2).mean()) if flow is not None else 0.0,
                    edge_density=float(cv2.countNonZero(edges))
                                     / max(1, edges.size),
                    cable_angle_deg=float("nan"),
                    wraps_consensus=0),
                "extras": {"mog2": m_mog2, "knn": m_knn, "diff": m_diff,
                           "flow": flow, "edges": edges, "skel": skel}}

    rot_crop, rot_red, bar_y_rot = rotate_with_mask(crop, red_mask, bar)
    rot_red = connect_and_slim(rot_red, bar["bbox"][2])
    wraps = count_wraps(rot_red, bar_y_rot, bar["bbox"][3], bar["bbox"][2])

    # Side view: rotate the front-view 90° CW
    side_crop, side_red = make_side_view(rot_crop, rot_red)

    # Wrap a few "side" overlays too for visual ref
    side_filt = cv2.rotate(wraps["filt_mask"], cv2.ROTATE_90_CLOCKWISE)

    ang = cable_angle_deg(rot_red, bar_y_rot, bar["bbox"][3])

    metrics = dict(
        red_area=int(cv2.countNonZero(rot_red)),
        motion_area=int(cv2.countNonZero(cv2.bitwise_or(m_mog2, m_diff))),
        mog2_area=int(cv2.countNonZero(m_mog2)),
        knn_area=int(cv2.countNonZero(m_knn)),
        gray_diff_area=int(cv2.countNonZero(m_diff)),
        flow_mag=float(np.linalg.norm(flow, axis=2).mean())
                  if flow is not None else 0.0,
        edge_density=float(cv2.countNonZero(edges)) / max(1, edges.size),
        cable_angle_deg=float(ang) if ang is not None else float("nan"),
        wraps_consensus=int(wraps["consensus"]))

    return {"th_box": th_box, "dr_box": dr_box,
            "front_crop": rot_crop, "front_mask_red": rot_red,
            "side_crop": side_crop, "side_mask_red": side_red,
            "side_filt_mask": side_filt,
            "bar": bar, "bar_y_rot": bar_y_rot,
            "wraps": wraps, "metrics": metrics,
            "extras": {"mog2": m_mog2, "knn": m_knn, "diff": m_diff,
                       "flow": flow, "edges": edges, "skel": skel,
                       "raw_crop": crop, "raw_red": red_mask}}


# ============================================================= composite panel
def render_composite(frame, info, smoothed, frame_idx, fps):
    H, W = frame.shape[:2]

    # ----- left column: original + YOLO boxes
    left = frame.copy()
    if info["th_box"] is not None:
        x1, y1, x2, y2 = info["th_box"]
        cv2.rectangle(left, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(left, "T-hook", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)
    if info["dr_box"] is not None:
        x1, y1, x2, y2 = info["dr_box"]
        cv2.rectangle(left, (x1, y1), (x2, y2), (255, 160, 0), 1)
        cv2.putText(left, "drone", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 1)
    _label(left, "RAW + YOLO")

    # if T-hook not found, fall back to blank-method panels (so the
    # output frame keeps a CONSTANT size).
    if info.get("front_crop") is None:
        blank = np.zeros((H, W, 3), np.uint8)
        _label(blank, "T-hook not found")
        info = {**info, "front_crop": blank, "front_mask_red": None,
                 "side_crop": blank, "side_mask_red": None,
                 "side_filt_mask": None, "wraps": None,
                 "bar": None, "bar_y_rot": None,
                 "extras": {"mog2": None, "knn": None, "diff": None,
                            "flow": None, "edges": None, "skel": None,
                            "raw_crop": blank, "raw_red": None}}

    # ----- front view panels (row 1) --------------------------------
    cw = W // 2; ch = H // 2
    extras = info.get("extras") or {}
    crop = info["front_crop"]; red = info["front_mask_red"]
    bar = info.get("bar"); bar_y = info.get("bar_y_rot")
    wraps = info.get("wraps")

    # 1a) Front view + red mask + wrap markers
    p1 = crop.copy()
    if red is not None:
        if red.any():
            p1[red > 0] = (0.45 * p1[red > 0]
                            + 0.55 * np.array([0, 200, 200])).astype(np.uint8)
        if wraps is not None and wraps["filt_mask"].any():
            p1[wraps["filt_mask"] > 0] = (
                0.20 * p1[wraps["filt_mask"] > 0]
              + 0.80 * np.array([0, 255, 255])).astype(np.uint8)
        if bar_y is not None:
            cv2.line(p1, (0, bar_y), (p1.shape[1] - 1, bar_y),
                     (0, 0, 255), 1)
        if wraps is not None:
            y0, y1 = wraps["band"]
            cv2.rectangle(p1, (0, y0), (p1.shape[1] - 1, y1),
                          (200, 200, 0), 2)
            for cy in wraps.get("centres", []):
                yy = y0 + int(cy)
                cv2.line(p1, (0, yy), (p1.shape[1] - 1, yy),
                         (0, 165, 255), 1)
    _label(p1, "1. FRONT  HSV+LAB red  wraps=%d  smoothed=%d"
                  % ((wraps["consensus"] if wraps else 0), smoothed))

    def _cnt(m):
        return 0 if m is None else int(cv2.countNonZero(m))

    # 1b) MOG2 motion
    p2 = _color_mask_overlay(extras.get("raw_crop", crop),
                              extras.get("mog2"), (0, 255, 0))
    _label(p2, "2. MOG2 bg-sub  area=%d" % _cnt(extras.get("mog2")))

    # 1c) KNN motion
    p3 = _color_mask_overlay(extras.get("raw_crop", crop),
                              extras.get("knn"), (180, 255, 0))
    _label(p3, "3. KNN  bg-sub  area=%d" % _cnt(extras.get("knn")))

    # 1d) Gray frame-diff
    p4 = _color_mask_overlay(extras.get("raw_crop", crop),
                              extras.get("diff"), (255, 0, 255))
    _label(p4, "4. gray frame-diff  area=%d" % _cnt(extras.get("diff")))

    # ----- row 2 -----------------------------------------------------
    # 2a) Side view + red mask + wrap markers
    side = info.get("side_crop"); side_red = info.get("side_mask_red")
    side_filt = info.get("side_filt_mask")
    p5 = side.copy() if side is not None else np.zeros_like(p1)
    if side_red is not None and side_red.any():
        p5[side_red > 0] = (0.45 * p5[side_red > 0]
                              + 0.55 * np.array([0, 200, 200])).astype(np.uint8)
    if side_filt is not None and side_filt.any():
        p5[side_filt > 0] = (0.20 * p5[side_filt > 0]
                              + 0.80 * np.array([0, 255, 255])).astype(np.uint8)
    _label(p5, "5. SIDE view  (front rotated 90 CW)")

    # 2b) Optical flow arrows
    flow = extras.get("flow"); raw = extras.get("raw_crop", crop)
    p6, mean_flow = flow_overlay(raw, flow)
    _label(p6, "6. optical-flow  |v|=%.2f" % mean_flow)

    # 2c) Canny edges
    edges = extras.get("edges")
    p7 = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR) if edges is not None \
         else np.zeros_like(raw)
    _label(p7, "7. Canny edges")

    # 2d) Skeleton of red mask
    skel = extras.get("skel")
    p8 = raw.copy()
    if skel is not None and skel.any():
        if skel.shape != p8.shape[:2]:
            skel = cv2.resize(skel, (p8.shape[1], p8.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        p8[skel > 0] = (0, 255, 255)
    _label(p8, "8. red skeleton (Zhang-Suen)")

    grid = build_panel_grid([p1, p2, p3, p4, p5, p6, p7, p8],
                            cw, ch, cols=4)
    right_h, right_w = grid.shape[:2]
    left_resized = _letterbox(left, right_w // 2, right_h)
    upper = np.hstack([left_resized, grid[:, :right_w // 2 * 2]])

    # bottom strip
    m = info["metrics"]
    strip = np.zeros((96, upper.shape[1], 3), np.uint8)
    t = max(0, frame_idx) / max(1.0, fps)
    cv2.putText(strip,
        "t=%6.2fs  frame=%d  wraps=%d  smoothed=%d  red_area=%d  motion=%d  flow=%.2f  edges=%.3f  ang=%s"
        % (t, frame_idx, m["wraps_consensus"], smoothed,
           m["red_area"], m["motion_area"], m["flow_mag"],
           m["edge_density"],
           "nan" if math.isnan(m["cable_angle_deg"]) else "%+.1f" % m["cable_angle_deg"]),
        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    if bar is not None:
        cv2.putText(strip,
            "bar  cy=%.0f  angle=%+.1f deg  src=%s"
            % (bar["cy"], bar["angle"], bar.get("source", "?")),
            (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (180, 220, 255), 1)
    cv2.putText(strip,
        "methods: 1 HSV+LAB | 2 MOG2 | 3 KNN | 4 gray-diff "
        "| 5 SIDE rotated | 6 optical-flow | 7 Canny | 8 skeleton",
        (8, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 0), 1)

    return np.vstack([upper, strip]), True


# ============================================================= video driver
def process_video(in_path, finder, pipe, cfg, zoom, out_mp4, out_csv):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        print("  ! cannot open", in_path); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    csv_f = open(out_csv, "w", newline=""); csv_w = csv.writer(csv_f)
    csv_w.writerow([
        "frame", "time_s", "wraps_smoothed", "wraps_consensus",
        "red_area", "motion_area", "mog2_area", "knn_area",
        "gray_diff_area", "flow_mag", "edge_density",
        "cable_angle_deg",
        "bar_y", "bar_angle_deg", "bar_w", "bar_h", "bar_src",
        "thook_box"])
    lp = LowPass()
    stack = MotionStack()
    finder.reset()
    fi, t0 = 0, time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        info = analyze_frame(fr, finder, pipe, cfg, zoom, stack, None)
        smoothed = lp.push(info["metrics"]["wraps_consensus"])
        panel, _ = render_composite(fr, info, smoothed, fi, fps)
        if writer is None:
            ph, pw = panel.shape[:2]
            writer = cv2.VideoWriter(out_mp4,
                cv2.VideoWriter_fourcc(*"mp4v"), fps, (pw, ph), True)
        writer.write(panel)
        m = info["metrics"]; bar = info.get("bar")
        csv_w.writerow([
            fi, round(fi / fps, 3), smoothed, m["wraps_consensus"],
            m["red_area"], m["motion_area"], m["mog2_area"], m["knn_area"],
            m["gray_diff_area"], round(m["flow_mag"], 4),
            round(m["edge_density"], 5),
            "" if math.isnan(m["cable_angle_deg"])
                else round(m["cable_angle_deg"], 2),
            info.get("bar_y_rot") or "",
            round(bar["angle"], 2) if bar else "",
            bar["bbox"][2] if bar else "",
            bar["bbox"][3] if bar else "",
            bar.get("source", "") if bar else "",
            ("%d,%d,%d,%d" % info["th_box"]) if info["th_box"] else ""])
        fi += 1
    cap.release()
    if writer: writer.release()
    csv_f.close()
    dt = time.time() - t0
    print("  %s -> %s  (%d frames, %.1fs, %.1f fps)"
          % (os.path.basename(in_path), out_mp4, fi, dt,
             fi / max(1e-3, dt)))
    return out_csv


def render_summary_plot(csv_path, png_path, video_name):
    """Final summary plot — every method's signal in one figure.
    Optional: matplotlib is only used at end; if it isn't installed we
    skip silently."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("  matplotlib unavailable -> skip summary plot:", e)
        return
    import csv as _csv
    cols = {"frame": [], "time_s": [], "wraps_smoothed": [],
            "wraps_consensus": [], "red_area": [], "motion_area": [],
            "mog2_area": [], "knn_area": [], "gray_diff_area": [],
            "flow_mag": [], "edge_density": [], "cable_angle_deg": []}
    with open(csv_path) as f:
        rd = _csv.DictReader(f)
        for r in rd:
            for k in cols:
                v = r.get(k, "")
                try: cols[k].append(float(v) if v != "" else float("nan"))
                except ValueError: cols[k].append(float("nan"))
    if not cols["frame"]:
        print("  empty csv -> skip plot"); return
    t = np.array(cols["time_s"])
    fig, axes = plt.subplots(5, 1, figsize=(11, 11), sharex=True)
    fig.suptitle("Wrap-process signals — %s" % video_name, fontsize=13)
    axes[0].plot(t, cols["wraps_consensus"], "tab:blue", lw=0.9,
                  label="wraps consensus")
    axes[0].plot(t, cols["wraps_smoothed"], "tab:orange", lw=1.6,
                  label="wraps smoothed (median+EMA)")
    axes[0].set_ylabel("wraps"); axes[0].legend(loc="upper left"); axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, cols["red_area"], "tab:red", label="red area (HSV+LAB)")
    axes[1].set_ylabel("red px"); axes[1].legend(loc="upper left"); axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, cols["mog2_area"], "tab:green", lw=0.8, label="MOG2")
    axes[2].plot(t, cols["knn_area"],  "tab:olive", lw=0.8, label="KNN")
    axes[2].plot(t, cols["gray_diff_area"], "tab:purple", lw=0.8,
                  label="gray frame-diff")
    axes[2].set_ylabel("motion px"); axes[2].legend(loc="upper left"); axes[2].grid(True, alpha=0.3)

    axes[3].plot(t, cols["flow_mag"], "tab:cyan", lw=0.9,
                  label="optical-flow |v|")
    axes[3].plot(t, cols["edge_density"], "tab:gray", lw=0.9,
                  label="Canny edge density")
    axes[3].set_ylabel("flow / edges"); axes[3].legend(loc="upper left"); axes[3].grid(True, alpha=0.3)

    axes[4].plot(t, cols["cable_angle_deg"], "tab:brown", lw=0.9,
                  label="cable angle in band (deg, 0=horizontal)")
    axes[4].set_ylabel("angle deg"); axes[4].set_xlabel("time [s]")
    axes[4].legend(loc="upper left"); axes[4].grid(True, alpha=0.3)

    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(png_path, dpi=120); plt.close(fig)
    print("  summary plot ->", png_path)


# ============================================================= CLI
def resolve_input(arg):
    if arg is None: return None
    if os.path.isfile(arg) and os.path.splitext(arg)[1].lower() == ".mp4":
        return arg
    # treat as a recording folder name e.g. 20260427_152214
    cand = os.path.join(VID_ROOT, arg, "rgb.mp4")
    if os.path.isfile(cand): return cand
    if os.path.isdir(arg):
        cand2 = os.path.join(arg, "rgb.mp4")
        if os.path.isfile(cand2): return cand2
    return arg  # let caller report error


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?",
        help="rgb.mp4 path, recording folder name, or omit for batch")
    ap.add_argument("--config", default=CFG_PATH)
    ap.add_argument("--zoom",   type=float, default=4.0)
    ap.add_argument("--out",    default=None)
    ap.add_argument("--csv",    default=None)
    args = ap.parse_args()

    lib = _load_lib()
    pipe = lib.load_pipeline(args.config)
    with open(args.config) as f: cfg = json.load(f)
    print("wrap_process_analyzer loaded; config:", args.config)
    print(" zoom=%.1f  YOLO conf=%s  LAB-aug=%s"
          % (args.zoom, cfg.get("params", {}).get("YOLO_Conf"),
             cfg.get("cable_lab_aug", {}).get("enabled")))

    finder = HookFinder(
        YOLO_PATH,
        max(0.01, cfg.get("params", {}).get("YOLO_Conf", 30) / 100.0))

    os.makedirs(OUT_DIR, exist_ok=True)

    if args.input is None:
        default_name = cfg.get("wrap_process", {}).get("default_video",
                                                       "20260427_152214")
        videos = []
        default_path = os.path.join(VID_ROOT, default_name, "rgb.mp4")
        if os.path.isfile(default_path): videos.append(default_path)
        for v in sorted(glob.glob(os.path.join(VID_ROOT, "*", "rgb.mp4"))):
            if v not in videos: videos.append(v)
        # also batch from 2026_05_20 recordings
        for v in sorted(glob.glob(os.path.join(_INTERN, "realsense",
                                                "2026_05_20", "recordings",
                                                "*", "rgb.mp4"))):
            if v not in videos: videos.append(v)
        if not videos:
            print("no videos found in", VID_ROOT); return
        print("processing %d video(s) -> %s" % (len(videos), OUT_DIR))
        for v in videos:
            name = os.path.basename(os.path.dirname(v))
            mp4 = os.path.join(OUT_DIR, f"{name}_wrap_process.mp4")
            csvp = os.path.join(OUT_DIR, f"{name}_wrap_process.csv")
            png  = os.path.join(OUT_DIR, f"{name}_wrap_process.png")
            print(" -", name)
            process_video(v, finder, pipe, cfg, args.zoom, mp4, csvp)
            render_summary_plot(csvp, png, name)
        return

    path = resolve_input(args.input)
    if not os.path.isfile(path):
        print("cannot find:", args.input); return
    name = os.path.basename(os.path.dirname(path)) or \
           os.path.splitext(os.path.basename(path))[0]
    mp4 = args.out or os.path.join(OUT_DIR, f"{name}_wrap_process.mp4")
    csvp = args.csv or os.path.join(OUT_DIR, f"{name}_wrap_process.csv")
    png = os.path.join(OUT_DIR, f"{name}_wrap_process.png")
    print(" -", name)
    process_video(path, finder, pipe, cfg, args.zoom, mp4, csvp)
    render_summary_plot(csvp, png, name)


if __name__ == "__main__":
    main()
