"""Wrap analyzer V10 — 29 May (late-night revision).

Iterates on V9 with the user's feedback (29 May night):

  1. **Skeleton renders on the ROTATED crop** — V9 drew the skeleton
     and cable centreline on the *raw* crop, so the points didn't
     line up with the bar. V10 keeps both in the rotated frame.

  2. **Cable reconnect across the bar.** When the cable wraps the
     bar, half of every wrap is BEHIND the bar from the camera's
     view — so the red mask is split into above-bar and below-bar
     fragments. V10 draws a synthetic 1-px line through the bar at
     every X column where both fragments exist. This:
       • closes the wrap topology so V7's holes counter sees full
         loops,
       • lets the skeleton reach across the bar,
       • makes a proper *along-the-bar pitch* measurement
         (median X-spacing between reconnect columns).

  3. **IR + RGB integration.** Each RealSense recording has an
     `ir.mp4` next to `rgb.mp4`. We open both and use IR to
     CONFIRM the red cable mask: the cable's IR values cluster
     around the dark side of the histogram (cable mask had median
     IR 74 vs background mean 110 on 20260427_152214 frame 900),
     so red ∩ (IR in [30..105]) drops most red-tape false positives
     on the background bars.

  4. **Camera-angle modes** — `bar_orientation: horizontal |
     vertical | auto`. The whole pipeline is the same; for
     `vertical` we transpose the bar's geometry (90° rotate the
     crop before processing) so a "side-only view" video (where
     the bar runs top-to-bottom) is analysed identically.

  5. **GPU best-effort + threaded IO.** YOLO uses CUDA if
     `torch.cuda.is_available()`; otherwise CPU. Frame I/O runs in
     a one-thread reader queue so decode and analysis overlap.

  6. **realtime_camera.py** stub for live use — separate file.

  7. **Stable T-hook box** (carried from the 29-May late patch):
     fast EMA on box centre, running median on width/height.

  8. **State-transition PNGs**, **state machine with warm-up and
     min-dwell** (carried from 29 May).

Outputs per video <NAME>:
    outputs/<NAME>_v10.mp4    composite (constant 2304×1310-ish)
    outputs/<NAME>_v10.csv    per-frame: state, wraps, pitch_px,
                              red_frac, motion_frac, ir_*, etc.
    outputs/<NAME>_v10.png    5-row summary plot
    outputs/<NAME>_v10_states/ one PNG per state transition

Usage (conda env: intern_muroranIT_py312):
  python wrap_analyzer_v10.py                       # batch all rgb.mp4
  python wrap_analyzer_v10.py 20260427_152214        # one folder name
  python wrap_analyzer_v10.py /path/rgb.mp4 --zoom 4
  python wrap_analyzer_v10.py 20260427_152214 --orientation vertical
"""
import argparse
import csv
import glob
import importlib.util
import json
import math
import os
import queue
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

# ---------------------------------------------------------------- paths
_HERE     = os.path.dirname(os.path.abspath(__file__))
_INTERN   = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
_V7_DIR   = os.path.join(_INTERN, "realsense", "2026_05_27")
ANALYZER  = os.path.join(_INTERN, "vision_analyzer", "2026_05_26")
LIB_FILE  = os.path.join(_V7_DIR, "analyzer_pipeline_lib.py")
CFG_PATH  = os.path.join(_HERE, "analyzer_config.json")
VID_ROOT  = os.path.join(_INTERN, "videos", "realsense", "recordings")
YOLO_PATH = os.path.join(_INTERN, "models", "drone_t_hook.pt")
OUT_DIR   = os.path.join(_HERE, "outputs")

THOOK_NAME = "muroranIT_t-hook"
DRONE_NAME = "crazyfile-drone"

PLAUS_MAX  = 2
BOX_EXPIRE = 7


# ============================================================= analyzer lib
def _load_lib():
    spec = importlib.util.spec_from_file_location("analyzer_pipeline_lib",
                                                  LIB_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================= GPU helper
def pick_device(want):
    if want == "cpu": return "cpu"
    try:
        import torch
        if want in ("auto", "cuda") and torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


# ============================================================= masks (carry from V9)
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
        (0, aug.get("vr_A_min", 145), 0), (255, 255, 255))
    return cv2.bitwise_or(cv2.bitwise_or(main, dark),
                          cv2.bitwise_or(hisat, veryred))


def drop_small(mask, min_area):
    if min_area <= 0 or mask is None: return mask
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area: keep[lbl == i] = 255
    return keep


def red_mask_union(crop, pipe, cfg):
    m_pipe = pipe.final_mask(crop, key="rgb_mask")
    if m_pipe is None or m_pipe.ndim != 2:
        m_pipe = np.zeros(crop.shape[:2], np.uint8)
    m = cv2.bitwise_or(m_pipe, hsv_red_mask(crop, cfg))
    m = cv2.bitwise_or(m, lab_red_mask(crop, cfg))
    return drop_small(m, int(cfg.get("params", {}).get("Min_area", 0)))


# ============================================================= IR mask (V10 new)
def ir_to_gray(ir_bgr):
    """IR mp4 frames decode as 3-channel BGR (replicated grayscale).
    Pick channel 0 → single 8-bit image."""
    if ir_bgr is None: return None
    if ir_bgr.ndim == 3: return cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2GRAY)
    return ir_bgr


def ir_cable_mask(ir_gray, cfg):
    """Pixels whose IR value is in the range learned to belong to the
    red cable. From the V10 probe on 20260427_152214 frame 900:
        cable IR pixels: median 74, broad spread
        background IR : mean 110
    So the cable is the DARKER side. Default range [30..105]; tune in
    `analyzer_config.json -> ir_integration`."""
    if ir_gray is None: return None
    ic = cfg.get("ir_integration", {})
    if not ic.get("enabled", True): return None
    lo = int(ic.get("cable_min_value", 30))
    hi = int(ic.get("cable_max_value", 105))
    return cv2.inRange(ir_gray, lo, hi)


def red_confirmed_with_ir(red_mask, ir_mask):
    """red ∩ ir_mask, but if IR is unavailable just return red."""
    if ir_mask is None: return red_mask
    if ir_mask.shape != red_mask.shape:
        ir_mask = cv2.resize(ir_mask, (red_mask.shape[1], red_mask.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
    return cv2.bitwise_and(red_mask, ir_mask)


# ============================================================= YOLO with GPU + stable box
class HookFinder:
    def __init__(self, model_path, conf, device="cpu",
                 ema_alpha_pos=0.35, size_median_n=25,
                 expire_misses=BOX_EXPIRE):
        self.model = None; self.names = {}; self.conf = conf
        self.device = device
        self.alpha_pos = ema_alpha_pos
        self.size_median_n = size_median_n
        self.expire_misses = expire_misses
        self.last_thook = None; self.last_drone = None
        self.ema_centre = None
        self.size_history = deque(maxlen=size_median_n)
        self.miss_count = 0
        try:
            from ultralytics import YOLO
            if os.path.exists(model_path):
                self.model = YOLO(model_path)
                try:
                    self.model.to(device)
                    print(f"YOLO: {model_path} on {device}")
                except Exception as e:
                    print(f"YOLO .to({device}) failed: {e}; staying on cpu")
                    self.device = "cpu"
                self.names = self.model.names
            else:
                print("YOLO model missing:", model_path)
        except Exception as e:
            print("ultralytics unavailable:", e)

    def reset(self):
        self.last_thook = self.last_drone = None
        self.ema_centre = None
        self.size_history = deque(maxlen=self.size_median_n)
        self.miss_count = 0

    def _update(self, box):
        x1, y1, x2, y2 = box
        cx = (x1 + x2) * 0.5; cy = (y1 + y2) * 0.5
        w = float(x2 - x1); h = float(y2 - y1)
        if self.ema_centre is None:
            self.ema_centre = np.array([cx, cy], np.float32)
        else:
            self.ema_centre = (self.alpha_pos * np.array([cx, cy], np.float32)
                                + (1 - self.alpha_pos) * self.ema_centre)
        self.size_history.append((w, h))

    def boxes(self, bgr):
        if self.model is None: return None, None
        try:
            res = self.model(bgr, verbose=False, conf=self.conf,
                              device=self.device)[0]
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
            self.last_thook = th; self.miss_count = 0; self._update(th)
        else:
            self.miss_count += 1
            if self.miss_count >= self.expire_misses:
                self.last_thook = None
                self.ema_centre = None
                self.size_history.clear()
        if dr is not None: self.last_drone = dr
        return self._out(), dr or self.last_drone

    def _out(self):
        if self.last_thook is None: return None
        if self.ema_centre is None or not self.size_history:
            return self.last_thook
        sizes = np.array(self.size_history, dtype=np.float32)
        w = float(np.median(sizes[:, 0])); h = float(np.median(sizes[:, 1]))
        cx, cy = float(self.ema_centre[0]), float(self.ema_centre[1])
        return (int(round(cx - w * 0.5)), int(round(cy - h * 0.5)),
                int(round(cx + w * 0.5)), int(round(cy + h * 0.5)))


def expand_box(box, scale, pad, shape):
    x1, y1, x2, y2 = box
    h, w = shape[:2]
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
    return (int(max(0, cx - bw * 0.5 - pad)),
            int(max(0, cy - bh * 0.5 - pad)),
            int(min(w, cx + bw * 0.5 + pad)),
            int(min(h, cy + bh * 0.5 + pad)))


# ============================================================= bar detection w/ orientation
def detect_bar_horizontal(crop, search_frac=0.40):
    """Find a near-horizontal bar in the upper part of the crop."""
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
        score = length - 0.5 * ((y1 + y2) / 2)
        if best is None or score > best[0]:
            best = (score, length, ang, (y1 + y2) / 2, (x1 + x2) / 2)
    if best is None: return None
    _, length, ang, y_mid, x_mid = best
    bar_w = int(length); bar_h = max(15, W // 30)
    return {"cx": float(x_mid), "cy": float(y_mid), "angle": float(ang),
            "bbox": (max(0, int(x_mid - bar_w * 0.5)),
                     max(0, int(y_mid - bar_h * 0.5)),
                     bar_w, bar_h),
            "source": "hough_h", "orientation": "horizontal"}


def detect_bar_vertical(crop, search_frac=0.40):
    """Find a near-vertical bar in the left portion of the crop —
    for side-view videos where the bar runs top-to-bottom."""
    H, W = crop.shape[:2]
    left = crop[:, :max(20, int(W * search_frac))]
    gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 60, 150)
    min_len = max(30, H // 8)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360,
                            threshold=max(40, min_len),
                            minLineLength=min_len, maxLineGap=20)
    if lines is None: return None
    best = None
    for ln in lines:
        x1, y1, x2, y2 = ln[0]
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        # We want ang near ±90
        d_from_90 = min(abs(ang - 90), abs(ang + 90))
        if d_from_90 > 35: continue
        length = math.hypot(x2 - x1, y2 - y1)
        score = length - 0.5 * ((x1 + x2) / 2)
        if best is None or score > best[0]:
            best = (score, length, ang, (y1 + y2) / 2, (x1 + x2) / 2)
    if best is None: return None
    _, length, ang, y_mid, x_mid = best
    # Equivalent rotation needed = (ang - 90) so that bar becomes horizontal
    rot_ang = ang - 90.0
    while rot_ang > 90:  rot_ang -= 180
    while rot_ang < -90: rot_ang += 180
    bar_w = int(length); bar_h = max(15, H // 30)
    return {"cx": float(x_mid), "cy": float(y_mid),
            "angle": float(rot_ang),
            "bbox": (max(0, int(x_mid - bar_h * 0.5)),
                     max(0, int(y_mid - bar_w * 0.5)),
                     bar_h, bar_w),
            "source": "hough_v", "orientation": "vertical"}


def detect_bar(crop, orientation_hint="auto", horizontal_bias=1.6):
    if orientation_hint == "horizontal":
        return detect_bar_horizontal(crop)
    if orientation_hint == "vertical":
        return detect_bar_vertical(crop)
    # auto: pick best by score, but apply a strong bias toward
    # horizontal — random vertical lines (tripod legs, vertical poles
    # in the workshop) tend to score higher than the real T-hook bar
    # under the wide angle realsense view. We only switch to vertical
    # when its length is >= horizontal_bias × the horizontal candidate.
    h = detect_bar_horizontal(crop); v = detect_bar_vertical(crop)
    if h is None: return v
    if v is None: return h
    h_score = h["bbox"][2]            # bar length (px)
    v_score = v["bbox"][3]            # bar length (px)
    return v if v_score >= h_score * horizontal_bias else h


# ============================================================= rotate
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


# ============================================================= cable reconnect (V10 new)
def reconnect_across_bar(rot_red, bar_y, bar_h, cfg):
    """Close the wrap topology where cable goes BEHIND the bar.

    For every X column where the rotated red mask has cable above AND
    below the bar, draw a 1-px vertical line through the bar at that X.

    Returns:
        recon_mask      — rot_red with the synthetic lines added
        wrap_x_columns  — sorted list of X positions where reconnection
                          happened (these are the wrap centres along the
                          bar's length)
        pitch_along_bar — median X spacing between *cluster centres* of
                          wrap_x_columns. Real wrap pitch in zoomed-px.
    """
    rc = cfg.get("cable_reconnect", {})
    if not rc.get("enabled", True):
        return rot_red, [], 0.0
    H, W = rot_red.shape
    bar_top = max(0, bar_y - bar_h // 2)
    bar_bot = min(H, bar_y + bar_h // 2)
    above = rot_red[:bar_top]
    below = rot_red[bar_bot:]
    min_px = int(rc.get("min_above_below_px_per_x", 1))
    has_a = (above > 0).sum(axis=0) >= min_px
    has_b = (below > 0).sum(axis=0) >= min_px
    cols = np.flatnonzero(has_a & has_b)
    out = rot_red.copy()
    for x in cols:
        out[bar_top:bar_bot, x] = 255

    # cluster contiguous X-columns into wrap centres
    clusters = []
    if len(cols) > 0:
        run_start = cols[0]; prev = cols[0]
        for x in cols[1:]:
            if x - prev <= 2:
                prev = x
            else:
                clusters.append((run_start + prev) // 2)
                run_start = x; prev = x
        clusters.append((run_start + prev) // 2)

    if len(clusters) >= 2:
        gaps = [clusters[i] - clusters[i-1] for i in range(1, len(clusters))]
        pitch = float(np.median(gaps))
    else:
        pitch = 0.0
    return out, clusters, pitch


# ============================================================= wrap count (V7 carry-over)
def reject_drone_wires(mask, bar_y, bar_h, bar_w,
                       min_aspect=1.8, min_w_frac=0.12,
                       max_extend_up_factor=1.2,
                       drop_edge_touching=True):
    """Keep only wrap-shaped components (wide, flat, on the bar).

    V10 patch (29 May night): tightened. Two changes vs V9 to address
    the user's "cable going up to the drone ends up at the TOP of the
    rotated view and gets detected as a wrap" complaint:

      • `max_extend_up_factor` was 2.5, now 1.2. A component is dropped
        if it extends more than 1.2×bar_h above the bar — i.e. anything
        that reaches significantly upward is the drone-side cable.
      • `drop_edge_touching`: components that touch the TOP or BOTTOM
        edge of the rotated crop are dropped outright. After rotation,
        the cable to the drone always touches the top edge; the T-hook
        base / tripod plate always touches the bottom edge. Wraps sit
        in the interior, so dropping edge-touchers removes both false
        positives in one step.
    """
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
        if drop_edge_touching:
            if y <= 1: continue
            if (y + h) >= H - 1: continue
        keep[lbl == i] = 255
    return keep


def count_wraps(rot_mask, bar_y, bar_h, bar_w, n_clusters_hint=0):
    half_h = max(20, int(bar_h * 1.2))
    H, W = rot_mask.shape
    y_lo = max(0, bar_y - half_h); y_hi = min(H, bar_y + half_h)
    band = rot_mask.copy(); band[:y_lo] = 0; band[y_hi:] = 0
    filt = reject_drone_wires(band, bar_y, bar_h, bar_w)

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

    inv = (filt == 0).astype(np.uint8) * 255
    n, lbl, st, _cen = cv2.connectedComponentsWithStats(inv, 8)
    border = set(lbl[0,:].tolist() + lbl[-1,:].tolist()
                  + lbl[:,0].tolist() + lbl[:,-1].tolist())
    min_area = max(20, int(0.0006 * H * W))
    cx_lo, cx_hi = 0.10 * W, 0.90 * W
    cy_lo, cy_hi = 0.10 * H, 0.90 * H
    holes = 0
    for i in range(1, n):
        if i in border: continue
        if int(st[i, cv2.CC_STAT_AREA]) < min_area: continue
        cxi, cyi = _cen[i]
        if not (cx_lo <= cxi <= cx_hi and cy_lo <= cyi <= cy_hi): continue
        holes += 1

    wraps_lines    = min(len(centres), PLAUS_MAX)
    wraps_topo     = min(holes, PLAUS_MAX)
    wraps_clusters = min(int(n_clusters_hint), PLAUS_MAX)
    # Consensus uses lines + topo only (V7's proven voters). The
    # clusters number is great for measuring PITCH along the bar but
    # is unreliable as a wrap-count voter — cable lying flat along the
    # bar can produce dozens of pseudo-clusters and lift wraps_clusters
    # to PLAUS_MAX every frame, which would lock the state machine in
    # WRAP_HOLD. So we keep clusters in the CSV for diagnostics but do
    # not include it in `max(...)`.
    consensus = int(max(wraps_lines, wraps_topo))
    return {"consensus": consensus,
            "wraps_lines": int(wraps_lines), "wraps_topo": int(wraps_topo),
            "wraps_clusters": int(wraps_clusters),
            "lines": int(len(centres)),
            "centres": centres, "band": (y_lo, y_hi),
            "filt_mask": filt}


# ============================================================= skeleton (carry from V8/V9)
def skeleton_mask(binary):
    img = binary.copy(); skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(200):
        eroded = cv2.erode(img, elem)
        opened = cv2.dilate(eroded, elem)
        skel = cv2.bitwise_or(skel, cv2.subtract(img, opened))
        img = eroded
        if cv2.countNonZero(img) == 0: break
    return skel


# ============================================================= motion stack (V9 carry-over)
class MotionStack:
    def __init__(self): self.reset()
    def reset(self):
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=24, detectShadows=False)
        self.prev_gray = None; self.flow_prev = None


def mog2_mask(stack, bgr):
    m = stack.mog2.apply(bgr)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)[1]


def gray_diff_mask(stack, bgr):
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    if stack.prev_gray is None or stack.prev_gray.shape != g.shape:
        stack.prev_gray = g; return np.zeros_like(g)
    d = cv2.absdiff(g, stack.prev_gray); stack.prev_gray = g
    _, m = cv2.threshold(d, 18, 255, cv2.THRESH_BINARY)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))


def farneback_flow(stack, bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if stack.flow_prev is None or stack.flow_prev.shape != g.shape:
        stack.flow_prev = g; return None
    flow = cv2.calcOpticalFlowFarneback(stack.flow_prev, g, None,
        pyr_scale=0.5, levels=2, winsize=15,
        iterations=2, poly_n=5, poly_sigma=1.1, flags=0)
    stack.flow_prev = g
    return flow


# ============================================================= state machine (V9 carry)
class WrapState:
    def __init__(self, cfg):
        sm = cfg.get("wrap_state", {}).get("state_machine", {})
        self.n_succ        = int(sm.get("wrap_success_n", 2))
        self.approach_red  = int(sm.get("approach_red_area_max", 1500))
        self.approach_mot  = float(sm.get("approach_motion_max_frac", 0.04))
        self.active_mot    = float(sm.get("wrap_active_motion_min_frac", 0.05))
        self.median_n      = int(sm.get("median_n", 11))
        self.q_wraps  = deque(maxlen=self.median_n)
        self.q_motion = deque(maxlen=self.median_n)
        self.q_red    = deque(maxlen=self.median_n)
        self.state          = "IDLE"
        self.success        = False
        self.failed_attempts = 0
        self.last_peak_wraps = 0

    def update(self, wraps, motion_frac, red_area, has_thook):
        if not has_thook:
            self.state = "IDLE"
            return self.state, self.success, self.failed_attempts
        self.q_wraps.append(int(wraps))
        self.q_motion.append(float(motion_frac))
        self.q_red.append(int(red_area))
        med_wraps  = int(np.median(list(self.q_wraps)))
        med_motion = float(np.median(list(self.q_motion)))
        med_red    = float(np.median(list(self.q_red)))
        if med_wraps >= self.n_succ: self.success = True
        prev = self.state
        if med_wraps == 0:
            if self.last_peak_wraps >= max(1, self.n_succ - 1) and (
                    self.success or self.failed_attempts > 0):
                self.state = "DONE"
            else:
                self.state = "APPROACH"
        elif med_wraps >= self.n_succ:
            self.state = "WRAP_HOLD"
            self.last_peak_wraps = med_wraps
        else:
            if med_motion >= self.active_mot:
                if len(self.q_wraps) >= self.median_n:
                    fh = list(self.q_wraps)[:self.median_n // 2]
                    lh = list(self.q_wraps)[self.median_n // 2:]
                    if np.mean(lh) > np.mean(fh) + 0.2:
                        self.state = "WRAP_ACTIVE"
                    elif np.mean(lh) < np.mean(fh) - 0.2:
                        self.state = "UNWRAP"
                    else:
                        self.state = "WRAP_ACTIVE"
                else:
                    self.state = "WRAP_ACTIVE"
            else:
                self.state = "WRAP_HOLD" if med_wraps >= 1 else "APPROACH"
            self.last_peak_wraps = max(self.last_peak_wraps, med_wraps)
        if (prev in ("WRAP_ACTIVE", "WRAP_HOLD", "UNWRAP")
                and self.state in ("APPROACH", "DONE")
                and self.last_peak_wraps < self.n_succ
                and not self.success):
            self.failed_attempts += 1
            self.last_peak_wraps = 0
        return self.state, self.success, self.failed_attempts


STATE_COLOURS = {
    "IDLE":        (120, 120, 120),
    "APPROACH":    (140, 200,  60),
    "WRAP_ACTIVE": (  0, 165, 255),
    "WRAP_HOLD":   (  0, 220,   0),
    "UNWRAP":      (200,  80, 200),
    "DONE":        (255, 200,   0),
}


# ============================================================= low-pass
class LowPass:
    def __init__(self, median_n=9, ema_alpha=0.4):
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
    ih, iw = img.shape[:2]; s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    inter = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    canvas = np.full((h, w, 3), bg, np.uint8)
    resized = cv2.resize(img, (nw, nh), interpolation=inter)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas[oy:oy+nh, ox:ox+nw] = resized
    return canvas


def _label(panel, txt, fg=(255, 255, 255)):
    cv2.putText(panel, txt, (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(panel, txt, (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, fg, 1, cv2.LINE_AA)
    return panel


def _overlay_mask(crop, mask, color, alpha=0.55):
    out = crop.copy()
    if mask is None or mask.size == 0: return out
    if mask.shape[:2] != crop.shape[:2]:
        mask = cv2.resize(mask, (crop.shape[1], crop.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    sel = mask > 0
    if sel.any():
        out[sel] = ((1 - alpha) * out[sel]
                     + alpha * np.array(color)).astype(np.uint8)
    return out


def colour_yaw90_view(rot_crop, rot_red, bar_y, bar_h, cfg, clusters=None):
    """Real-colour yaw-90 side view (V10 late patch).

    Until V12 reads the recorded depth, we cannot truly render the
    bar from the side. The next-best **picture** (not density chart):

      • take a band ±N px around the bar in the ROTATED COLOUR crop
        — the cable wraps live here as real pixels,
      • stretch it vertically so each row of the band is readable,
      • overlay the cable mask in cyan and the wrap-cluster X markers
        in red,
      • label as "YAW-90 colour".

    The result LOOKS like a colour strip along the bar's length, and
    every wrap that crosses the bar appears as a vertical red band.
    """
    sc = cfg.get("wrap_state", {}).get("side_axis_projection", {})
    above_band = int(sc.get("above_band_px", 80))
    below_band = int(sc.get("below_band_px", 40))
    bar_top = max(0, bar_y - bar_h // 2)
    bar_bot = min(rot_crop.shape[0], bar_y + bar_h // 2)
    a_lo = max(0, bar_top - above_band)
    b_hi = min(rot_crop.shape[0], bar_bot + below_band)
    slab = rot_crop[a_lo:b_hi].copy()
    slab_mask = rot_red[a_lo:b_hi]
    # 2× vertical stretch so wraps fill the panel
    H_in, W_in = slab.shape[:2]
    H_out = H_in * 2
    slab_2x = cv2.resize(slab, (W_in, H_out), interpolation=cv2.INTER_CUBIC)
    mask_2x = cv2.resize(slab_mask, (W_in, H_out),
                          interpolation=cv2.INTER_NEAREST)
    sel = mask_2x > 0
    if sel.any():
        slab_2x[sel] = (0.45 * slab_2x[sel]
                          + 0.55 * np.array([0, 200, 200])).astype(np.uint8)
    # bar centre line
    new_bar_y = int(round((bar_y - a_lo) * 2.0))
    if 0 <= new_bar_y < H_out:
        cv2.line(slab_2x, (0, new_bar_y), (W_in - 1, new_bar_y),
                  (0, 0, 255), 1)
    # cluster markers (wrap X positions)
    for cx in (clusters or []):
        cv2.line(slab_2x, (int(cx), 0), (int(cx), H_out - 1),
                  (0, 0, 255), 1)
        cv2.drawMarker(slab_2x, (int(cx), new_bar_y), (0, 255, 255),
                        cv2.MARKER_DIAMOND, 10, 2)
    return slab_2x


def axial_side_view(rot_mask, bar_y, bar_h, cfg):
    H, W = rot_mask.shape
    sc = cfg.get("wrap_state", {}).get("side_axis_projection", {})
    above_band = int(sc.get("above_band_px", 80))
    below_band = int(sc.get("below_band_px", 40))
    strip_h    = int(sc.get("strip_h_px", 110))
    bar_top    = max(0, bar_y - bar_h // 2)
    bar_bot    = min(H, bar_y + bar_h // 2)
    above_lo   = max(0, bar_top - above_band)
    below_hi   = min(H, bar_bot + below_band)
    above_strip = rot_mask[above_lo:bar_top]
    below_strip = rot_mask[bar_bot:below_hi]
    da = (above_strip > 0).sum(axis=0)
    db = (below_strip > 0).sum(axis=0)
    na = above_band if above_band > 0 else 1
    nb = below_band if below_band > 0 else 1
    Da = np.clip(da * 255.0 / na, 0, 255).astype(np.uint8)
    Db = np.clip(db * 255.0 / nb, 0, 255).astype(np.uint8)
    half = strip_h // 2
    img = np.zeros((strip_h, W, 3), np.uint8)
    for x in range(W):
        v = int(Da[x])
        if v > 0:
            yb = min(half, max(1, v * half // 255))
            img[half - yb:half, x] = (0, v, v)
    for x in range(W):
        v = int(Db[x])
        if v > 0:
            yb = min(strip_h - half, max(1, v * (strip_h - half) // 255))
            img[half:half + yb, x] = (v, v, 0)
    cv2.line(img, (0, half), (W - 1, half), (255, 255, 255), 1)
    return img, da, db


# ============================================================= per-frame analysis
def analyze_frame(rgb, ir_gray, finder, pipe, cfg, zoom, stack,
                   orientation_hint):
    blank = dict(th_box=None, dr_box=None,
                  front_crop=None, front_mask_red=None,
                  bar=None, wraps=None, side_img=None,
                  skeleton=None, cable_pitch_px=0.0,
                  wrap_clusters=[],
                  metrics=dict(red_area=0, motion_area=0,
                               mog2_area=0, gray_diff_area=0,
                               ir_cable_area=0, ir_confirmed_area=0,
                               flow_mag=0.0,
                               wraps_consensus=0,
                               motion_frac=0.0, red_frac=0.0))
    th_box, dr_box = finder.boxes(rgb)
    blank["th_box"] = th_box; blank["dr_box"] = dr_box
    if th_box is None:
        stack.mog2.apply(rgb)
        return blank
    scale = float(cfg.get("params", {}).get("YOLO_Box_Scale", 100)) / 100.0
    pad = int(cfg.get("params", {}).get("YOLO_Box_Pad", 0))
    x1, y1, x2, y2 = expand_box(th_box, scale, pad, rgb.shape)
    raw = rgb[y1:y2, x1:x2]
    if raw.size == 0: return blank
    ch, cw = raw.shape[:2]
    crop = cv2.resize(raw, (int(cw * zoom), int(ch * zoom)),
                      interpolation=cv2.INTER_CUBIC)
    # IR crop (same region)
    ir_crop_z = None; ir_mask_crop_z = None
    if ir_gray is not None:
        # crop matching region from IR (assumed registered)
        ig = ir_gray[y1:y2, x1:x2]
        if ig.size > 0:
            ir_crop_z = cv2.resize(ig, (int(cw * zoom), int(ch * zoom)),
                                    interpolation=cv2.INTER_CUBIC)
            ir_mask_crop_z = ir_cable_mask(ir_crop_z, cfg)

    red_mask = red_mask_union(crop, pipe, cfg)
    red_conf = red_confirmed_with_ir(red_mask, ir_mask_crop_z)
    m_mog2  = mog2_mask(stack, crop)
    m_diff  = gray_diff_mask(stack, crop)
    flow    = farneback_flow(stack, crop)

    bar = detect_bar(crop, orientation_hint,
                      horizontal_bias=float(cfg.get("camera_orientation", {})
                                              .get("auto_horizontal_bias", 1.6)))
    crop_area = crop.shape[0] * crop.shape[1]
    motion_area = int(cv2.countNonZero(cv2.bitwise_or(m_mog2, m_diff)))
    if bar is None:
        return {**blank, "front_crop": crop, "front_mask_red": red_mask,
                "th_box": th_box, "dr_box": dr_box,
                "ir_crop": ir_crop_z, "ir_mask": ir_mask_crop_z,
                "red_confirmed": red_conf,
                "metrics": dict(red_area=int(cv2.countNonZero(red_mask)),
                    motion_area=motion_area,
                    mog2_area=int(cv2.countNonZero(m_mog2)),
                    gray_diff_area=int(cv2.countNonZero(m_diff)),
                    ir_cable_area=int(cv2.countNonZero(ir_mask_crop_z))
                                    if ir_mask_crop_z is not None else 0,
                    ir_confirmed_area=int(cv2.countNonZero(red_conf)),
                    flow_mag=float(np.linalg.norm(flow, axis=2).mean())
                              if flow is not None else 0.0,
                    wraps_consensus=0,
                    motion_frac=motion_area / max(1, crop_area),
                    red_frac=float(cv2.countNonZero(red_mask))
                              / max(1, crop_area)),
                "extras": {"mog2": m_mog2, "diff": m_diff, "flow": flow,
                           "raw_crop": crop}}

    # rotate everything we need to the bar-horizontal frame
    rot_crop, rot_red, bar_y_rot = rotate_with_mask(crop, red_mask, bar)
    rot_red = connect_and_slim(rot_red, bar["bbox"][2])
    # also rotate the IR-confirmed mask so the reconnect is consistent
    _, rot_red_conf, _ = rotate_with_mask(crop, red_conf, bar)
    rot_red_conf = connect_and_slim(rot_red_conf, bar["bbox"][2])
    # reconnect ACROSS the bar
    recon_mask, wrap_clusters, pitch_along_bar = reconnect_across_bar(
        rot_red, bar_y_rot, bar["bbox"][3], cfg)
    # skeleton AFTER reconnect — in the rotated frame (this is the bug fix)
    rot_skel = skeleton_mask(recon_mask)
    # wrap count (use the reconnect cluster count as a 3rd voter)
    wraps = count_wraps(recon_mask, bar_y_rot, bar["bbox"][3],
                         bar["bbox"][2],
                         n_clusters_hint=len(wrap_clusters))
    side_img, da, db = axial_side_view(recon_mask, bar_y_rot,
                                         bar["bbox"][3], cfg)
    side_colour = colour_yaw90_view(rot_crop, rot_red, bar_y_rot,
                                      bar["bbox"][3], cfg,
                                      clusters=wrap_clusters)

    red_area = int(cv2.countNonZero(rot_red))
    metrics = dict(red_area=red_area,
        motion_area=motion_area,
        mog2_area=int(cv2.countNonZero(m_mog2)),
        gray_diff_area=int(cv2.countNonZero(m_diff)),
        ir_cable_area=int(cv2.countNonZero(ir_mask_crop_z))
                        if ir_mask_crop_z is not None else 0,
        ir_confirmed_area=int(cv2.countNonZero(rot_red_conf)),
        flow_mag=float(np.linalg.norm(flow, axis=2).mean())
                  if flow is not None else 0.0,
        wraps_consensus=int(wraps["consensus"]),
        motion_frac=motion_area / max(1, crop_area),
        red_frac=red_area / max(1, crop_area))

    return dict(th_box=th_box, dr_box=dr_box,
                front_crop=rot_crop, front_mask_red=rot_red,
                recon_mask=recon_mask,
                ir_crop=ir_crop_z, ir_mask=ir_mask_crop_z,
                red_confirmed=red_conf, rot_red_conf=rot_red_conf,
                bar=bar, bar_y_rot=bar_y_rot, wraps=wraps,
                side_img=side_img,
                side_colour=side_colour,
                density_above=da, density_below=db,
                skeleton=rot_skel,
                cable_pitch_px=float(pitch_along_bar),
                wrap_clusters=wrap_clusters,
                metrics=metrics,
                extras={"mog2": m_mog2, "diff": m_diff, "flow": flow,
                        "raw_crop": crop, "raw_red": red_mask})


# ============================================================= composite render
def render_composite(rgb, info, smoothed, state, success, fail_count,
                      frame_idx, fps, bar_orientation_used):
    H, W = rgb.shape[:2]
    left = rgb.copy()
    if info["th_box"] is not None:
        x1, y1, x2, y2 = info["th_box"]
        cv2.rectangle(left, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(left, "T-hook", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)
    if info["dr_box"] is not None:
        x1, y1, x2, y2 = info["dr_box"]
        cv2.rectangle(left, (x1, y1), (x2, y2), (255, 160, 0), 1)
    _label(left, "RAW + YOLO  state=%s  succ=%s  fails=%d  orient=%s"
                  % (state, success, fail_count, bar_orientation_used),
            STATE_COLOURS.get(state, (255, 255, 255)))

    if info.get("front_crop") is None:
        blank = np.zeros((H, W, 3), np.uint8)
        _label(blank, "T-hook not found")
        info = {**info, "front_crop": blank, "front_mask_red": None,
                 "bar": None, "wraps": None, "side_img": None,
                 "skeleton": None, "recon_mask": None,
                 "ir_crop": None, "ir_mask": None, "red_confirmed": None,
                 "extras": {"raw_crop": blank, "mog2": None, "diff": None,
                            "flow": None}}

    extras = info.get("extras") or {}
    crop   = info["front_crop"]   # = rot_crop in the success path
    red    = info["front_mask_red"]
    recon  = info.get("recon_mask")
    bar    = info.get("bar"); bar_y = info.get("bar_y_rot")
    wraps  = info.get("wraps"); skel = info.get("skeleton")
    clusters = info.get("wrap_clusters") or []

    # ------ Panel 1: BIG FRONT view (rotated frame!) with all overlays
    p1 = crop.copy()
    if red is not None and red.any():
        p1[red > 0] = (0.45 * p1[red > 0]
                        + 0.55 * np.array([0, 200, 200])).astype(np.uint8)
    if recon is not None:
        added = (recon > 0) & ((red is None) | (red == 0))
        if added.any():
            p1[added] = (0.4 * p1[added]
                          + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    if wraps is not None and wraps["filt_mask"].any():
        p1[wraps["filt_mask"] > 0] = (0.20 * p1[wraps["filt_mask"] > 0]
                                + 0.80 * np.array([0, 255, 255])).astype(np.uint8)
    if bar_y is not None:
        cv2.line(p1, (0, bar_y), (p1.shape[1] - 1, bar_y), (0, 0, 255), 1)
    # skeleton drawn HERE on the rotated frame, fixing the V9 bug
    if skel is not None and skel.any():
        p1[skel > 0] = (255, 0, 255)
    # wrap cluster markers (the reconnect columns)
    for cx in clusters:
        if bar_y is not None:
            cv2.drawMarker(p1, (int(cx), int(bar_y)), (0, 255, 255),
                            cv2.MARKER_TRIANGLE_DOWN, 14, 2)
    _label(p1, "1. FRONT (rotated)  wraps=%d sm=%d  pitch=%.1f px"
                  % ((wraps["consensus"] if wraps else 0), smoothed,
                     info.get("cable_pitch_px", 0.0)))

    # ------ Panel 2: YAW-90 — V10 LATE PATCH:
    #   TOP half  = colour view of the bar's vicinity (real RGB pixels),
    #               so the user can SEE the wraps as colour, not as bars.
    #   MID strip = the density side-projection (V9-style),
    #   BOT chart = above/below density chart with cluster X markers.
    p2 = np.zeros((p1.shape[0], p1.shape[1], 3), np.uint8)
    side_colour = info.get("side_colour")
    side = info.get("side_img")
    da = info.get("density_above"); db = info.get("density_below")

    top_h  = p2.shape[0] // 2
    mid_h  = side.shape[0] if side is not None else 0
    bot_h  = p2.shape[0] - top_h - mid_h
    # top: COLOUR yaw-90
    if side_colour is not None:
        p2[:top_h] = _letterbox(side_colour, p2.shape[1], top_h)
    # middle: original density projection
    if side is not None:
        p2[top_h:top_h + mid_h] = _letterbox(side, p2.shape[1], mid_h)
    # bottom: density chart
    if da is not None and db is not None and bot_h > 10:
        chart = np.zeros((bot_h, p2.shape[1], 3), np.uint8)
        amax = max(int(da.max()) if len(da) else 1,
                    int(db.max()) if len(db) else 1, 1)
        mid_y = chart.shape[0] // 2
        cv2.line(chart, (0, mid_y), (chart.shape[1] - 1, mid_y),
                  (90, 90, 90), 1)
        for x in range(min(chart.shape[1], len(da))):
            v = int(da[x]) * (mid_y - 2) // amax
            if v > 0: cv2.line(chart, (x, mid_y), (x, mid_y - v),
                                 (0, 255, 255), 1)
        for x in range(min(chart.shape[1], len(db))):
            v = int(db[x]) * (chart.shape[0] - mid_y - 2) // amax
            if v > 0: cv2.line(chart, (x, mid_y), (x, mid_y + v),
                                 (255, 200, 0), 1)
        for cx in clusters:
            cv2.line(chart, (int(cx), 0), (int(cx), chart.shape[0]),
                      (0, 0, 255), 1)
        p2[top_h + mid_h:] = chart
    _label(p2, "2. YAW-90  TOP=colour pixels  MID=density  BOT=above/below chart",
            (200, 220, 255))

    # ------ Panel 3: IR + IR-confirmed-red overlay
    ir_crop = info.get("ir_crop")
    p3 = np.zeros_like(p1)
    if ir_crop is not None:
        ir3 = cv2.cvtColor(ir_crop, cv2.COLOR_GRAY2BGR)
        if ir3.shape[:2] != p3.shape[:2]:
            ir3 = cv2.resize(ir3, (p3.shape[1], p3.shape[0]))
        p3 = ir3
        ir_m = info.get("ir_mask")
        if ir_m is not None:
            p3 = _overlay_mask(p3, ir_m, (0, 165, 255), alpha=0.35)
        if info.get("red_confirmed") is not None:
            p3 = _overlay_mask(p3, info["red_confirmed"], (0, 0, 255), 0.65)
        _label(p3, "3. IR + IR-confirmed cable (red)  "
                    "ir_cable_area=%d  ir_confirmed=%d"
                    % (info["metrics"]["ir_cable_area"],
                       info["metrics"]["ir_confirmed_area"]),
                (180, 180, 255))
    else:
        _label(p3, "3. IR  (ir.mp4 not found alongside rgb.mp4)")

    # ------ Panel 4: motion union
    m_union = None
    for m in (extras.get("mog2"), extras.get("diff")):
        if m is None: continue
        m_union = m if m_union is None else cv2.bitwise_or(m_union, m)
    p4 = _overlay_mask(extras.get("raw_crop", crop), m_union, (0, 255, 0))
    _label(p4, "4. motion (MOG2 U diff)  frac=%.3f"
                  % info["metrics"]["motion_frac"])

    # ------ Panel 5: STATE colour panel
    p5 = np.zeros_like(p1)
    col = STATE_COLOURS.get(state, (60, 60, 60))
    p5[:] = (col[0] // 4, col[1] // 4, col[2] // 4)
    cv2.putText(p5, state, (20, p5.shape[0] // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, col, 4, cv2.LINE_AA)
    yo = p5.shape[0] // 2 + 50
    for ln in [f"success = {bool(success)}",
                f"failed_attempts = {fail_count}",
                f"wraps_smoothed = {smoothed}",
                f"red_frac = {info['metrics']['red_frac']:.4f}",
                f"pitch (along bar) = {info.get('cable_pitch_px', 0.0):.1f} px"]:
        cv2.putText(p5, ln, (20, yo), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
        yo += 30
    _label(p5, "5. STATE")

    # ------ Panel 6: optical flow arrows on the (raw, unrotated) crop
    flow = extras.get("flow"); raw = extras.get("raw_crop", crop)
    p6 = raw.copy()
    if flow is not None:
        H_, W_ = flow.shape[:2]; step = 14
        for y in range(step // 2, H_, step):
            for x in range(step // 2, W_, step):
                fx, fy = flow[y, x]
                if math.hypot(fx, fy) < 0.6: continue
                cv2.arrowedLine(p6, (x, y),
                                 (int(x + fx * 3), int(y + fy * 3)),
                                 (0, 255, 255), 1, tipLength=0.35)
        cv2.putText(p6, "|v|=%.2f" % info["metrics"]["flow_mag"],
                    (8, p6.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 255), 1)
    _label(p6, "6. optical-flow")

    # ------ constant-size layout (same trick as V9 patch)
    big_w   = int(W * 1.6)
    big_h   = int(H * 1.6)
    side_w  = W; side_h = big_h
    left_w  = W; left_h = big_h
    total_w = left_w + big_w + side_w
    method_w = total_w // 4
    method_h = int(method_w * 0.75)

    top  = np.hstack([_letterbox(left, left_w, left_h),
                       _letterbox(p1,  big_w,  big_h),
                       _letterbox(p2,  side_w, side_h)])
    bot  = np.hstack([_letterbox(p3, method_w, method_h),
                       _letterbox(p4, method_w, method_h),
                       _letterbox(p5, method_w, method_h),
                       _letterbox(p6, method_w, method_h)])
    if bot.shape[1] != top.shape[1]:
        pad = np.zeros((bot.shape[0], top.shape[1] - bot.shape[1], 3), np.uint8)
        bot = np.hstack([bot, pad])
    upper = np.vstack([top, bot])

    t = max(0, frame_idx) / max(1.0, fps)
    strip = np.zeros((118, upper.shape[1], 3), np.uint8)
    cv2.putText(strip,
        "t=%6.2fs  fr=%d  state=%-12s  smoothed=%d  consensus=%d  "
        "success=%s  fails=%d"
        % (t, frame_idx, state, smoothed,
           info["metrics"]["wraps_consensus"], success, fail_count),
        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
        STATE_COLOURS.get(state, (255, 255, 255)), 2)
    cv2.putText(strip,
        "red_frac=%.4f  motion_frac=%.4f  flow=%.2f  ir_cable=%d  ir_confirmed=%d  pitch=%.1fpx"
        % (info["metrics"]["red_frac"], info["metrics"]["motion_frac"],
           info["metrics"]["flow_mag"], info["metrics"]["ir_cable_area"],
           info["metrics"]["ir_confirmed_area"],
           info.get("cable_pitch_px", 0.0)),
        (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 220, 255), 1)
    cv2.putText(strip,
        "TOP RAW+YOLO | BIG FRONT (rotated, recon, skeleton) | YAW-90 side proj",
        (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
    cv2.putText(strip,
        "BOT 3.IR + IR-confirmed cable | 4.motion | 5.STATE | 6.optical-flow",
        (12, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
    return np.vstack([upper, strip])


# ============================================================= driver
def _open_ir_for(rgb_path):
    ir_path = os.path.join(os.path.dirname(rgb_path), "ir.mp4")
    if not os.path.isfile(ir_path): return None
    cap = cv2.VideoCapture(ir_path)
    return cap if cap.isOpened() else None


def process_video(in_path, finder, pipe, cfg, zoom, out_mp4, out_csv,
                   orientation_hint, use_io_thread):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        print("  ! cannot open", in_path); return
    ir_cap = _open_ir_for(in_path)
    if ir_cap is None:
        print("  IR mp4 not found alongside rgb — RGB-only run")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    csv_f = open(out_csv, "w", newline=""); csv_w = csv.writer(csv_f)
    csv_w.writerow(["frame", "time_s", "state", "wraps_smoothed",
                     "wraps_consensus", "success", "failed_attempts",
                     "red_area", "red_frac",
                     "motion_area", "motion_frac",
                     "ir_cable_area", "ir_confirmed_area",
                     "flow_mag", "cable_pitch_px",
                     "n_wrap_clusters", "bar_orientation",
                     "thook_box"])
    lp = LowPass()
    stack = MotionStack()
    sm = WrapState(cfg)
    finder.reset()

    name = os.path.splitext(os.path.basename(out_mp4))[0]
    states_dir = os.path.join(os.path.dirname(out_mp4), f"{name}_states")
    os.makedirs(states_dir, exist_ok=True)
    prev_state = None; transition_count = 0

    # threaded reader: decode rgb + ir in parallel with analysis
    if use_io_thread:
        q = queue.Queue(maxsize=4)
        sentinel = object()
        def reader():
            while True:
                ok1, fr = cap.read()
                if not ok1: q.put(sentinel); return
                fri = None
                if ir_cap is not None:
                    ok2, fri = ir_cap.read()
                    if ok2 and fri is not None:
                        fri = ir_to_gray(fri)
                q.put((fr, fri))
        t = threading.Thread(target=reader, daemon=True); t.start()
        def next_frame():
            item = q.get()
            return None if item is sentinel else item
    else:
        def next_frame():
            ok, fr = cap.read()
            if not ok: return None
            fri = None
            if ir_cap is not None:
                ok2, frame_ir = ir_cap.read()
                if ok2 and frame_ir is not None: fri = ir_to_gray(frame_ir)
            return fr, fri

    fi, t0 = 0, time.time()
    while True:
        item = next_frame()
        if item is None: break
        fr, fri = item
        info = analyze_frame(fr, fri, finder, pipe, cfg, zoom, stack,
                              orientation_hint)
        smoothed = lp.push(info["metrics"]["wraps_consensus"])
        state, success, fails = sm.update(
            smoothed, info["metrics"]["motion_frac"],
            info["metrics"]["red_area"], info["th_box"] is not None)
        bar_or_used = (info.get("bar") or {}).get("orientation",
                                                    orientation_hint)
        panel = render_composite(fr, info, smoothed, state, success, fails,
                                  fi, fps, bar_or_used)
        if writer is None:
            ph, pw = panel.shape[:2]
            writer = cv2.VideoWriter(out_mp4,
                cv2.VideoWriter_fourcc(*"mp4v"), fps, (pw, ph), True)
        writer.write(panel)
        if state != prev_state:
            transition_count += 1
            png_name = (f"{transition_count:03d}_t{fi/fps:07.2f}s_"
                         f"{prev_state or 'START'}__to__{state}.png")
            cv2.imwrite(os.path.join(states_dir, png_name), panel)
            prev_state = state
        m = info["metrics"]
        csv_w.writerow([
            fi, round(fi / fps, 3), state, smoothed, m["wraps_consensus"],
            int(success), fails,
            m["red_area"], round(m["red_frac"], 5),
            m["motion_area"], round(m["motion_frac"], 5),
            m["ir_cable_area"], m["ir_confirmed_area"],
            round(m["flow_mag"], 4),
            round(info.get("cable_pitch_px", 0.0), 2),
            len(info.get("wrap_clusters") or []),
            bar_or_used,
            ("%d,%d,%d,%d" % info["th_box"]) if info["th_box"] else ""])
        fi += 1
    cap.release()
    if ir_cap is not None: ir_cap.release()
    if writer: writer.release()
    csv_f.close()
    dt = time.time() - t0
    print("  %s -> %s  (%d fr, %.1fs, %.1f fps)  success=%s fails=%d"
          % (os.path.basename(in_path), out_mp4, fi, dt,
             fi / max(1e-3, dt), sm.success, sm.failed_attempts))
    return out_csv


def render_summary_plot(csv_path, png_path, name):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    import csv as _csv
    rows = list(_csv.DictReader(open(csv_path)))
    if not rows: return
    def col(k):
        out = []
        for r in rows:
            v = r.get(k, "")
            try: out.append(float(v) if v != "" else float("nan"))
            except ValueError: out.append(float("nan"))
        return np.array(out)
    t = col("time_s"); state = [r["state"] for r in rows]
    fig, ax = plt.subplots(6, 1, figsize=(11, 13), sharex=True)
    fig.suptitle("Wrap V10 — %s" % name)
    cmap = {"APPROACH":"#8cc83c","WRAP_ACTIVE":"#ffa500",
             "WRAP_HOLD":"#00dc00","UNWRAP":"#c850c8",
             "DONE":"#ffc800","IDLE":"#787878"}
    prev = state[0]; start = t[0]
    for i in range(1, len(state)):
        if state[i] != prev:
            ax[0].axvspan(start, t[i], color=cmap.get(prev, "#444"),
                           alpha=0.75)
            start = t[i]; prev = state[i]
    ax[0].axvspan(start, t[-1], color=cmap.get(prev, "#444"), alpha=0.75)
    ax[0].set_yticks([]); ax[0].set_ylabel("state")
    ax[0].legend(handles=[plt.Rectangle((0,0),1,1, color=c, alpha=0.75,
                                          label=s) for s, c in cmap.items()],
                  loc="upper right", ncol=3, fontsize=8)

    ax[1].plot(t, col("wraps_consensus"), lw=0.8, color="tab:blue",
                label="consensus")
    ax[1].plot(t, col("wraps_smoothed"), lw=1.6, color="tab:orange",
                label="smoothed")
    ax[1].set_ylabel("wraps"); ax[1].legend(); ax[1].grid(True, alpha=0.3)

    ax[2].plot(t, col("red_frac"), color="tab:red", label="red_frac")
    ax[2].plot(t, col("motion_frac"), color="tab:green", label="motion_frac")
    ax[2].set_ylabel("frac"); ax[2].legend(); ax[2].grid(True, alpha=0.3)

    ax[3].plot(t, col("ir_cable_area"), color="tab:cyan", lw=0.9,
                label="ir_cable_area (IR mask px)")
    ax[3].plot(t, col("ir_confirmed_area"), color="tab:red", lw=0.9,
                label="ir_confirmed (red AND ir)")
    ax[3].set_ylabel("ir px"); ax[3].legend(); ax[3].grid(True, alpha=0.3)

    ax[4].plot(t, col("cable_pitch_px"), color="tab:purple", lw=0.9,
                label="pitch ALONG bar (zoomed px)")
    ax[4].plot(t, col("n_wrap_clusters") * 5, color="tab:gray", lw=0.7,
                label="n wrap clusters × 5")
    ax[4].set_ylabel("pitch / N"); ax[4].legend(); ax[4].grid(True, alpha=0.3)

    ax[5].plot(t, col("flow_mag"), color="tab:cyan", lw=0.9,
                label="optical flow |v|")
    ax[5].set_ylabel("flow"); ax[5].set_xlabel("time [s]")
    ax[5].legend(); ax[5].grid(True, alpha=0.3)

    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(png_path, dpi=120); plt.close(fig)


# ============================================================= CLI
def resolve_input(arg):
    if arg is None: return None
    if os.path.isfile(arg) and os.path.splitext(arg)[1].lower() == ".mp4":
        return arg
    cand = os.path.join(VID_ROOT, arg, "rgb.mp4")
    if os.path.isfile(cand): return cand
    if os.path.isdir(arg):
        c2 = os.path.join(arg, "rgb.mp4")
        if os.path.isfile(c2): return c2
    return arg


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?")
    ap.add_argument("--config", default=CFG_PATH)
    ap.add_argument("--zoom", type=float, default=4.0)
    ap.add_argument("--orientation",
                    choices=["auto", "horizontal", "vertical"],
                    default=None,
                    help="override camera_orientation.bar_orientation")
    ap.add_argument("--device", default=None,
                    help="auto / cpu / cuda — overrides compute.yolo_device")
    args = ap.parse_args()

    lib = _load_lib(); pipe = lib.load_pipeline(args.config)
    with open(args.config) as f: cfg = json.load(f)

    orient = args.orientation or cfg.get("camera_orientation", {}).get(
        "bar_orientation", "auto")
    device = pick_device(args.device or cfg.get("compute", {}).get(
        "yolo_device", "auto"))
    io_thread = bool(cfg.get("compute", {}).get("io_thread", True))
    print(f"V10  config={args.config}  device={device}  orient={orient}  "
          f"io_thread={io_thread}  zoom={args.zoom}")
    finder = HookFinder(YOLO_PATH,
        max(0.01, cfg.get("params", {}).get("YOLO_Conf", 30) / 100.0),
        device=device)
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.input is None:
        default_name = cfg.get("wrap_state", {}).get("default_video",
                                                     "20260427_152214")
        videos = []
        d = os.path.join(VID_ROOT, default_name, "rgb.mp4")
        if os.path.isfile(d): videos.append(d)
        for v in sorted(glob.glob(os.path.join(VID_ROOT, "*", "rgb.mp4"))):
            if v not in videos: videos.append(v)
        if not videos: print("no videos"); return
        for v in videos:
            nm = os.path.basename(os.path.dirname(v))
            mp4 = os.path.join(OUT_DIR, f"{nm}_v10.mp4")
            csvp = os.path.join(OUT_DIR, f"{nm}_v10.csv")
            png  = os.path.join(OUT_DIR, f"{nm}_v10.png")
            print(" -", nm)
            process_video(v, finder, pipe, cfg, args.zoom, mp4, csvp,
                           orient, io_thread)
            render_summary_plot(csvp, png, nm)
        return

    path = resolve_input(args.input)
    if not os.path.isfile(path):
        print("cannot find:", args.input); return
    nm = os.path.basename(os.path.dirname(path)) or \
          os.path.splitext(os.path.basename(path))[0]
    mp4 = os.path.join(OUT_DIR, f"{nm}_v10.mp4")
    csvp = os.path.join(OUT_DIR, f"{nm}_v10.csv")
    png = os.path.join(OUT_DIR, f"{nm}_v10.png")
    print(" -", nm)
    process_video(path, finder, pipe, cfg, args.zoom, mp4, csvp,
                   orient, io_thread)
    render_summary_plot(csvp, png, nm)


if __name__ == "__main__":
    main()
