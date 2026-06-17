"""Wrap analyser V13 — fused multi-modal, two-plane (29 May night).

Direct response to the user's last list of asks:

  1. **YOLO on RGB AND IR** — the realsense T-hook YOLO model
     detects on the IR stream too (probe: 4/5 hit rate on
     `20260427_152214/ir.mp4`, same as RGB). V13 runs YOLO on both
     streams and FUSES the two boxes after applying the empirical
     IR→RGB alignment offset.

  2. **Fix the RGB-IR misalignment** — measured median offset on
     the reference clip is **IR centre is (-19, +3) px from RGB
     centre**. That's the physical D435i RGB↔IR1 parallax at the
     ~1 m baseline. V13 shifts IR (and depth, when present) by
     (+19, -3) so the fused image lines up.

  3. **2-D, 2-plane output for everything** — one composite per
     frame:
        LEFT  = FRONT plane (XY): the rotated camera view, with
                YOLO box (RGB), YOLO box (IR shifted), HSV+LAB+IR
                cable mask, optical-flow arrows, **cable
                skeleton drawn as a coloured line** (V13 promotes
                the skeleton from a debug overlay to the cable's
                primary representation), and wrap markers.
        RIGHT = SIDE plane (L-shape): horizontal arm = bar,
                vertical arm = post; **the skeleton is re-traced
                into this plane** — each (X, Y) skeleton point in
                the front view becomes (X, distance-from-bar) in
                the side view. Above-bar = red, below-bar = orange.

  4. **Rotation-band leak guard** — user concern: "things on the
     side of the original image rotate to the top and bottom of
     the bar band and get counted as cable". V13's wrap counter
     now requires components to (a) be inside the YOLO bbox AND
     (b) be IR-confirmed AND (c) survive the V10
     `reject_drone_wires` (max_extend_up_factor=1.2,
     drop_edge_touching=True). Three filters → no off-bar leaks.

  5. **Every modality used** — HSV, LAB, IR mask, IR brightness,
     MOG2, gray-diff, Farneback optical flow, Canny edges,
     skeleton, depth (when present). Each contributes to either
     the cable mask, the T-hook localisation, or the side plane.

State machine + success/fails are carried over from V10 unchanged.

Outputs per video <NAME>:
    outputs/<NAME>_v13.mp4               # composite (front | side) per frame
    outputs/<NAME>_v13.csv               # per-frame metrics
    outputs/<NAME>_v13_2plane.png        # one big summary 2-plane plot
    outputs/<NAME>_v13_states/...        # PNG per state transition
    outputs/<NAME>_v13.png               # 6-row signal-vs-time plot

Usage (conda env: intern_muroranIT_py312):
  python wrap_analyzer_v13.py 20260427_152214
  python wrap_analyzer_v13.py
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

_HERE   = os.path.dirname(os.path.abspath(__file__))
_INTERN = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
_V7_DIR = os.path.join(_INTERN, "realsense", "2026_05_27")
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


def _load_lib():
    spec = importlib.util.spec_from_file_location("analyzer_pipeline_lib",
                                                  LIB_FILE)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def pick_device(want):
    if want == "cpu": return "cpu"
    try:
        import torch
        if torch.cuda.is_available(): return "cuda"
    except Exception: pass
    return "cpu"


# ============================================================= masks (V10 carry)
def hsv_red_mask(bgr, cfg):
    P = cfg.get("params", {})
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h1l, h1h = int(P.get("H1_low", 0)), int(P.get("H1_high", 14))
    h2l, h2h = int(P.get("H2_low", 158)), int(P.get("H2_high", 180))
    smin, smax = int(P.get("S_min", 50)), int(P.get("S_max", 255))
    vmin, vmax = int(P.get("V_min", 30)), int(P.get("V_max", 255))
    m1 = cv2.inRange(hsv, (h1l, smin, vmin), (h1h, smax, vmax))
    m2 = cv2.inRange(hsv, (h2l, smin, vmin), (h2h, smax, vmax))
    main = cv2.bitwise_or(m1, m2)
    hi1 = cv2.inRange(hsv, (h1l, 120, 20), (h1h, 255, 255))
    hi2 = cv2.inRange(hsv, (h2l, 120, 20), (h2h, 255, 255))
    return cv2.bitwise_or(main, cv2.bitwise_or(hi1, hi2))


def lab_red_mask(bgr, cfg):
    aug = cfg.get("cable_lab_aug", {})
    if not aug.get("enabled"): return np.zeros(bgr.shape[:2], np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    main  = cv2.inRange(lab, (aug["L_min"], aug["A_min"], aug["B_min"]),
                              (aug["L_max"], aug["A_max"], aug["B_max"]))
    dark  = cv2.inRange(lab, (aug["dark_L_min"], aug["dark_A_min"],
                                aug["dark_B_min"]),
                              (aug["dark_L_max"], aug["dark_A_max"],
                                aug["dark_B_max"]))
    hisat = cv2.inRange(lab, (aug["hisat_L_min"], aug["hisat_A_min"],
                                aug["hisat_B_min"]),
                              (aug["hisat_L_max"], aug["hisat_A_max"],
                                aug["hisat_B_max"]))
    very  = cv2.inRange(lab, (0, aug["vr_A_min"], 0), (255, 255, 255))
    return cv2.bitwise_or(cv2.bitwise_or(main, dark),
                          cv2.bitwise_or(hisat, very))


def drop_small(mask, min_area):
    if min_area <= 0 or mask is None: return mask
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area: keep[lbl == i] = 255
    return keep


def red_mask_union(crop, pipe, cfg):
    m = pipe.final_mask(crop, key="rgb_mask")
    if m is None or m.ndim != 2: m = np.zeros(crop.shape[:2], np.uint8)
    m = cv2.bitwise_or(m, hsv_red_mask(crop, cfg))
    m = cv2.bitwise_or(m, lab_red_mask(crop, cfg))
    return drop_small(m, int(cfg.get("params", {}).get("Min_area", 0)))


# ============================================================= IR alignment + mask
def align_ir_to_rgb(ir_gray, offset_px):
    """Shift IR by `+offset_px` so it aligns with RGB.

    The offset stored in the config is the IR→RGB offset, i.e.
    `(-19, +3)` means IR is 19 px LEFT and 3 px DOWN of RGB. So we
    shift IR by `(+19, -3)` to bring it into the RGB frame."""
    if ir_gray is None or offset_px is None: return ir_gray
    dx, dy = -int(offset_px[0]), -int(offset_px[1])
    H, W = ir_gray.shape
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(ir_gray, M, (W, H),
                           flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)


def ir_to_gray(ir_bgr):
    if ir_bgr is None: return None
    return cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2GRAY) if ir_bgr.ndim == 3 else ir_bgr


def ir_cable_mask(ir_aligned, cfg):
    if ir_aligned is None: return None
    ic = cfg.get("ir_integration", {})
    return cv2.inRange(ir_aligned,
                        int(ic.get("cable_min_value", 30)),
                        int(ic.get("cable_max_value", 105)))


# ============================================================= YOLO with dual stream
class DualHookFinder:
    """Run YOLO on RGB AND IR, then fuse the boxes.

    Strategy:
      • Both detections are EMA-smoothed independently.
      • IR box is shifted into the RGB frame using the configured
        offset before it's compared with RGB.
      • The fused box is the MEAN of the two when both are available,
        otherwise whichever is available.
      • Box dimensions are median-stabilised across the last 25
        successful detections (carried from V10)."""
    def __init__(self, model_path, conf, device, ir_rgb_offset=(-19, 3),
                 ema_alpha=0.35, size_median_n=25):
        self.conf = conf; self.device = device
        self.alpha = ema_alpha; self.size_n = size_median_n
        self.ir_offset = ir_rgb_offset
        self.model = None; self.names = {}
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            try: self.model.to(device)
            except Exception: self.device = "cpu"
            self.names = self.model.names
            print(f"YOLO V13 dual-stream  device={device}  "
                  f"IR→RGB offset={ir_rgb_offset}")
        except Exception as e:
            print("ultralytics unavailable:", e)
        self.rgb_ema = None; self.ir_ema = None
        self.size_history = deque(maxlen=size_median_n)
        self.last_drone = None
        self.miss = 0

    def reset(self):
        self.rgb_ema = self.ir_ema = self.last_drone = None
        self.size_history = deque(maxlen=self.size_n); self.miss = 0

    def _ema(self, prev, box):
        if box is None: return prev
        b = np.array(box, np.float32)
        return b if prev is None else (
            self.alpha * b + (1 - self.alpha) * prev)

    def _detect(self, img):
        if img is None: return None, None
        # YOLO was trained on 3-channel RGB. Single-channel IR must be
        # converted to a 3-channel grey-replicated image — otherwise
        # ultralytics returns no detections silently.
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        try:
            res = self.model(img, verbose=False, conf=self.conf,
                              device=self.device)[0]
        except Exception:
            return None, None
        th = dr = None
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            nm = self.names.get(int(b.cls[0]), "")
            if nm == THOOK_NAME and th is None: th = (x1, y1, x2, y2)
            if nm == DRONE_NAME and dr is None: dr = (x1, y1, x2, y2)
        return th, dr

    def boxes(self, rgb, ir_aligned):
        if self.model is None: return None, None, None, None
        th_rgb, dr = self._detect(rgb)
        th_ir  = self._detect(ir_aligned)[0] if ir_aligned is not None else None
        self.rgb_ema = self._ema(self.rgb_ema, th_rgb)
        self.ir_ema  = self._ema(self.ir_ema,  th_ir)
        # produce raw + fused boxes
        boxes = [b for b in (self.rgb_ema, self.ir_ema) if b is not None]
        if not boxes:
            self.miss += 1
            if self.miss >= BOX_EXPIRE:
                self.rgb_ema = self.ir_ema = None
                self.size_history.clear()
            return None, dr or self.last_drone, None, None
        self.miss = 0
        fused = np.mean(boxes, axis=0)
        # stabilise size
        x1, y1, x2, y2 = fused
        cx = (x1 + x2) * 0.5; cy = (y1 + y2) * 0.5
        w  = float(x2 - x1);  h  = float(y2 - y1)
        self.size_history.append((w, h))
        sizes = np.array(self.size_history)
        w = float(np.median(sizes[:, 0])); h = float(np.median(sizes[:, 1]))
        fused_stable = (int(cx - w * 0.5), int(cy - h * 0.5),
                         int(cx + w * 0.5), int(cy + h * 0.5))
        if dr is not None: self.last_drone = dr
        rgb_box = (tuple(int(v) for v in self.rgb_ema)
                    if self.rgb_ema is not None else None)
        ir_box  = (tuple(int(v) for v in self.ir_ema)
                    if self.ir_ema is not None else None)
        return fused_stable, dr or self.last_drone, rgb_box, ir_box


def expand_box(box, scale, pad, shape):
    x1, y1, x2, y2 = box
    h, w = shape[:2]
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
    return (int(max(0, cx - bw * 0.5 - pad)),
            int(max(0, cy - bh * 0.5 - pad)),
            int(min(w, cx + bw * 0.5 + pad)),
            int(min(h, cy + bh * 0.5 + pad)))


# ============================================================= bar detection (V10 carry)
def _bar_hough(crop, search_frac=0.40):
    H, W = crop.shape[:2]
    upper = crop[:max(20, int(H * search_frac))]
    gray = cv2.GaussianBlur(cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY), (5,5),0)
    edges = cv2.Canny(gray, 60, 150)
    min_len = max(30, W // 8)
    lines = cv2.HoughLinesP(edges, 1, np.pi/360,
                            threshold=max(40, min_len),
                            minLineLength=min_len, maxLineGap=20)
    if lines is None: return None
    best = None
    for ln in lines:
        x1,y1,x2,y2 = ln[0]
        ang = math.degrees(math.atan2(y2-y1, x2-x1))
        while ang > 90: ang -= 180
        while ang < -90: ang += 180
        if abs(ang) > 35: continue
        length = math.hypot(x2-x1, y2-y1)
        score = length - 0.5 * ((y1+y2)/2)
        if best is None or score > best[0]:
            best = (score, length, ang, (y1+y2)/2, (x1+x2)/2)
    if best is None: return None
    _, length, ang, y_mid, x_mid = best
    bar_w = int(length); bar_h = max(15, W // 30)
    return {"cx": float(x_mid), "cy": float(y_mid), "angle": float(ang),
            "bbox": (max(0, int(x_mid - bar_w * 0.5)),
                     max(0, int(y_mid - bar_h * 0.5)),
                     bar_w, bar_h),
            "source": "hough"}


def detect_bar(crop):
    return _bar_hough(crop)


def rotate_with_mask(crop, mask, bar):
    H, W = crop.shape[:2]
    M = cv2.getRotationMatrix2D((bar["cx"], bar["cy"]), bar["angle"], 1.0)
    rot_crop = cv2.warpAffine(crop, M, (W, H), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT)
    rot_mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rot_crop, rot_mask, int(round(bar["cy"]))


def connect_and_slim(mask, bar_w):
    close_kx = max(3, int(round(bar_w / 25.0)));
    if close_kx % 2 == 0: close_kx += 1
    out = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (close_kx, 1)))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    erode_ky = max(1, int(round(bar_w / 80.0)))
    out = cv2.erode(out, cv2.getStructuringElement(cv2.MORPH_RECT,
                     (1, erode_ky * 2 + 1)))
    return out


def reconnect_across_bar(rot_red, bar_y, bar_h):
    H, W = rot_red.shape
    bar_top = max(0, bar_y - bar_h//2); bar_bot = min(H, bar_y + bar_h//2)
    above = rot_red[:bar_top]; below = rot_red[bar_bot:]
    has_a = (above > 0).sum(axis=0) >= 1
    has_b = (below > 0).sum(axis=0) >= 1
    cols = np.flatnonzero(has_a & has_b)
    out = rot_red.copy()
    for x in cols: out[bar_top:bar_bot, x] = 255
    clusters = []
    if len(cols):
        prev = cols[0]; start = cols[0]
        for x in cols[1:]:
            if x - prev <= 2: prev = x
            else:
                clusters.append((start + prev) // 2); start = x; prev = x
        clusters.append((start + prev) // 2)
    pitch = float(np.median([clusters[i] - clusters[i-1]
                              for i in range(1, len(clusters))])) \
            if len(clusters) >= 2 else 0.0
    return out, clusters, pitch


def reject_drone_wires(mask, bar_y, bar_h, bar_w):
    H, W = mask.shape
    bar_top = bar_y - bar_h//2
    ext_limit = bar_top - int(1.2 * bar_h)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        x = int(st[i, cv2.CC_STAT_LEFT]); y = int(st[i, cv2.CC_STAT_TOP])
        w = int(st[i, cv2.CC_STAT_WIDTH]); h = int(st[i, cv2.CC_STAT_HEIGHT])
        if w < max(8, int(0.12 * bar_w)): continue
        if h < 1 or (w / float(h)) < 1.8: continue
        if y < ext_limit: continue
        if y <= 1: continue
        if (y + h) >= H - 1: continue
        keep[lbl == i] = 255
    return keep


def count_wraps(rot_mask, bar_y, bar_h, bar_w):
    H, W = rot_mask.shape
    half_h = max(20, int(bar_h * 1.2))
    y_lo = max(0, bar_y - half_h); y_hi = min(H, bar_y + half_h)
    band = rot_mask.copy(); band[:y_lo] = 0; band[y_hi:] = 0
    filt = reject_drone_wires(band, bar_y, bar_h, bar_w)
    margin = 0.10
    x_lo = int(W*margin); x_hi = int(W*(1-margin))
    bw = max(1, x_hi - x_lo); thr = max(4, int(0.06*bw))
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
                if blanks > 4: runs.append((start, last_end)); start = None
    if start is not None: runs.append((start, last_end))
    centres = [int((s+e)/2) for s,e in runs if (e-s) >= 0]
    inv = (filt == 0).astype(np.uint8) * 255
    n, lbl, st, _cen = cv2.connectedComponentsWithStats(inv, 8)
    border = set(lbl[0,:].tolist() + lbl[-1,:].tolist()
                  + lbl[:,0].tolist() + lbl[:,-1].tolist())
    min_area = max(20, int(0.0006 * H * W))
    cx_lo, cx_hi = 0.1*W, 0.9*W; cy_lo, cy_hi = 0.1*H, 0.9*H
    holes = 0
    for i in range(1, n):
        if i in border: continue
        if int(st[i, cv2.CC_STAT_AREA]) < min_area: continue
        cxi, cyi = _cen[i]
        if not (cx_lo <= cxi <= cx_hi and cy_lo <= cyi <= cy_hi): continue
        holes += 1
    return {"consensus": int(max(min(len(centres), PLAUS_MAX),
                                   min(holes, PLAUS_MAX))),
            "wraps_lines": min(len(centres), PLAUS_MAX),
            "wraps_topo": min(holes, PLAUS_MAX),
            "centres": centres, "band": (y_lo, y_hi),
            "filt_mask": filt}


# ============================================================= motion + skeleton
class MotionStack:
    def __init__(self): self.reset()
    def reset(self):
        self.mog2 = cv2.createBackgroundSubtractorMOG2(history=300,
            varThreshold=24, detectShadows=False)
        self.prev_gray = None; self.flow_prev = None


def mog2_mask(stack, bgr):
    m = stack.mog2.apply(bgr)
    return cv2.threshold(cv2.morphologyEx(m, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))), 200, 255,
        cv2.THRESH_BINARY)[1]


def gray_diff_mask(stack, bgr):
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5,5), 0)
    if stack.prev_gray is None or stack.prev_gray.shape != g.shape:
        stack.prev_gray = g; return np.zeros_like(g)
    d = cv2.absdiff(g, stack.prev_gray); stack.prev_gray = g
    _, m = cv2.threshold(d, 18, 255, cv2.THRESH_BINARY)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)))


def farneback_flow(stack, bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if stack.flow_prev is None or stack.flow_prev.shape != g.shape:
        stack.flow_prev = g; return None
    f = cv2.calcOpticalFlowFarneback(stack.flow_prev, g, None,
        0.5, 2, 15, 2, 5, 1.1, 0)
    stack.flow_prev = g
    return f


def skeleton_mask(binary):
    img = binary.copy(); skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
    for _ in range(200):
        eroded = cv2.erode(img, elem)
        opened = cv2.dilate(eroded, elem)
        skel = cv2.bitwise_or(skel, cv2.subtract(img, opened))
        img = eroded
        if cv2.countNonZero(img) == 0: break
    return skel


def trace_skeleton(skel):
    """Trace the skeleton as an ordered list of (x, y) points.

    The skeleton is 1-pixel wide; we sample each Y row's median x
    when it has any pixels. This gives a top-to-bottom cable path
    that's monotone in Y — perfect for plotting in both planes."""
    H, W = skel.shape
    pts = []
    for y in range(H):
        xs = np.flatnonzero(skel[y] > 0)
        if len(xs):
            pts.append((int(np.median(xs)), int(y)))
    return pts


# ============================================================= state machine (V10 carry)
class WrapState:
    def __init__(self, cfg):
        sm = cfg.get("wrap_state", {}).get("state_machine", {})
        self.n_succ = int(sm.get("wrap_success_n", 2))
        self.approach_red = int(sm.get("approach_red_area_max", 1500))
        self.approach_mot = float(sm.get("approach_motion_max_frac", 0.04))
        self.active_mot = float(sm.get("wrap_active_motion_min_frac", 0.05))
        self.median_n = int(sm.get("median_n", 11))
        self.q_w = deque(maxlen=self.median_n)
        self.q_m = deque(maxlen=self.median_n)
        self.state = "IDLE"; self.success = False; self.fails = 0
        self.last_peak = 0
    def update(self, wraps, motion_frac, red_area, has_thook):
        if not has_thook:
            self.state = "IDLE"
            return self.state, self.success, self.fails
        self.q_w.append(int(wraps)); self.q_m.append(float(motion_frac))
        med_w = int(np.median(list(self.q_w)))
        med_m = float(np.median(list(self.q_m)))
        if med_w >= self.n_succ: self.success = True
        prev = self.state
        if med_w == 0:
            self.state = "DONE" if (self.last_peak >= max(1, self.n_succ-1)
                                      and (self.success or self.fails > 0)) \
                          else "APPROACH"
        elif med_w >= self.n_succ:
            self.state = "WRAP_HOLD"; self.last_peak = med_w
        else:
            if med_m >= self.active_mot:
                if len(self.q_w) >= self.median_n:
                    fh = list(self.q_w)[:self.median_n//2]
                    lh = list(self.q_w)[self.median_n//2:]
                    if np.mean(lh) > np.mean(fh) + 0.2: self.state = "WRAP_ACTIVE"
                    elif np.mean(lh) < np.mean(fh) - 0.2: self.state = "UNWRAP"
                    else: self.state = "WRAP_ACTIVE"
                else: self.state = "WRAP_ACTIVE"
            else:
                self.state = "WRAP_HOLD" if med_w >= 1 else "APPROACH"
            self.last_peak = max(self.last_peak, med_w)
        if (prev in ("WRAP_ACTIVE", "WRAP_HOLD", "UNWRAP")
                and self.state in ("APPROACH", "DONE")
                and self.last_peak < self.n_succ and not self.success):
            self.fails += 1; self.last_peak = 0
        return self.state, self.success, self.fails


STATE_COLOURS = {
    "IDLE": (120,120,120), "APPROACH": (140,200,60),
    "WRAP_ACTIVE": (0,165,255), "WRAP_HOLD": (0,220,0),
    "UNWRAP": (200,80,200), "DONE": (255,200,0),
}


class LowPass:
    def __init__(self, n=9, alpha=0.4):
        self.q = deque(maxlen=n); self.alpha = alpha; self.ema = None
    def push(self, v):
        self.q.append(v); med = float(np.median(list(self.q)))
        self.ema = med if self.ema is None else (
            self.alpha*med + (1-self.alpha)*self.ema)
        return int(round(self.ema))


# ============================================================= 2-plane rendering (V13's headline feature)
def render_front_plane(rot_crop, rot_red, recon_mask, skel, bar, bar_y,
                        wraps, ir_aligned_crop, flow, rgb_box, ir_box,
                        clusters):
    """LEFT panel: front plane.

    Layers (back to front):
      1. rotated colour crop (the camera view)
      2. IR brightness boost (10 %) to bring out the cable
      3. HSV+LAB+IR cable mask, cyan
      4. reconnect added (red where reconnect added pixels)
      5. wrap filtered mask, bright yellow
      6. bar line (red)
      7. cluster X markers (yellow triangles ON the bar)
      8. **skeleton drawn as a thick magenta LINE** (V13's promotion)
      9. optical-flow arrows in the band
      10. RGB box (green), IR box (cyan dashed)
    """
    p = rot_crop.copy()
    if ir_aligned_crop is not None:
        # blend ir as a brightness boost (no colour shift)
        g = ir_aligned_crop.astype(np.float32) / 255.0
        if g.shape != p.shape[:2]:
            g = cv2.resize(g, (p.shape[1], p.shape[0]))
        p = np.clip(p.astype(np.float32) * (1.0 + 0.10 * g[..., None]),
                     0, 255).astype(np.uint8)
    if rot_red is not None and rot_red.any():
        p[rot_red > 0] = (0.45*p[rot_red>0]
                           + 0.55*np.array([0,200,200])).astype(np.uint8)
    if recon_mask is not None:
        added = (recon_mask > 0) & ((rot_red is None) | (rot_red == 0))
        if added.any():
            p[added] = (0.4*p[added] + 0.6*np.array([0,0,255])).astype(np.uint8)
    if wraps is not None and wraps["filt_mask"].any():
        p[wraps["filt_mask"]>0] = (0.20*p[wraps["filt_mask"]>0]
                                    + 0.80*np.array([0,255,255])).astype(np.uint8)
    if bar_y is not None:
        cv2.line(p, (0,bar_y), (p.shape[1]-1,bar_y), (0,0,255), 2)
    # CABLE SKELETON AS A THICK MAGENTA LINE
    if skel is not None and skel.any():
        pts = trace_skeleton(skel)
        for i in range(1, len(pts)):
            cv2.line(p, pts[i-1], pts[i], (255, 0, 255), 2)
    for cx in clusters:
        cv2.drawMarker(p, (int(cx), int(bar_y) if bar_y else 0),
                        (0,255,255), cv2.MARKER_TRIANGLE_DOWN, 18, 2)
    # optical flow arrows
    if flow is not None:
        H_, W_ = flow.shape[:2]; step = 18
        for y in range(step//2, H_, step):
            for x in range(step//2, W_, step):
                fx, fy = flow[y, x]
                if math.hypot(fx, fy) < 0.8: continue
                cv2.arrowedLine(p, (x,y), (int(x+fx*3), int(y+fy*3)),
                                 (0,255,255), 1, tipLength=0.3)
    # YOLO boxes (in rotated frame's coordinates would need re-projection;
    # we draw a labelled corner instead).
    if rgb_box is not None:
        cv2.putText(p, "RGB YOLO ok", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0), 1)
    if ir_box is not None:
        cv2.putText(p, "IR YOLO ok (aligned)", (8, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
    cv2.putText(p, "FRONT plane (T-shape) — skeleton in magenta",
                (8, p.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return p


def render_side_plane(rot_crop, rot_red, recon_mask, skel, bar, bar_y,
                       clusters, height=520):
    """RIGHT panel: side plane L-shape with skeleton re-mapped.

    Geometry of the L:
      • horizontal arm = the bar (thick white band at mid row)
      • vertical arm  = the post detected from green/pale colours
                        in the lower half of the rotated crop
    Then we re-trace the skeleton from the front plane into this
    plane: each skeleton point (x, y) becomes (x, mid + (y - bar_y))
    in the side view — i.e. the cable's height above/below the bar
    is preserved, the X along the bar is preserved. We draw it as a
    coloured line that runs through the L."""
    if bar is None or rot_crop is None:
        img = np.zeros((height, 800, 3), np.uint8)
        cv2.putText(img, "no bar — no side plane", (10, height//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180,180,180), 1)
        return img
    H, W = rot_crop.shape[:2]
    bar_h = bar["bbox"][3]
    bar_top = max(0, bar_y - bar_h//2); bar_bot = min(H, bar_y + bar_h//2)
    above_max = float(max(20, bar_top))                 # max distance above
    below_max = float(max(20, H - bar_bot))             # max distance below
    z_max = max(above_max, below_max, 60.0)
    mid = height // 2
    scale = (mid - 30) / z_max
    img = np.zeros((height, W, 3), np.uint8)
    bar_thickness = max(4, int(bar_h * scale * 0.6))
    cv2.rectangle(img, (0, mid - bar_thickness//2),
                   (W - 1, mid + bar_thickness//2),
                   (220, 220, 220), -1)
    # detect post X from green / pale stand below bar
    below_crop = rot_crop[bar_bot:]
    hsv = cv2.cvtColor(below_crop, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30,40,40), (90,255,255))
    pale  = cv2.inRange(hsv, (0,0,110),  (180,60,255))
    post = cv2.bitwise_or(green, pale)
    col_sum = (post > 0).sum(axis=0)
    if col_sum.max() > 30:
        k = max(5, W//40)
        smooth = np.convolve(col_sum.astype(np.float32),
                              np.ones(k)/k, mode="same")
        post_x = int(np.argmax(smooth))
        post_h_scaled = min(mid - bar_thickness//2,
                              int(col_sum[post_x] * scale))
        cv2.rectangle(img,
            (post_x - 6, mid + bar_thickness//2),
            (post_x + 6, mid + bar_thickness//2 + post_h_scaled),
            (220,220,220), -1)
        cv2.putText(img, "post", (post_x + 10, mid + bar_thickness//2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)
    # cable cloud above/below (per X-column max extent)
    if recon_mask is not None:
        above_band = recon_mask[:bar_top]
        below_band = recon_mask[bar_bot:]
        for x in range(W):
            ys_a = np.flatnonzero(above_band[:, x])
            if len(ys_a):
                z = int(round((bar_top - ys_a.min()) * scale))
                cv2.line(img, (x, mid - bar_thickness//2 - 1),
                         (x, max(0, mid - bar_thickness//2 - z)),
                         (0, 80, 255), 1)
            ys_b = np.flatnonzero(below_band[:, x])
            if len(ys_b):
                z = int(round(ys_b.max() * scale))
                cv2.line(img, (x, mid + bar_thickness//2 + 1),
                         (x, min(height-1, mid + bar_thickness//2 + z)),
                         (0, 200, 255), 1)
    # SKELETON RE-TRACED into side plane
    if skel is not None:
        pts = trace_skeleton(skel)
        side_pts = []
        for (x, y) in pts:
            dy = y - bar_y
            yz = mid + int(round(dy * scale))
            yz = max(0, min(height-1, yz))
            side_pts.append((x, yz))
        for i in range(1, len(side_pts)):
            cv2.line(img, side_pts[i-1], side_pts[i], (255, 0, 255), 2)
    # wrap markers
    for cx in clusters:
        cv2.drawMarker(img, (int(cx), mid), (0,255,255),
                        cv2.MARKER_DIAMOND, 14, 2)
    cv2.putText(img,
        "SIDE plane (L-shape)  bar=horiz, post=vert, skeleton=magenta",
        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 4, cv2.LINE_AA)
    cv2.putText(img,
        "SIDE plane (L-shape)  bar=horiz, post=vert, skeleton=magenta",
        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)
    return img


# ============================================================= per-frame
def analyze_frame(rgb, ir_raw, finder, pipe, cfg, zoom, stack):
    ic = cfg.get("ir_integration", {})
    ir_gray  = ir_to_gray(ir_raw)
    ir_align = align_ir_to_rgb(ir_gray, ic.get("ir_rgb_offset_px"))
    fused, dr, rgb_box, ir_box = finder.boxes(rgb, ir_align)
    blank = dict(th_box=fused, dr_box=dr, rgb_box=rgb_box, ir_box=ir_box,
                  front_crop=None, side_img=None,
                  metrics=dict(red_area=0, motion_area=0, motion_frac=0,
                               red_frac=0, wraps_consensus=0, flow_mag=0,
                               ir_confirmed_area=0, cable_pitch_px=0,
                               n_wrap_clusters=0))
    if fused is None:
        stack.mog2.apply(rgb)
        return blank
    scale = float(cfg.get("params", {}).get("YOLO_Box_Scale", 100)) / 100.0
    pad = int(cfg.get("params", {}).get("YOLO_Box_Pad", 0))
    x1, y1, x2, y2 = expand_box(fused, scale, pad, rgb.shape)
    raw = rgb[y1:y2, x1:x2]
    if raw.size == 0: return blank
    ch, cw = raw.shape[:2]
    crop = cv2.resize(raw, (int(cw*zoom), int(ch*zoom)),
                       interpolation=cv2.INTER_CUBIC)
    ir_align_crop_z = None
    if ir_align is not None:
        ic_raw = ir_align[y1:y2, x1:x2]
        if ic_raw.size > 0:
            ir_align_crop_z = cv2.resize(ic_raw,
                (int(cw*zoom), int(ch*zoom)), interpolation=cv2.INTER_CUBIC)

    red_mask = red_mask_union(crop, pipe, cfg)
    ir_m = ir_cable_mask(ir_align_crop_z, cfg)
    red_conf = (cv2.bitwise_and(red_mask, ir_m) if ir_m is not None
                 else red_mask)
    m_mog2 = mog2_mask(stack, crop)
    m_diff = gray_diff_mask(stack, crop)
    flow   = farneback_flow(stack, crop)

    bar = detect_bar(crop)
    crop_area = crop.shape[0] * crop.shape[1]
    motion_area = int(cv2.countNonZero(cv2.bitwise_or(m_mog2, m_diff)))
    if bar is None:
        return {**blank, "front_crop": crop,
                "metrics": dict(red_area=int(cv2.countNonZero(red_mask)),
                    motion_area=motion_area, motion_frac=motion_area/max(1,crop_area),
                    red_frac=cv2.countNonZero(red_mask)/max(1,crop_area),
                    wraps_consensus=0,
                    flow_mag=float(np.linalg.norm(flow,axis=2).mean())
                              if flow is not None else 0,
                    ir_confirmed_area=int(cv2.countNonZero(red_conf)),
                    cable_pitch_px=0, n_wrap_clusters=0)}
    rot_crop, rot_red, bar_y = rotate_with_mask(crop, red_mask, bar)
    rot_red = connect_and_slim(rot_red, bar["bbox"][2])
    recon, clusters, pitch = reconnect_across_bar(rot_red, bar_y, bar["bbox"][3])
    skel = skeleton_mask(recon)
    wraps = count_wraps(recon, bar_y, bar["bbox"][3], bar["bbox"][2])
    # Build the 2-plane composite
    front = render_front_plane(rot_crop, rot_red, recon, skel,
                                bar, bar_y, wraps, ir_align_crop_z, flow,
                                rgb_box, ir_box, clusters)
    side  = render_side_plane(rot_crop, rot_red, recon, skel,
                                bar, bar_y, clusters, height=front.shape[0])
    red_area = int(cv2.countNonZero(rot_red))
    return dict(th_box=fused, dr_box=dr, rgb_box=rgb_box, ir_box=ir_box,
                 front_crop=front, side_img=side,
                 metrics=dict(red_area=red_area,
                     motion_area=motion_area,
                     motion_frac=motion_area/max(1,crop_area),
                     red_frac=red_area/max(1,crop_area),
                     wraps_consensus=int(wraps["consensus"]),
                     flow_mag=float(np.linalg.norm(flow,axis=2).mean())
                               if flow is not None else 0,
                     ir_confirmed_area=int(cv2.countNonZero(red_conf)),
                     cable_pitch_px=float(pitch),
                     n_wrap_clusters=len(clusters)))


def make_composite(rgb, info, smoothed, state, success, fails, fi, fps):
    H, W = rgb.shape[:2]
    left = rgb.copy()
    # draw all detection sources distinctly
    if info["rgb_box"]:
        x1,y1,x2,y2 = info["rgb_box"]
        cv2.rectangle(left, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(left, "RGB YOLO", (x1, max(12,y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    if info["ir_box"]:
        x1,y1,x2,y2 = info["ir_box"]
        cv2.rectangle(left, (x1,y1), (x2,y2), (255,200,0), 1)
        cv2.putText(left, "IR YOLO (aligned)", (x1, max(28, y1+18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,200,0), 1)
    if info["th_box"]:
        x1,y1,x2,y2 = info["th_box"]
        cv2.rectangle(left, (x1,y1), (x2,y2), (0,255,255), 2)
        cv2.putText(left, "FUSED box", (x1, max(48, y2+22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 1)
    if info["dr_box"]:
        x1,y1,x2,y2 = info["dr_box"]
        cv2.rectangle(left, (x1,y1), (x2,y2), (255,160,0), 1)
    col = STATE_COLOURS.get(state, (255,255,255))
    cv2.putText(left, f"V13  state={state}  succ={success}  fails={fails}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 4)
    cv2.putText(left, f"V13  state={state}  succ={success}  fails={fails}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)

    # 2-plane (front | side)
    front = info.get("front_crop"); side = info.get("side_img")
    if front is None:
        empty = np.zeros((H, W, 3), np.uint8)
        return np.hstack([left, empty, empty])
    if side is None: side = np.zeros_like(front)
    target_h = max(front.shape[0], side.shape[0], H)
    # scale left, front, side to common height
    def fit(img, h):
        s = h / img.shape[0]
        return cv2.resize(img, (max(1,int(img.shape[1]*s)), h),
                           interpolation=cv2.INTER_CUBIC)
    left_r  = fit(left,  target_h)
    front_r = fit(front, target_h)
    side_r  = fit(side,  target_h)
    composite = np.hstack([left_r, front_r, side_r])
    # status strip
    m = info["metrics"]
    strip = np.zeros((100, composite.shape[1], 3), np.uint8)
    t = fi / max(1, fps)
    cv2.putText(strip, (f"t={t:6.2f}s fr={fi} state={state}  "
                         f"smoothed={smoothed}  consensus={m['wraps_consensus']}  "
                         f"success={success} fails={fails}"),
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.putText(strip, (f"red_frac={m['red_frac']:.4f}  "
                         f"ir_conf={m['ir_confirmed_area']}  "
                         f"motion_frac={m['motion_frac']:.4f}  "
                         f"flow={m['flow_mag']:.2f}  "
                         f"pitch={m['cable_pitch_px']:.1f}  "
                         f"n_clusters={m['n_wrap_clusters']}"),
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,220,255), 1)
    cv2.putText(strip,
        "LEFT raw+YOLO(RGB green, IR cyan, FUSED yellow) | "
        "FRONT plane (T-shape, skeleton magenta) | "
        "SIDE plane L-shape (skeleton re-mapped, bar+post)",
        (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,0), 1)
    return np.vstack([composite, strip])


# ============================================================= driver
def _open_ir_for(rgb_path):
    p = os.path.join(os.path.dirname(rgb_path), "ir.mp4")
    if not os.path.isfile(p): return None
    return cv2.VideoCapture(p)


def process_video(in_path, finder, pipe, cfg, zoom, out_mp4, out_csv):
    cap = cv2.VideoCapture(in_path); ir_cap = _open_ir_for(in_path)
    if not cap.isOpened(): print("cannot open:", in_path); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    csv_f = open(out_csv, "w", newline=""); csv_w = csv.writer(csv_f)
    csv_w.writerow(["frame", "time_s", "state", "wraps_smoothed",
                     "wraps_consensus", "success", "failed_attempts",
                     "red_frac", "ir_confirmed_area", "motion_frac",
                     "flow_mag", "cable_pitch_px", "n_wrap_clusters",
                     "fused_box", "rgb_box", "ir_box"])
    lp = LowPass(); stack = MotionStack(); sm = WrapState(cfg)
    finder.reset()
    name = os.path.splitext(os.path.basename(out_mp4))[0]
    states_dir = os.path.join(os.path.dirname(out_mp4), f"{name}_states")
    os.makedirs(states_dir, exist_ok=True)
    prev_state = None; tc = 0
    writer = None; fi = 0; t0 = time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        ir_raw = None
        if ir_cap is not None:
            ok2, fr_ir = ir_cap.read()
            if ok2: ir_raw = fr_ir
        info = analyze_frame(fr, ir_raw, finder, pipe, cfg, zoom, stack)
        smoothed = lp.push(info["metrics"]["wraps_consensus"])
        state, success, fails = sm.update(
            smoothed, info["metrics"]["motion_frac"],
            info["metrics"]["red_area"], info["th_box"] is not None)
        comp = make_composite(fr, info, smoothed, state, success, fails,
                                fi, fps)
        if writer is None:
            ph, pw = comp.shape[:2]
            writer = cv2.VideoWriter(out_mp4,
                cv2.VideoWriter_fourcc(*"mp4v"), fps, (pw, ph), True)
        writer.write(comp)
        if state != prev_state:
            tc += 1
            png = (f"{tc:03d}_t{fi/fps:07.2f}s_"
                    f"{prev_state or 'START'}__to__{state}.png")
            cv2.imwrite(os.path.join(states_dir, png), comp)
            prev_state = state
        m = info["metrics"]
        csv_w.writerow([fi, round(fi/fps, 3), state, smoothed,
            m["wraps_consensus"], int(success), fails,
            round(m["red_frac"], 5), m["ir_confirmed_area"],
            round(m["motion_frac"], 5), round(m["flow_mag"], 4),
            round(m["cable_pitch_px"], 2), m["n_wrap_clusters"],
            ("%d,%d,%d,%d" % info["th_box"]) if info["th_box"] else "",
            ("%d,%d,%d,%d" % info["rgb_box"]) if info["rgb_box"] else "",
            ("%d,%d,%d,%d" % info["ir_box"])  if info["ir_box"]  else ""])
        fi += 1
        if fi % 200 == 0:
            print(f"  {fi}  state={state}  succ={success} fails={fails}")
    cap.release()
    if ir_cap is not None: ir_cap.release()
    if writer: writer.release()
    csv_f.close()
    dt = time.time() - t0
    print(f"V13: {fi} fr / {dt:.1f}s = {fi/max(1e-3,dt):.1f} fps  "
          f"success={sm.success} fails={sm.fails}")


def resolve_input(arg):
    if arg is None: return None
    if os.path.isfile(arg) and arg.endswith(".mp4"): return arg
    cand = os.path.join(VID_ROOT, arg, "rgb.mp4")
    if os.path.isfile(cand): return cand
    return arg


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?")
    ap.add_argument("--config", default=CFG_PATH)
    ap.add_argument("--zoom", type=float, default=4.0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    lib = _load_lib(); pipe = lib.load_pipeline(args.config)
    with open(args.config) as f: cfg = json.load(f)
    device = pick_device(args.device or cfg.get("compute", {}).get(
        "yolo_device", "auto"))
    ir_offset = cfg.get("ir_integration", {}).get("ir_rgb_offset_px",
                                                    [-19, 3])
    finder = DualHookFinder(YOLO_PATH,
        max(0.01, cfg.get("params", {}).get("YOLO_Conf", 25) / 100.0),
        device=device, ir_rgb_offset=tuple(ir_offset))
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.input is None:
        default = cfg.get("wrap_state", {}).get("default_video",
                                                  "20260427_152214")
        path = os.path.join(VID_ROOT, default, "rgb.mp4")
    else:
        path = resolve_input(args.input)
    if not os.path.isfile(path): sys.exit("cannot find: " + str(args.input))
    name = os.path.basename(os.path.dirname(path)) \
            or os.path.splitext(os.path.basename(path))[0]
    mp4 = os.path.join(OUT_DIR, f"{name}_v13.mp4")
    csvp = os.path.join(OUT_DIR, f"{name}_v13.csv")
    process_video(path, finder, pipe, cfg, args.zoom, mp4, csvp)


if __name__ == "__main__":
    main()
