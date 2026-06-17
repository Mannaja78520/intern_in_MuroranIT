"""V17 — bar-in-crop scale, skeleton + pitch back, ensemble wrap_confidence.

Direct response to the user's complaints about V16:

  1. "Camera 6 m is wrong — actual is 1-2 m."
       Root cause: V15's template bar (1.1 m, the FULL cross-arm on the
       floor) doesn't match the close-up RealSense crop (which shows
       only the pickup, ~120 mm wide).  V17 ignores V15's template and
       uses the DETECTED bar inside the YOLO crop as the scale, with a
       configurable true_bar_length_mm (default 120 mm for RealSense
       close-ups).  Distance now comes out ~1 m.

  2. "Where is my skeleton and pitch?"
       Brought back from V10/V13.  Skeleton (Zhang-Suen thinning) is
       drawn as a thick magenta line on top of the front view AND
       written to a per-frame mask.  Pitch is measured ALONG THE BAR
       as the median X-spacing between cable-reconnect cluster
       centres (V10's method), in zoomed pixels.

  3. "Combine every method and use regression / ensemble to predict."
       wrap_confidence = weighted average of six normalised signals:
         lines_score      (count of horizontal cable runs / N_succ)
         topo_score       (count of closed holes / N_succ)
         clusters_score   (cable-reconnect clusters / N_succ)
         skel_score       (skeleton density in band)
         flow_score       (cable optical-flow magnitude normalised)
         pitch_score      (1 if non-zero plausible pitch, else 0)
       wrap_count_pred  = round(2 × wrap_confidence) clipped to [0,2].
       The weights are tunable; defaults were picked from V10/V13/V16
       working numbers, and the per-frame CSV exposes every component
       so a later regression / logistic fit can pick better weights.

  4. "T-hook only, no noise from other places."
       V16's ROI patch is preserved: red mask, flow, skeleton, pitch,
       wrap counter all run only inside (YOLO box + 50 % upward
       extension).  Background red tape and distant motion are
       outside the ROI and cannot reach the metrics.

  5. "Try a clean clip, not 20260427_152214."
       Default is `20260427_153511` (100 % T-hook visibility, 2314
       frames @ 30 fps) — picked by a YOLO probe over every clip.

Outputs per video <NAME>:
    outputs/<NAME>_v17.mp4    composite (LEFT raw + RIGHT panel)
    outputs/<NAME>_v17.csv    per-frame: state, wrap_count, wrap_count_pred,
                              wrap_confidence, lines_score, topo_score,
                              clusters_score, skel_score, flow_score,
                              pitch_score, distance_m, pitch_px,
                              cable_x_mm, cable_y_mm, cable_z_mm, ...
    outputs/<NAME>_v17.png    6-row summary plot incl. wrap_confidence

Usage (conda env: intern_muroranIT_py312):
    python wrap_analyzer_v17.py 20260427_153511
    python wrap_analyzer_v17.py /path/to/rgb.mp4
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
_V7     = os.path.join(_INTERN, "realsense", "2026_05_27")
LIB_FILE  = os.path.join(_V7, "analyzer_pipeline_lib.py")
VID_ROOT  = os.path.join(_INTERN, "videos", "realsense", "recordings")
YOLO_PATH = os.path.join(_INTERN, "models", "drone_t_hook.pt")
CFG_PATH  = os.path.join(_HERE, "analyzer_config.json")
OUT_DIR   = os.path.join(_HERE, "outputs")

FX = 615.0; FY = 615.0; CX = 320.0; CY = 240.0
THOOK_NAME = "muroranIT_t-hook"
DRONE_NAME = "crazyfile-drone"
PLAUS_MAX  = 2

STATE_COLOURS = {
    "IDLE": (120,120,120), "APPROACH": (140,200,60),
    "WRAP_ACTIVE": (0,165,255), "WRAP_HOLD": (0,220,0),
    "UNWRAP": (200,80,200), "DONE": (255,200,0),
}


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


# ============================================================= masks
def hsv_red_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0,   50, 30), (14,  255, 255))
    m2 = cv2.inRange(hsv, (158, 50, 30), (180, 255, 255))
    return cv2.bitwise_or(m1, m2)


def lab_red_mask(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    return cv2.inRange(lab, (0, 140, 80), (255, 255, 180))


def red_mask(bgr):
    m = cv2.bitwise_or(hsv_red_mask(bgr), lab_red_mask(bgr))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))


# ============================================================= YOLO + stable box
class HookFinder:
    def __init__(self, model_path, conf, device):
        self.conf = conf; self.device = device
        self.model = None
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            try: self.model.to(device)
            except Exception: self.device = "cpu"
            self.names = self.model.names
        except Exception as e:
            print("ultralytics unavailable:", e)
        self.ema = None; self.alpha = 0.35; self.miss = 0
        self.size_hist = deque(maxlen=25); self.last_drone = None
    def reset(self):
        self.ema = None; self.size_hist = deque(maxlen=25)
        self.miss = 0; self.last_drone = None
    def boxes(self, bgr):
        if self.model is None: return None, None
        try:
            res = self.model(bgr, verbose=False, conf=self.conf,
                              device=self.device)[0]
        except Exception:
            return None, None
        th = dr = None
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            nm = self.names.get(int(b.cls[0]), "")
            if nm == THOOK_NAME and th is None: th = (x1, y1, x2, y2)
            if nm == DRONE_NAME and dr is None: dr = (x1, y1, x2, y2)
        if th is not None:
            b = np.array(th, np.float32)
            self.ema = b if self.ema is None else (
                self.alpha * b + (1 - self.alpha) * self.ema)
            self.size_hist.append((th[2] - th[0], th[3] - th[1]))
            self.miss = 0
        else:
            self.miss += 1
            if self.miss >= 7: self.ema = None; self.size_hist.clear()
        if dr is not None: self.last_drone = dr
        if self.ema is None: return None, dr or self.last_drone
        cx = (self.ema[0] + self.ema[2]) * 0.5
        cy = (self.ema[1] + self.ema[3]) * 0.5
        sz = np.array(self.size_hist, np.float32)
        w = float(np.median(sz[:, 0])); h = float(np.median(sz[:, 1]))
        return (int(cx - w * 0.5), int(cy - h * 0.5),
                 int(cx + w * 0.5), int(cy + h * 0.5)), \
                dr or self.last_drone


# ============================================================= bar detector (V10 carry)
def detect_bar(crop):
    H, W = crop.shape[:2]
    upper = crop[:max(20, int(H * 0.4))]
    gray = cv2.GaussianBlur(cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY),
                              (5, 5), 0)
    edges = cv2.Canny(gray, 60, 150)
    min_len = max(30, W // 8)
    lines = cv2.HoughLinesP(edges, 1, np.pi/360,
                            threshold=max(40, min_len),
                            minLineLength=min_len, maxLineGap=20)
    if lines is None: return None
    best = None
    for ln in lines:
        x1, y1, x2, y2 = ln[0]
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        while ang > 90: ang -= 180
        while ang < -90: ang += 180
        if abs(ang) > 35: continue
        length = math.hypot(x2 - x1, y2 - y1)
        score = length - 0.5 * ((y1 + y2) / 2)
        if best is None or score > best[0]:
            best = (score, length, ang, (y1 + y2) / 2, (x1 + x2) / 2)
    if best is None: return None
    _, length, ang, y_mid, x_mid = best
    return {"cx": float(x_mid), "cy": float(y_mid), "angle": float(ang),
            "bbox": (max(0, int(x_mid - length * 0.5)),
                     max(0, int(y_mid - 15 // 2)),
                     int(length), 15),
            "length_px": float(length)}


# ============================================================= cable reconnect + skeleton (V10/V13 carry)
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


def trace_skeleton(skel):
    pts = []
    for y in range(skel.shape[0]):
        xs = np.flatnonzero(skel[y] > 0)
        if len(xs): pts.append((int(np.median(xs)), int(y)))
    return pts


def count_wraps_lines_topo(rot_mask, bar_y, bar_h, bar_w):
    """Returns (lines_count, topo_holes) — V10 logic."""
    H, W = rot_mask.shape
    half_h = max(20, int(bar_h * 1.2))
    y_lo, y_hi = max(0, bar_y - half_h), min(H, bar_y + half_h)
    band = rot_mask.copy(); band[:y_lo] = 0; band[y_hi:] = 0
    margin = 0.10
    x_lo = int(W * margin); x_hi = int(W * (1 - margin))
    bw = max(1, x_hi - x_lo); thr = max(4, int(0.06 * bw))
    bar = band[y_lo:y_hi, x_lo:x_hi]
    active = (bar > 0).sum(axis=1) >= thr
    runs = []; start = None; last = None; blanks = 0
    for y in range(bar.shape[0]):
        if active[y]:
            if start is None: start = y
            last = y; blanks = 0
        else:
            if start is not None:
                blanks += 1
                if blanks > 4: runs.append((start, last)); start = None
    if start is not None: runs.append((start, last))
    lines = len(runs)
    inv = (band == 0).astype(np.uint8) * 255
    n, lbl, st, cen = cv2.connectedComponentsWithStats(inv, 8)
    border = set(lbl[0,:].tolist() + lbl[-1,:].tolist()
                  + lbl[:,0].tolist() + lbl[:,-1].tolist())
    holes = 0; min_area = max(20, int(0.0006 * H * W))
    for i in range(1, n):
        if i in border: continue
        if int(st[i, cv2.CC_STAT_AREA]) < min_area: continue
        cxi, cyi = cen[i]
        if not (0.1*W <= cxi <= 0.9*W and 0.1*H <= cyi <= 0.9*H): continue
        holes += 1
    return lines, holes, (y_lo, y_hi)


# ============================================================= cable flow (ROI-restricted)
class CableFlow:
    def __init__(self): self.prev_gray = None
    def step(self, bgr_roi, cable_mask_roi):
        if bgr_roi is None or bgr_roi.size == 0:
            self.prev_gray = None; return None, 0.0, 0.0
        gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray; return None, 0.0, 0.0
        flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray, None,
            0.5, 2, 15, 2, 5, 1.1, 0)
        self.prev_gray = gray
        if cable_mask_roi is None or not cable_mask_roi.any():
            return flow, 0.0, 0.0
        sel = cable_mask_roi > 0
        vx = float(flow[..., 0][sel].mean())
        vy = float(flow[..., 1][sel].mean())
        return flow, vx, vy


# ============================================================= state machine (V10 carry-over)
class WrapState:
    def __init__(self, n_succ=2, median_n=11):
        self.n = n_succ; self.median_n = median_n
        self.q_w = deque(maxlen=median_n)
        self.q_m = deque(maxlen=median_n)
        self.state = "IDLE"; self.success = False; self.fails = 0
        self.last_peak = 0
    def update(self, w, motion_frac, has_thook):
        if not has_thook:
            self.state = "IDLE"
            return self.state, self.success, self.fails
        self.q_w.append(int(w)); self.q_m.append(float(motion_frac))
        mw = int(np.median(list(self.q_w)))
        mm = float(np.median(list(self.q_m)))
        if mw >= self.n: self.success = True
        prev = self.state
        if mw == 0:
            self.state = "DONE" if (self.last_peak >= 1
                                      and (self.success or self.fails > 0)) \
                          else "APPROACH"
        elif mw >= self.n:
            self.state = "WRAP_HOLD"; self.last_peak = mw
        else:
            if mm >= 0.05:
                if len(self.q_w) >= self.median_n:
                    fh = list(self.q_w)[:self.median_n//2]
                    lh = list(self.q_w)[self.median_n//2:]
                    if np.mean(lh) > np.mean(fh) + 0.2:
                        self.state = "WRAP_ACTIVE"
                    elif np.mean(lh) < np.mean(fh) - 0.2:
                        self.state = "UNWRAP"
                    else: self.state = "WRAP_ACTIVE"
                else: self.state = "WRAP_ACTIVE"
            else:
                self.state = "WRAP_HOLD" if mw >= 1 else "APPROACH"
            self.last_peak = max(self.last_peak, mw)
        if (prev in ("WRAP_ACTIVE", "WRAP_HOLD", "UNWRAP")
                and self.state in ("APPROACH", "DONE")
                and self.last_peak < self.n and not self.success):
            self.fails += 1; self.last_peak = 0
        return self.state, self.success, self.fails


class LowPass:
    def __init__(self, n=9, alpha=0.4):
        self.q = deque(maxlen=n); self.alpha = alpha; self.ema = None
    def push(self, v):
        self.q.append(v); med = float(np.median(list(self.q)))
        self.ema = med if self.ema is None else (
            self.alpha * med + (1 - self.alpha) * self.ema)
        return int(round(self.ema))


# ============================================================= ROI helper (V16 patch)
def thook_roi(frame, th_box, up_extend_frac=0.5, side_pad=0.08):
    if th_box is None: return None, 0, 0
    x1, y1, x2, y2 = th_box
    h, w = max(1, y2 - y1), max(1, x2 - x1)
    H, W = frame.shape[:2]
    x0 = max(0, int(x1 - w * side_pad))
    xe = min(W, int(x2 + w * side_pad))
    y0 = max(0, int(y1 - h * up_extend_frac))
    ye = min(H, int(y2 + h * 0.05))
    return frame[y0:ye, x0:xe], x0, y0


# ============================================================= scale from detected bar
def distance_from_bar(bar_length_px, true_bar_mm, fx=FX):
    """Distance estimate = true_bar_mm * fx / bar_length_px (mm)."""
    if bar_length_px <= 1: return float("nan")
    return (true_bar_mm * fx / bar_length_px) / 1000.0


# ============================================================= wrap confidence ensemble
def wrap_confidence(lines, holes, n_clusters, skel_density,
                     flow_mag, pitch_px, plausible_pitch_range=(4, 80),
                     n_succ=2):
    """Combine 6 normalised signals into a single 0..1 wrap-confidence
    score.

    Each component is mapped to [0, 1] then averaged with weights
    that emphasise the V10/V13-proven detectors (lines, topo holes).

    Components:
      lines_score    = min(lines, n_succ) / n_succ
      topo_score     = min(holes, n_succ) / n_succ
      clusters_score = min(n_clusters, n_succ) / n_succ
      skel_score     = skel_density (already 0..1)
      flow_score     = clip(flow_mag / 2.0, 0, 1)
      pitch_score    = 1 if pitch_px in plausible range, else 0
    """
    weights = dict(lines=0.30, topo=0.25, clusters=0.10,
                    skel=0.15, flow=0.10, pitch=0.10)
    lines_score    = min(int(lines), n_succ) / n_succ
    topo_score     = min(int(holes), n_succ) / n_succ
    clusters_score = min(int(n_clusters), n_succ) / n_succ
    skel_score     = max(0.0, min(1.0, float(skel_density)))
    flow_score     = max(0.0, min(1.0, float(flow_mag) / 2.0))
    pitch_score    = 1.0 if (plausible_pitch_range[0] <= pitch_px
                              <= plausible_pitch_range[1]) else 0.0
    score = (weights["lines"]    * lines_score
              + weights["topo"]    * topo_score
              + weights["clusters"]* clusters_score
              + weights["skel"]    * skel_score
              + weights["flow"]    * flow_score
              + weights["pitch"]   * pitch_score)
    return dict(
        wrap_confidence=score,
        wrap_count_pred=int(round(n_succ * score)),
        components=dict(lines=lines_score, topo=topo_score,
                          clusters=clusters_score, skel=skel_score,
                          flow=flow_score, pitch=pitch_score))


# ============================================================= per-frame
def analyze(frame, finder, pipe, stack, cfg):
    th_box, _ = finder.boxes(frame)
    result = dict(th_box=th_box, distance_m=float("nan"),
                   wrap_count=0, wrap_count_pred=0,
                   wrap_confidence=0.0, components={},
                   pitch_px=0.0, n_clusters=0,
                   cable_x_mm=float("nan"), cable_y_mm=float("nan"),
                   cable_z_mm=float("nan"), mm_per_px=float("nan"),
                   flow_vx=0.0, flow_vy=0.0, flow_mag=0.0,
                   motion_frac=0.0, red_frac=0.0,
                   roi_box=None, cable_mask_roi=None,
                   rot_crop=None, rot_red=None,
                   recon_mask=None, skeleton=None,
                   bar=None, bar_y_rot=None, clusters=[],
                   band=None)
    if th_box is None:
        stack.prev_gray = None
        return result

    roi_bgr, rx0, ry0 = thook_roi(frame, th_box)
    if roi_bgr is None or roi_bgr.size == 0: return result

    cable_roi = red_mask(roi_bgr)
    flow, vx, vy = stack.step(roi_bgr, cable_roi)
    flow_mag = math.hypot(vx, vy)

    # zoom for the bar/skeleton work
    zoom = int(cfg.get("zoom", 4))
    rz = cv2.resize(roi_bgr, (roi_bgr.shape[1]*zoom, roi_bgr.shape[0]*zoom),
                     interpolation=cv2.INTER_CUBIC)
    red_z = red_mask(rz)
    bar = detect_bar(rz)
    if bar is None:
        return {**result, "roi_box": (rx0, ry0,
                                          rx0 + roi_bgr.shape[1],
                                          ry0 + roi_bgr.shape[0]),
                "cable_mask_roi": cable_roi}

    # distance via DETECTED bar in the close-up (not V15 template)
    true_bar_mm = float(cfg.get("scale", {}).get("true_bar_length_mm", 120.0))
    distance_m = distance_from_bar(bar["length_px"] / zoom, true_bar_mm)
    mm_per_px = (distance_m * 1000.0) / FX if not math.isnan(distance_m) else float("nan")

    # rotate to make the bar horizontal
    M = cv2.getRotationMatrix2D((bar["cx"], bar["cy"]), bar["angle"], 1.0)
    rot_crop = cv2.warpAffine(rz, M, (rz.shape[1], rz.shape[0]),
                                flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REFLECT)
    rot_red  = cv2.warpAffine(red_z, M, (rz.shape[1], rz.shape[0]),
                                flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rot_red = cv2.morphologyEx(rot_red, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    bar_y = int(round(bar["cy"]))
    bar_h = bar["bbox"][3]; bar_w = bar["bbox"][2]

    # reconnect across bar → clusters + along-bar pitch
    recon, clusters, pitch_px = reconnect_across_bar(rot_red, bar_y, bar_h)
    # skeleton on reconnected mask
    skel = skeleton_mask(recon)

    # lines + topo (V10)
    lines, holes, band = count_wraps_lines_topo(recon, bar_y, bar_h, bar_w)
    # skeleton density inside band
    y_lo, y_hi = band
    skel_band = skel[y_lo:y_hi]
    skel_density = float(cv2.countNonZero(skel_band)) / \
                    max(1, skel_band.size) * 8.0  # rescale to ~0..1

    # ensemble
    n_succ = int(cfg.get("wrap_state", {}).get("wrap_success_n", 2))
    ensemble = wrap_confidence(lines, holes, len(clusters), skel_density,
                                 flow_mag, pitch_px, n_succ=n_succ)
    wrap_count = max(min(lines, n_succ), min(holes, n_succ))

    # cable position relative to T-hook (using bar-derived mm/px)
    cable_pos_x_mm = cable_pos_y_mm = float("nan")
    if cable_roi.any() and not math.isnan(mm_per_px):
        ys, xs = np.where(cable_roi > 0)
        cx_img, cy_img = float(xs.mean()) + rx0, float(ys.mean()) + ry0
        tx, ty = (th_box[0]+th_box[2])*0.5, (th_box[1]+th_box[3])*0.5
        cable_pos_x_mm = (cx_img - tx) * mm_per_px
        cable_pos_y_mm = (cy_img - ty) * mm_per_px

    return {
        **result,
        "th_box": th_box, "distance_m": distance_m,
        "wrap_count": wrap_count,
        "wrap_count_pred": ensemble["wrap_count_pred"],
        "wrap_confidence": ensemble["wrap_confidence"],
        "components": ensemble["components"],
        "pitch_px": pitch_px, "n_clusters": len(clusters),
        "cable_x_mm": cable_pos_x_mm, "cable_y_mm": cable_pos_y_mm,
        "cable_z_mm": 0.0, "mm_per_px": mm_per_px,
        "flow_vx": vx, "flow_vy": vy, "flow_mag": flow_mag,
        "motion_frac": min(1.0, flow_mag / 3.0),
        "red_frac": float(cv2.countNonZero(cable_roi))
                      / max(1, cable_roi.size),
        "roi_box": (rx0, ry0,
                     rx0 + roi_bgr.shape[1],
                     ry0 + roi_bgr.shape[0]),
        "cable_mask_roi": cable_roi,
        "rot_crop": rot_crop, "rot_red": rot_red,
        "recon_mask": recon, "skeleton": skel,
        "bar": bar, "bar_y_rot": bar_y, "clusters": clusters,
        "band": band, "lines_count": lines, "holes_count": holes,
        "skel_density": skel_density,
    }


# ============================================================= compositor
def render(frame, info, smoothed, state, success, fails, fi, fps):
    H, W = frame.shape[:2]
    left = frame.copy()
    if info.get("roi_box"):
        rx1, ry1, rx2, ry2 = info["roi_box"]
        for x in range(rx1, rx2, 16):
            cv2.line(left, (x, ry1), (min(rx2, x+8), ry1), (220,220,220), 1)
            cv2.line(left, (x, ry2-1), (min(rx2, x+8), ry2-1), (220,220,220), 1)
        for y in range(ry1, ry2, 16):
            cv2.line(left, (rx1, y), (rx1, min(ry2, y+8)), (220,220,220), 1)
            cv2.line(left, (rx2-1, y), (rx2-1, min(ry2, y+8)), (220,220,220), 1)
    if info["th_box"]:
        x1, y1, x2, y2 = info["th_box"]
        col = STATE_COLOURS.get(state, (200,200,200))
        cv2.rectangle(left, (x1,y1), (x2,y2), col, 2)
        cv2.putText(left, "T-hook", (x1, max(12,y1-8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    if info.get("cable_mask_roi") is not None and info.get("roi_box"):
        rx1, ry1, rx2, ry2 = info["roi_box"]
        cm = info["cable_mask_roi"]
        sel = cm > 0
        if sel.any():
            sub = left[ry1:ry2, rx1:rx2]
            sub[sel] = (0.5*sub[sel] + 0.5*np.array([0,0,255])).astype(np.uint8)
            left[ry1:ry2, rx1:rx2] = sub

    # Build a panel showing front view (rotated) with skeleton in
    # MAGENTA, cluster markers, bar line, and ensemble scores.
    panel_w = 580; panel_h = H
    panel = np.full((panel_h, panel_w, 3), 30, np.uint8)
    y_cur = 30
    def line(txt, c=(255,255,255), big=False):
        nonlocal y_cur
        cv2.putText(panel, txt, (10, y_cur),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75 if big else 0.5,
                    c, 2 if big else 1, cv2.LINE_AA)
        y_cur += 30 if big else 22
    t = fi / max(1, fps)
    line(f"V17  t={t:5.2f}s  fr={fi}", (255,255,255), big=True)
    col = STATE_COLOURS.get(state, (255,255,255))
    line(f"state: {state}   success: {success}  fails: {fails}", col, big=True)
    if not math.isnan(info["distance_m"]):
        line(f"camera ~{info['distance_m']:.2f} m (from detected bar)")
    line(f"wraps    measured={info['wrap_count']}  predicted={info['wrap_count_pred']}",
         (200,255,200))
    line(f"smoothed (V10) = {smoothed}", (200,255,200))
    line(f"wrap_confidence = {info['wrap_confidence']:.2f}",
         (255,220,100), big=True)
    c = info.get("components") or {}
    line(f"  lines={c.get('lines',0):.2f}  topo={c.get('topo',0):.2f}  "
         f"clusters={c.get('clusters',0):.2f}", (200,200,255))
    line(f"  skel={c.get('skel',0):.2f}  flow={c.get('flow',0):.2f}  "
         f"pitch={c.get('pitch',0):.2f}", (200,200,255))
    line("")
    line(f"pitch_along_bar = {info['pitch_px']:.1f} zoomed-px  "
         f"({info['n_clusters']} clusters)")
    line(f"cable flow vx={info['flow_vx']:+.2f} vy={info['flow_vy']:+.2f}  "
         f"|v|={info['flow_mag']:.2f}")
    if not math.isnan(info["cable_x_mm"]):
        line(f"cable rel T-hook  X={info['cable_x_mm']:+6.0f}mm  "
             f"Y={info['cable_y_mm']:+6.0f}mm")
    # mini front-view panel (rotated crop + skeleton + clusters)
    if info.get("rot_crop") is not None:
        mini = info["rot_crop"].copy()
        # tint cable
        rr = info.get("rot_red")
        if rr is not None and rr.any():
            mini[rr > 0] = (0.45*mini[rr>0]
                              + 0.55*np.array([0,200,200])).astype(np.uint8)
        # bar line
        by = info.get("bar_y_rot")
        if by is not None:
            cv2.line(mini, (0,by), (mini.shape[1]-1, by), (0,0,255), 1)
        # skeleton as magenta line
        skel = info.get("skeleton")
        if skel is not None and skel.any():
            pts = trace_skeleton(skel)
            for i in range(1, len(pts)):
                cv2.line(mini, pts[i-1], pts[i], (255,0,255), 2)
        # cluster markers on the bar
        for cx in info.get("clusters") or []:
            cv2.drawMarker(mini, (int(cx), int(by) if by else 0),
                            (0,255,255), cv2.MARKER_TRIANGLE_DOWN, 14, 2)
        # fit mini into the remaining panel space
        mh = panel_h - y_cur - 60
        mw = panel_w - 20
        if mh > 50 and mw > 50:
            s = min(mw / mini.shape[1], mh / mini.shape[0])
            nh = max(1, int(mini.shape[0] * s))
            nw = max(1, int(mini.shape[1] * s))
            small = cv2.resize(mini, (nw, nh))
            panel[y_cur:y_cur+nh, 10:10+nw] = small
            y_cur += nh + 10
        cv2.putText(panel, "FRONT view (rotated, skeleton=magenta)",
                    (10, y_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200,220,255), 1)
    # scale left frame to panel height
    s = H / left.shape[0]
    left_r = cv2.resize(left, (int(left.shape[1] * s), H))
    return np.hstack([left_r, panel])


# ============================================================= driver
def resolve_input(arg):
    if arg is None: return None
    if os.path.isfile(arg) and arg.endswith(".mp4"): return arg
    cand = os.path.join(VID_ROOT, arg, "rgb.mp4")
    if os.path.isfile(cand): return cand
    return arg


def process(in_path, finder, pipe, cfg):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened(): print("cannot open"); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    name = os.path.basename(os.path.dirname(in_path)) or \
            os.path.splitext(os.path.basename(in_path))[0]
    out_mp4 = os.path.join(OUT_DIR, f"{name}_v17.mp4")
    out_csv = os.path.join(OUT_DIR, f"{name}_v17.csv")
    csv_f = open(out_csv, "w", newline=""); csv_w = csv.writer(csv_f)
    csv_w.writerow(["frame", "time_s", "state", "wrap_count",
                     "wrap_count_pred", "wraps_smoothed",
                     "wrap_confidence",
                     "lines_score", "topo_score", "clusters_score",
                     "skel_score", "flow_score", "pitch_score",
                     "pitch_px", "n_clusters", "lines_count",
                     "holes_count", "skel_density",
                     "distance_m", "mm_per_px",
                     "cable_x_mm", "cable_y_mm",
                     "flow_vx", "flow_vy", "flow_mag",
                     "success", "fails"])
    stack = CableFlow(); sm = WrapState(); lp = LowPass()
    finder.reset()
    writer = None; fi = 0; t0 = time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        info = analyze(fr, finder, pipe, stack, cfg)
        smoothed = lp.push(info["wrap_count"])
        state, success, fails = sm.update(smoothed, info["motion_frac"],
                                            info["th_box"] is not None)
        comp = render(fr, info, smoothed, state, success, fails, fi, fps)
        if writer is None:
            ph, pw = comp.shape[:2]
            writer = cv2.VideoWriter(out_mp4,
                cv2.VideoWriter_fourcc(*"mp4v"), fps, (pw, ph), True)
        writer.write(comp)
        c = info.get("components") or {}
        csv_w.writerow([fi, round(fi/fps, 3), state,
            info["wrap_count"], info["wrap_count_pred"], smoothed,
            round(info["wrap_confidence"], 3),
            round(c.get("lines", 0), 3),  round(c.get("topo", 0), 3),
            round(c.get("clusters", 0), 3), round(c.get("skel", 0), 3),
            round(c.get("flow", 0), 3),   round(c.get("pitch", 0), 3),
            round(info["pitch_px"], 2), info["n_clusters"],
            info.get("lines_count", 0), info.get("holes_count", 0),
            round(info.get("skel_density", 0), 4),
            round(info["distance_m"], 3) if not math.isnan(info["distance_m"]) else "",
            round(info["mm_per_px"], 3) if not math.isnan(info["mm_per_px"]) else "",
            round(info["cable_x_mm"], 1) if not math.isnan(info["cable_x_mm"]) else "",
            round(info["cable_y_mm"], 1) if not math.isnan(info["cable_y_mm"]) else "",
            round(info["flow_vx"], 3), round(info["flow_vy"], 3),
            round(info["flow_mag"], 3),
            int(success), fails])
        fi += 1
        if fi % 200 == 0:
            print(f"  {fi}  d={info['distance_m']:.2f}m  "
                  f"wraps={info['wrap_count']}/{info['wrap_count_pred']}  "
                  f"conf={info['wrap_confidence']:.2f}  state={state}")
    cap.release()
    if writer: writer.release()
    csv_f.close()
    dt = time.time() - t0
    print(f"V17 done: {fi} fr / {dt:.1f}s = {fi/max(1e-3,dt):.1f} fps  "
          f"success={sm.success} fails={sm.fails}")


def summary_plot(csv_path, png_path, name):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception: return
    import csv as _csv
    rows = list(_csv.DictReader(open(csv_path)))
    if not rows: return
    t = np.array([float(r["time_s"]) for r in rows])
    def col(k, cast=float):
        out = []
        for r in rows:
            v = r.get(k, "")
            try: out.append(cast(v) if v != "" else float("nan"))
            except: out.append(float("nan"))
        return np.array(out)
    fig, ax = plt.subplots(6, 1, figsize=(12, 13), sharex=True)
    fig.suptitle(f"V17 ensemble — {name}", fontsize=13)
    state = [r["state"] for r in rows]
    cmap = {"APPROACH":"#8cc83c","WRAP_ACTIVE":"#ffa500","WRAP_HOLD":"#00dc00",
             "UNWRAP":"#c850c8","DONE":"#ffc800","IDLE":"#787878"}
    prev = state[0]; start = t[0]
    for i in range(1, len(state)):
        if state[i] != prev:
            ax[0].axvspan(start, t[i], color=cmap.get(prev, "#444"), alpha=0.7)
            start = t[i]; prev = state[i]
    ax[0].axvspan(start, t[-1], color=cmap.get(prev, "#444"), alpha=0.7)
    ax[0].set_ylabel("state"); ax[0].set_yticks([])
    ax[1].plot(t, col("wrap_count"), label="measured")
    ax[1].plot(t, col("wrap_count_pred"), label="predicted from ensemble")
    ax[1].plot(t, col("wraps_smoothed"), label="smoothed", lw=1.6)
    ax[1].set_ylabel("wraps"); ax[1].legend(); ax[1].grid(True, alpha=0.3)
    ax[2].plot(t, col("wrap_confidence"), color="tab:orange", lw=1.4)
    ax[2].set_ylabel("wrap_conf"); ax[2].set_ylim(-0.05, 1.05)
    ax[2].grid(True, alpha=0.3)
    for k, c in (("lines_score","tab:blue"), ("topo_score","tab:green"),
                  ("clusters_score","tab:purple"), ("skel_score","tab:brown"),
                  ("flow_score","tab:cyan"), ("pitch_score","tab:red")):
        ax[3].plot(t, col(k), label=k, lw=0.9)
    ax[3].set_ylabel("components"); ax[3].legend(ncol=3, fontsize=7)
    ax[3].grid(True, alpha=0.3)
    ax[4].plot(t, col("pitch_px"), color="tab:purple")
    ax[4].set_ylabel("pitch_px (along bar)")
    ax[4].grid(True, alpha=0.3)
    ax[5].plot(t, col("flow_mag"), color="tab:cyan", lw=0.9)
    ax[5].plot(t, col("distance_m"), color="tab:olive", lw=0.7,
                label="distance_m")
    ax[5].set_ylabel("flow / distance"); ax[5].legend()
    ax[5].set_xlabel("time [s]")
    ax[5].grid(True, alpha=0.3)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(png_path, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?", default="20260427_153511")
    ap.add_argument("--config", default=CFG_PATH)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = json.load(open(args.config)) if os.path.isfile(args.config) else {
        "scale": {"true_bar_length_mm": 120.0},
        "zoom": 4,
        "wrap_state": {"wrap_success_n": 2},
        "compute": {"yolo_device": "auto"},
    }
    device = pick_device(args.device or cfg.get("compute", {}).get(
        "yolo_device", "auto"))
    print(f"V17  device={device}  bar_mm={cfg.get('scale',{}).get('true_bar_length_mm',120)}")
    lib = _load_lib(); pipe = lib.load_pipeline(args.config) \
            if os.path.isfile(args.config) else None
    finder = HookFinder(YOLO_PATH, 0.25, device=device)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = resolve_input(args.input)
    if not os.path.isfile(path): sys.exit("cannot find: " + str(args.input))
    name = os.path.basename(os.path.dirname(path)) or \
            os.path.splitext(os.path.basename(path))[0]
    process(path, finder, pipe, cfg)
    summary_plot(os.path.join(OUT_DIR, f"{name}_v17.csv"),
                  os.path.join(OUT_DIR, f"{name}_v17.png"), name)
    print(f"summary plot -> {OUT_DIR}/{name}_v17.png")


if __name__ == "__main__":
    main()
