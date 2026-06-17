"""V16 — T-hook-as-feature, view classifier, cable-only optical flow, 3-D
cable locator. Works on any 2-D camera (RGB / IR / webcam) given the
realsense YOLO model + the V15 3-D template.

The user's last spec:
  • "find the t-hook, make it like feature, can run in other 2d cams"
        → load V15's depth-derived 3-D template once; on every new
          frame, project the template under the observed YOLO box to
          fit the viewing angle. The template carries the *known*
          bar length (~1.1 m), post height (~220 mm), pickup offset.
  • "classify where the front (same as V9) and the side (other 90 deg)"
        → from the observed bar-width-in-pixels vs the V15 known
          bar-mm, estimate viewing angle around the vertical:
              ratio = observed_apparent_length / V15_bar_length_mm
                       × focal_length / depth_estimate
          ratio ≈ 1.0 → front (camera perpendicular to the bar's axis)
          ratio < 0.5 → side (camera looking along the bar)
          everything between → "angled" (interpolated label)
  • "know the optical flow that real cable move"
        → Farneback flow restricted to the red+IR cable mask. We
          output a single (vx, vy) cable motion vector per frame
          plus its magnitude — that's the *real* cable motion.
  • "find the relative of t-hook and cable"
        → Cable's centroid pixel - T-hook bbox centre pixel
          (image-space). Converted to mm using the
          mm-per-pixel scale from the V15 template.
  • "find warping count"
        → V10's wrap counter (lines + topology holes) parameterised
          by the detected view.
  • "find where the cable in 3D space by the camera"
        → Use the T-hook as a known-size feature: solvePnP-style
          single-feature distance estimate, then scale image
          positions to world mm. Without depth we can only get X,Y
          relative to T-hook + a coarse Z; documented honestly.

Files:
    wrap_analyzer_v16.py    THIS — main per-frame analyser
    analyzer_config.json    config (template JSON path, intrinsics)
    outputs/
      <NAME>_v16.mp4        composite per frame
      <NAME>_v16.csv        per-frame metrics including view label,
                             cable_flow_vx/vy, cable_pos_rel_mm,
                             cable_3d_x/y/z_mm
      <NAME>_v16.png        summary plot

Usage (conda env: intern_muroranIT_py312):
    python wrap_analyzer_v16.py 20260427_152214
    python wrap_analyzer_v16.py /path/rgb.mp4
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
_V15    = os.path.join(_INTERN, "realsense", "2026_05_29", "v15")
LIB_FILE  = os.path.join(_V7, "analyzer_pipeline_lib.py")
VID_ROOT  = os.path.join(_INTERN, "videos", "realsense", "recordings")
YOLO_PATH = os.path.join(_INTERN, "models", "drone_t_hook.pt")
CFG_PATH  = os.path.join(_HERE, "analyzer_config.json")
OUT_DIR   = os.path.join(_HERE, "outputs")

# RealSense D435i intrinsics for the 640x480 colour stream
FX = 615.0; FY = 615.0; CX = 320.0; CY = 240.0

THOOK_NAME = "muroranIT_t-hook"
DRONE_NAME = "crazyfile-drone"
PLAUS_MAX  = 2

VIEW_COLOURS = {
    "FRONT":   (40, 200, 40),
    "SIDE":    (200, 80, 200),
    "ANGLED":  (40, 180, 220),
    "UNKNOWN": (140, 140, 140),
}
STATE_COLOURS = {
    "IDLE": (120, 120, 120), "APPROACH": (140, 200, 60),
    "WRAP_ACTIVE": (0, 165, 255), "WRAP_HOLD": (0, 220, 0),
    "UNWRAP": (200, 80, 200), "DONE": (255, 200, 0),
}


# ============================================================= T-hook feature template
class ThookTemplate:
    """The known T-hook dimensions, loaded from V15's depth fit.

    These are physical truths the camera doesn't need to re-discover:
        bar_length_mm        — long cross-arm of the rig
        post_height_mm       — vertical post above the bars
        pickup_offset_mm     — pickup ball offset from the post's
                                geometric centre (x, y)

    The template can predict apparent geometry at a given distance
    and viewing yaw, so any new camera frame can compare its observed
    YOLO box against the template to estimate where the camera is
    relative to the T-hook.
    """
    def __init__(self, bar_length_mm=1100, post_height_mm=220,
                 pickup_offset_mm=(0, 0, 200), source="default"):
        self.bar_length_mm = float(bar_length_mm)
        self.post_height_mm = float(post_height_mm)
        self.pickup_offset_mm = tuple(float(v) for v in pickup_offset_mm)
        self.source = source

    @classmethod
    def from_v15_models(cls, glob_pattern):
        models = sorted(glob.glob(glob_pattern))
        bars, posts, pickups = [], [], []
        for p in models:
            try:
                m = json.load(open(p))
                if m.get("bar_lengths_mm"):
                    bars.append(max(m["bar_lengths_mm"]))
                if m.get("post") and m["post"].get("height_mm"):
                    posts.append(m["post"]["height_mm"])
                if m.get("pickup"):
                    pickups.append((m["pickup"].get("x_mm", 0),
                                     m["pickup"].get("y_mm", 0),
                                     m["pickup"].get("z_mm", 200)))
            except Exception:
                continue
        if not bars:
            return cls(source="default (no v15 models found)")
        # use the median across recordings (the two closer baselines
        # agree at ~1.1 m / 220 mm; further baselines pick up the
        # workshop frame so we de-weight outliers)
        return cls(bar_length_mm=float(np.median(bars)),
                    post_height_mm=float(np.median(posts) if posts else 220),
                    pickup_offset_mm=tuple(np.median(pickups, axis=0))
                                       if pickups else (0, 0, 200),
                    source=f"v15 fit over {len(bars)} recordings "
                            f"(median bar)")

    def predicted_apparent_width_px(self, distance_m, yaw_deg, fx=FX):
        """Predicted width in pixels of the bar as seen from a camera
        at `distance_m` and yawed by `yaw_deg` around the world Z."""
        true_w_mm = self.bar_length_mm * abs(math.cos(math.radians(yaw_deg)))
        return true_w_mm * fx / (distance_m * 1000.0)

    def estimate_yaw_deg(self, observed_w_px, distance_m, fx=FX):
        """Inverse of the above: from observed width, infer yaw.

        cos(yaw) = observed_w_px * distance_mm / (bar_length_mm * fx)

        Clamped to [0, 90]; we don't disambiguate +yaw / -yaw without
        more constraints."""
        cos_yaw = (observed_w_px * distance_m * 1000.0
                    / (self.bar_length_mm * fx))
        cos_yaw = max(0.0, min(1.0, cos_yaw))
        return math.degrees(math.acos(cos_yaw))

    def mm_per_pixel(self, distance_m, fx=FX):
        return (distance_m * 1000.0) / fx


# ============================================================= view classifier
def classify_view(yolo_box, template, distance_estimate_m,
                   front_yaw_max=22.0, side_yaw_min=68.0):
    """Classify the camera's view of the T-hook.

    Args:
        yolo_box: (x1, y1, x2, y2) of T-hook in image.
        template: ThookTemplate.
        distance_estimate_m: from RealSense depth average OR from
            template-fit (this function uses an iterative consistency
            check below).
    Returns:
        dict(label, yaw_deg, distance_m, bar_apparent_px, confidence)
    """
    if yolo_box is None:
        return dict(label="UNKNOWN", yaw_deg=float("nan"),
                     distance_m=float("nan"), bar_apparent_px=0,
                     confidence=0.0)
    x1, y1, x2, y2 = yolo_box
    w_obs = float(x2 - x1)
    # The YOLO box width includes the pickup + cable; the bar's
    # apparent width is roughly the YOLO box width (slightly larger
    # in practice, accept ~10 % slop).
    yaw_deg = template.estimate_yaw_deg(w_obs, distance_estimate_m)
    if yaw_deg <= front_yaw_max:
        label = "FRONT"; conf = 1.0 - (yaw_deg / front_yaw_max) * 0.4
    elif yaw_deg >= side_yaw_min:
        label = "SIDE"
        conf = 0.6 + ((yaw_deg - side_yaw_min) / (90.0 - side_yaw_min)) * 0.4
    else:
        label = "ANGLED"
        # confidence is highest at 45° (clearly an angle, not
        # ambiguous near a boundary)
        d_from_45 = abs(yaw_deg - 45)
        conf = max(0.3, 1.0 - d_from_45 / 22.0)
    return dict(label=label, yaw_deg=float(yaw_deg),
                 distance_m=float(distance_estimate_m),
                 bar_apparent_px=float(w_obs),
                 confidence=float(min(1.0, max(0.0, conf))))


def distance_from_template(yolo_box, template, fx=FX):
    """Reverse the apparent-width equation under the assumption
    yaw=0 (front view) to get a distance estimate. This is the
    self-consistent guess we feed back into `classify_view` to
    refine yaw. Two iterations is enough."""
    if yolo_box is None: return 1.0
    x1, _, x2, _ = yolo_box
    w_obs = max(1.0, float(x2 - x1))
    return (template.bar_length_mm * fx) / (w_obs * 1000.0)


# ============================================================= colour masks (V10 carry)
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


# ============================================================= cable optical flow
class CableFlow:
    """Cable-only optical flow, restricted to the T-hook ROI.

    Computes Farneback flow on greyscale of a CROPPED region of
    interest (T-hook YOLO box + small upward extension for the cable
    approach), then restricts it to the cable mask pixels inside
    that ROI. The average vector inside the mask is the *real cable
    motion* — bare-greyscale flow over the full frame would capture
    every background pixel (drone moving in the distance, lights
    flickering, etc.), washing out the signal.

    The 'prev' state is kept PER ROI shape so a sudden box-size
    change doesn't poison the flow estimate.
    """
    def __init__(self):
        self.prev_gray = None
    def step(self, bgr_roi, cable_mask_roi):
        if bgr_roi is None or bgr_roi.size == 0:
            self.prev_gray = None
            return None, 0.0, 0.0
        gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray
            return None, 0.0, 0.0
        flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray, None,
            0.5, 2, 15, 2, 5, 1.1, 0)
        self.prev_gray = gray
        if cable_mask_roi is None or not cable_mask_roi.any():
            return flow, 0.0, 0.0
        sel = cable_mask_roi > 0
        vx = float(flow[..., 0][sel].mean()) if sel.any() else 0.0
        vy = float(flow[..., 1][sel].mean()) if sel.any() else 0.0
        return flow, vx, vy


# ============================================================= 3-D cable locator (using T-hook as scale)
def locate_cable_3d(cable_mask, thook_box, distance_m, template,
                     yaw_deg):
    """Estimate cable position in mm relative to the T-hook.

    With only a single 2-D camera and the T-hook as the only
    known-size feature, we can recover the cable's X, Y in mm
    (image-plane) but only a *coarse* Z (depth relative to T-hook).
    Z is set to zero unless the yaw classification is FRONT (in
    which case wraps are around the bar so Z ≈ 0 by definition).

    Returns: dict(cx_mm, cy_mm, cz_mm) relative to T-hook centre,
    or None if no cable.
    """
    if cable_mask is None or thook_box is None: return None
    ys, xs = np.where(cable_mask > 0)
    if len(xs) == 0: return None
    # cable centroid in image px
    cx_img, cy_img = float(xs.mean()), float(ys.mean())
    # T-hook centre in image px
    x1, y1, x2, y2 = thook_box
    tx, ty = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    # offset in pixels
    dx_px = cx_img - tx
    dy_px = cy_img - ty
    # mm per pixel at the T-hook's distance
    mm_per_px = template.mm_per_pixel(distance_m)
    cx_mm = dx_px * mm_per_px
    cy_mm = dy_px * mm_per_px
    # Z = 0 for FRONT views (cable wraps lie in the bar's plane);
    # for SIDE views Z is undetermined without more info.
    cz_mm = 0.0 if abs(yaw_deg) <= 22 else float("nan")
    return dict(cx_mm=cx_mm, cy_mm=cy_mm, cz_mm=cz_mm,
                 mm_per_px=mm_per_px,
                 image_xy=(cx_img, cy_img),
                 thook_image_xy=(tx, ty))


# ============================================================= bar detection (V7 carry, slimmed)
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
                     int(length), 15)}


def count_wraps_front(rot_mask, bar_y, bar_h, bar_w):
    """V10's wrap counter (lines+topo)."""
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
    lines = min(len(runs), PLAUS_MAX)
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
    return int(max(lines, min(holes, PLAUS_MAX)))


# ============================================================= state machine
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
            self.state = "WRAP_ACTIVE" if mm >= 0.05 else "WRAP_HOLD"
            self.last_peak = max(self.last_peak, mw)
        if (prev in ("WRAP_ACTIVE", "WRAP_HOLD", "UNWRAP")
                and self.state in ("APPROACH", "DONE")
                and self.last_peak < self.n and not self.success):
            self.fails += 1; self.last_peak = 0
        return self.state, self.success, self.fails


# ============================================================= per-frame
def _thook_roi(frame, th_box, up_extend_frac=0.5, side_pad=0.08):
    """Crop the frame to the T-hook ROI.

    We extend the YOLO bbox UPWARD by `up_extend_frac × bbox_h` to
    keep the cable approach to the drone visible, and add a small
    side padding for the cable curving in/out. EVERYTHING below
    (red mask, optical flow, cable centroid) is computed inside
    this ROI — so noise from background red tape, drone movement
    elsewhere in the frame, ambient lighting flicker, etc. cannot
    leak into the metrics.

    Returns: (roi_bgr, x0, y0) — the cropped image and the
    top-left offset in the original frame's pixel coordinates.
    """
    if th_box is None: return None, 0, 0
    x1, y1, x2, y2 = th_box
    h_box = max(1, y2 - y1); w_box = max(1, x2 - x1)
    H, W = frame.shape[:2]
    x0 = max(0, int(x1 - w_box * side_pad))
    x_end = min(W, int(x2 + w_box * side_pad))
    y0 = max(0, int(y1 - h_box * up_extend_frac))
    y_end = min(H, int(y2 + h_box * 0.05))
    return frame[y0:y_end, x0:x_end], x0, y0


def analyze(frame, finder, pipe, template, stack, cfg):
    th_box, _ = finder.boxes(frame)
    result = dict(th_box=th_box, view="UNKNOWN", yaw_deg=float("nan"),
                   distance_m=float("nan"), wrap_count=0,
                   cable_pos=None,
                   flow_vx=0.0, flow_vy=0.0, flow_mag=0.0,
                   motion_frac=0.0, red_frac=0.0,
                   roi_box=None, cable_mask_roi=None)
    # If no T-hook, reset flow state and return — refusing to compute
    # noise-dominated values outside the ROI is the whole point of
    # this version.
    if th_box is None:
        stack.prev_gray = None
        return result, None

    roi_bgr, rx0, ry0 = _thook_roi(frame, th_box)
    if roi_bgr is None or roi_bgr.size == 0:
        return result, None

    # red mask + optical flow ONLY inside the ROI
    cable_roi = red_mask(roi_bgr)
    flow, vx, vy = stack.step(roi_bgr, cable_roi)
    flow_mag = math.hypot(vx, vy)

    # iterative refinement: assume yaw=0 to seed distance,
    # then refine yaw with that distance
    d_seed = distance_from_template(th_box, template)
    view = classify_view(th_box, template, d_seed)
    d_final = max(0.3, d_seed * math.cos(math.radians(view["yaw_deg"])))
    view = classify_view(th_box, template, d_final)

    # locate cable relative to T-hook (work inside ROI then translate
    # back into original-frame pixel coordinates for display)
    cable_loc = None
    if cable_roi.any():
        ys, xs = np.where(cable_roi > 0)
        cx_roi, cy_roi = float(xs.mean()), float(ys.mean())
        cx_img, cy_img = cx_roi + rx0, cy_roi + ry0
        tx, ty = (th_box[0] + th_box[2]) * 0.5, \
                  (th_box[1] + th_box[3]) * 0.5
        mm_per_px = template.mm_per_pixel(view["distance_m"])
        cz_mm = 0.0 if abs(view["yaw_deg"]) <= 22 else float("nan")
        cable_loc = dict(
            cx_mm=(cx_img - tx) * mm_per_px,
            cy_mm=(cy_img - ty) * mm_per_px,
            cz_mm=cz_mm,
            mm_per_px=mm_per_px,
            image_xy=(cx_img, cy_img),
            thook_image_xy=(tx, ty))

    # wrap count: same ROI, zoomed for the bar finder
    wrap_count = 0
    zoom = 4
    if roi_bgr.size > 0:
        roi_z = cv2.resize(roi_bgr,
                            (roi_bgr.shape[1] * zoom,
                             roi_bgr.shape[0] * zoom),
                            interpolation=cv2.INTER_CUBIC)
        red_z = red_mask(roi_z)
        bar = detect_bar(roi_z)
        if bar is not None:
            M = cv2.getRotationMatrix2D((bar["cx"], bar["cy"]),
                                         bar["angle"], 1.0)
            rot = cv2.warpAffine(red_z, M,
                                  (roi_z.shape[1], roi_z.shape[0]),
                                  flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=0)
            rot = cv2.morphologyEx(rot, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
            bar_y = int(round(bar["cy"]))
            wrap_count = count_wraps_front(rot, bar_y,
                                             bar["bbox"][3],
                                             bar["bbox"][2])

    motion_frac = min(1.0, flow_mag / 3.0)
    red_frac = float(cv2.countNonZero(cable_roi)) / max(1, cable_roi.size)
    result.update(view=view["label"], yaw_deg=view["yaw_deg"],
                   distance_m=view["distance_m"], wrap_count=wrap_count,
                   cable_pos=cable_loc, motion_frac=motion_frac,
                   red_frac=red_frac, view_confidence=view["confidence"],
                   flow_vx=vx, flow_vy=vy, flow_mag=flow_mag,
                   roi_box=(rx0, ry0,
                              rx0 + roi_bgr.shape[1],
                              ry0 + roi_bgr.shape[0]),
                   cable_mask_roi=cable_roi)
    return result, flow


# ============================================================= compositor
def make_composite(frame, info, flow, smoothed, state, success, fails,
                    fi, fps, template):
    H, W = frame.shape[:2]
    # base picture with all overlays
    left = frame.copy()
    # First, ROI box (dashed white) — to make explicit that ALL
    # cable analysis only happens inside this box.
    if info.get("roi_box"):
        rx1, ry1, rx2, ry2 = info["roi_box"]
        for x in range(rx1, rx2, 16):
            cv2.line(left, (x, ry1), (min(rx2, x + 8), ry1),
                     (220, 220, 220), 1)
            cv2.line(left, (x, ry2 - 1), (min(rx2, x + 8), ry2 - 1),
                     (220, 220, 220), 1)
        for y in range(ry1, ry2, 16):
            cv2.line(left, (rx1, y), (rx1, min(ry2, y + 8)),
                     (220, 220, 220), 1)
            cv2.line(left, (rx2 - 1, y), (rx2 - 1, min(ry2, y + 8)),
                     (220, 220, 220), 1)
        cv2.putText(left, "analysis ROI", (rx1, max(12, ry1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
    if info["th_box"]:
        x1, y1, x2, y2 = info["th_box"]
        c = VIEW_COLOURS.get(info["view"], (200, 200, 200))
        cv2.rectangle(left, (x1, y1), (x2, y2), c, 2)
        cv2.putText(left, f"T-hook  view={info['view']}",
                    (x1, max(12, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
    # red mask — ONLY paint inside the ROI so background red tape
    # is left visible-but-untinted (it's noise we are deliberately
    # excluding from the metrics).
    if info.get("cable_mask_roi") is not None and info.get("roi_box"):
        rx1, ry1, rx2, ry2 = info["roi_box"]
        cm = info["cable_mask_roi"]
        sel = cm > 0
        if sel.any():
            sub = left[ry1:ry2, rx1:rx2]
            sub[sel] = (0.5 * sub[sel]
                          + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
            left[ry1:ry2, rx1:rx2] = sub
    # cable flow vector — draw at cable centroid
    if info["cable_pos"]:
        cx, cy = info["cable_pos"]["image_xy"]
        tx, ty = info["cable_pos"]["thook_image_xy"]
        cv2.arrowedLine(left, (int(cx), int(cy)),
                         (int(cx + info["flow_vx"] * 20),
                          int(cy + info["flow_vy"] * 20)),
                         (0, 255, 255), 2, tipLength=0.3)
        cv2.line(left, (int(cx), int(cy)), (int(tx), int(ty)),
                  (200, 200, 0), 1)
        cv2.drawMarker(left, (int(cx), int(cy)), (0, 255, 255),
                        cv2.MARKER_CROSS, 14, 2)
    # status box on the side
    box_w = 460
    panel = np.full((H, box_w, 3), 30, np.uint8)
    y = 32
    def line(txt, colour=(255, 255, 255), big=False):
        nonlocal y
        cv2.putText(panel, txt, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75 if big else 0.55, colour,
                    2 if big else 1, cv2.LINE_AA)
        y += (34 if big else 24)
    line(f"V16  t={fi/fps:5.2f}s  fr={fi}", (255, 255, 255), big=True)
    line(f"view: {info['view']}   yaw={info['yaw_deg']:.1f} deg",
         VIEW_COLOURS.get(info["view"], (255, 255, 255)), big=True)
    if not math.isnan(info["distance_m"]):
        line(f"camera ~{info['distance_m']:.2f} m from T-hook")
    line(f"bar template: {template.bar_length_mm:.0f} mm "
         f"({template.source})")
    line("")
    line(f"wrap count: {info['wrap_count']}    smoothed: {smoothed}",
         STATE_COLOURS.get(state, (255, 255, 255)), big=True)
    line(f"state: {state}   success: {success}   fails: {fails}",
         STATE_COLOURS.get(state, (255, 255, 255)))
    line("")
    line(f"cable flow (real): vx={info['flow_vx']:+.2f}  "
         f"vy={info['flow_vy']:+.2f}")
    line(f"  |v|={info['flow_mag']:.2f} px/frame")
    if info["cable_pos"]:
        c = info["cable_pos"]
        line("")
        line("cable relative to T-hook (mm):")
        cz_str = "n/a (need depth)" if math.isnan(c["cz_mm"]) \
                  else f"{c['cz_mm']:+.0f}"
        line(f"  X={c['cx_mm']:+6.0f}  Y={c['cy_mm']:+6.0f}  Z={cz_str}",
             (200, 220, 255))
        line(f"  scale: {c['mm_per_px']:.2f} mm/px @ {info['distance_m']:.2f} m")
    line("")
    line(f"red_frac={info['red_frac']:.4f}  "
         f"motion_frac={info['motion_frac']:.3f}", (180, 180, 180))
    # frame: scale left to fit panel height
    s = H / left.shape[0]
    left_r = cv2.resize(left, (int(left.shape[1] * s), H))
    return np.hstack([left_r, panel])


# ============================================================= driver
class HookFinder:
    """Single-stream YOLO finder (we keep V16 simple — for live
    multi-camera, use V13's dual-stream)."""
    def __init__(self, model_path, conf, device):
        self.conf = conf; self.device = device
        self.model = None
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            try: self.model.to(device)
            except Exception: self.device = "cpu"
            self.names = self.model.names
            print(f"YOLO V16 loaded on {device}")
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
            w = th[2] - th[0]; h = th[3] - th[1]
            self.size_hist.append((w, h))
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


def resolve_input(arg):
    if arg is None: return None
    if os.path.isfile(arg) and arg.endswith(".mp4"): return arg
    cand = os.path.join(VID_ROOT, arg, "rgb.mp4")
    if os.path.isfile(cand): return cand
    return arg


class LowPass:
    def __init__(self, n=9, alpha=0.4):
        self.q = deque(maxlen=n); self.alpha = alpha; self.ema = None
    def push(self, v):
        self.q.append(v); med = float(np.median(list(self.q)))
        self.ema = med if self.ema is None else (
            self.alpha * med + (1 - self.alpha) * self.ema)
        return int(round(self.ema))


def process(in_path, finder, template, cfg):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened(): print("cannot open"); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    name = os.path.basename(os.path.dirname(in_path)) or \
            os.path.splitext(os.path.basename(in_path))[0]
    out_mp4 = os.path.join(OUT_DIR, f"{name}_v16.mp4")
    out_csv = os.path.join(OUT_DIR, f"{name}_v16.csv")
    csv_f = open(out_csv, "w", newline=""); csv_w = csv.writer(csv_f)
    csv_w.writerow(["frame", "time_s", "view", "yaw_deg",
                     "distance_m", "wrap_count", "wraps_smoothed",
                     "state", "success", "fails",
                     "flow_vx", "flow_vy", "flow_mag",
                     "cable_x_mm", "cable_y_mm", "cable_z_mm",
                     "mm_per_px"])
    stack = CableFlow(); sm = WrapState(); lp = LowPass()
    finder.reset()
    writer = None; fi = 0; t0 = time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        info, flow = analyze(fr, finder, None, template, stack, cfg)
        smoothed = lp.push(info["wrap_count"])
        state, success, fails = sm.update(smoothed, info["motion_frac"],
                                            info["th_box"] is not None)
        comp = make_composite(fr, info, flow, smoothed, state,
                                success, fails, fi, fps, template)
        if writer is None:
            ph, pw = comp.shape[:2]
            writer = cv2.VideoWriter(out_mp4,
                cv2.VideoWriter_fourcc(*"mp4v"), fps, (pw, ph), True)
        writer.write(comp)
        c = info["cable_pos"]
        csv_w.writerow([fi, round(fi/fps, 3), info["view"],
            round(info["yaw_deg"], 2) if not math.isnan(info["yaw_deg"]) else "",
            round(info["distance_m"], 3) if not math.isnan(info["distance_m"]) else "",
            info["wrap_count"], smoothed,
            state, int(success), fails,
            round(info["flow_vx"], 3), round(info["flow_vy"], 3),
            round(info["flow_mag"], 3),
            round(c["cx_mm"], 1) if c else "",
            round(c["cy_mm"], 1) if c else "",
            "" if (c is None or math.isnan(c["cz_mm"])) else round(c["cz_mm"], 1),
            round(c["mm_per_px"], 3) if c else ""])
        fi += 1
        if fi % 200 == 0:
            print(f"  {fi}  view={info['view']}  yaw={info['yaw_deg']:.0f}  "
                  f"wraps={info['wrap_count']}  state={state}")
    cap.release()
    if writer: writer.release(); csv_f.close()
    dt = time.time() - t0
    print(f"V16: {fi} fr / {dt:.1f}s = {fi/max(1e-3,dt):.1f} fps  "
          f"success={sm.success} fails={sm.fails}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?", default="20260427_152214")
    ap.add_argument("--config", default=CFG_PATH)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = json.load(open(args.config)) if os.path.isfile(args.config) else {}
    device = pick_device(args.device or cfg.get("compute", {}).get(
        "yolo_device", "auto"))
    template = ThookTemplate.from_v15_models(
        os.path.join(_V15, "outputs", "*_v15_model.json"))
    print(f"template: bar={template.bar_length_mm:.0f}mm "
          f"post={template.post_height_mm:.0f}mm  source={template.source}")
    finder = HookFinder(YOLO_PATH,
        max(0.01, cfg.get("params", {}).get("YOLO_Conf", 25) / 100.0),
        device=device)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = resolve_input(args.input)
    if not os.path.isfile(path): sys.exit("cannot find: " + str(args.input))
    process(path, finder, template, cfg)


if __name__ == "__main__":
    main()
