"""Wrap-state analyzer (1 Jun, V9 front-view edition).

This is V9 (29 May) kept intact and EXTENDED — nothing was removed.
It still loads the vision_analyzer config + auto-generated pipeline lib
every run (see `_load_lib` / `analyzer_config.json`). What 1-Jun adds:

  A. **Front-view (NON-rotated) measurement.** The user analyses the
     raw front view, so wraps + pitch are now measured directly on the
     un-rotated red mask (`frontview_wraps`). Panel 1 shows that raw
     front view; we no longer rotate the image people look at.

  B. **Drape vs. wrap.** When the cable is first laid over the top of
     the T-hook it makes a "2-shape" (two strands hanging) that the old
     crossing counter mistook for 2 wraps. A real wrap *encloses* the
     bar (a closed background hole behind the loop); a drape does not.
     So a wrap is only counted when it encloses the bar; the drape is
     reported as the new state PLACED (wraps=0), never as 2 wraps.

  C. **Per-wrap pitch in the front view** — spacing along the bar
     between consecutive enclosed wraps, reported while WRAP_ACTIVE/HOLD.

  D. **Stronger box low-pass/high-pass.** The front view shook because
     the YOLO box size/position wobbled each frame. `HookFinder` now has
     a slower position EMA, a larger size-median window, and a jitter
     dead-band (high-pass reject of sub-threshold motion) so the crop
     stays still for a human to read. All tunable in `box_stabilizer`.

  E. **Panel 3 skeleton fix.** The skeleton is computed on the rotated
     mask; it used to be drawn on the un-rotated crop, so it never lined
     up. Panel 3 now shows the ROTATED crop (rotated only at display
     time) so the skeleton overlay matches the image.

----------------------------------------------------------------------
Original V9 notes (unchanged):

  1. **Yaw-90 synthetic side view** (NOT a roll-90 image rotation).
     With a single RGB camera and no depth recording we cannot truly
     re-render the scene from a yawed viewpoint; instead we build an
     "axial projection" — for every X position along the bar we
     stack the cable mask above and below the bar into a vertical
     strip, producing a *looking down the bar axis* view that shows
     where wraps sit along the bar's length. This is the analytical
     equivalent of yawing the camera 90° around the world-Z axis
     (camera was originally in world quadrant 4 → +X, −Y → yawing
     90° points it down +Y, looking back at the bar's end-face).

  2. **Skeleton-based pitch and cable centerline**. After zhang-suen
     thinning of the red cable mask we (a) measure the median
     vertical separation between wrap centres on the bar (= wrap
     pitch in zoomed-px), (b) plot the cable centerline on the front
     view, and (c) read off the cable's bar-x position at every
     skeleton row — the side view shows wrap *location*, the pitch
     measure tells you whether the wraps are evenly spaced.

  3. **State machine** with five labelled states tracked per frame:
       APPROACH    — drone near, no wrap yet, low motion
       WRAP_ACTIVE — wrap count rising, motion high
       WRAP_HOLD   — wrap count stable at N (success!)
       UNWRAP      — wrap count falling, motion rising again
       DONE        — wrap count back to 0 after a previous hold
     A separate `success` flag latches True the first time wrap
     count reaches the configured N (default 2). A `failed_attempt`
     counter advances when wrap count comes near N and then drops
     back without ever reaching it.

  4. **Two panels per crop** — kept from V8 but the side view is now
     the yaw-90 axial projection, not the rotated front view.

Usage (conda env: intern_muroranIT_py312):
  python wrap_state_analyzer.py                       # batch
  python wrap_state_analyzer.py 20260427_152214        # single by name
  python wrap_state_analyzer.py /path/rgb.mp4 --zoom 4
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
# Walk up to the 'intern_program' root so this file works no matter how
# deeply the date-folder is nested (V9 lived at .../2026_05_29/v9, this
# 1-Jun edition lives at .../2026_06_01 — one level shallower).
_INTERN = _HERE
while (os.path.basename(_INTERN) != "intern_program"
       and os.path.dirname(_INTERN) != _INTERN):
    _INTERN = os.path.dirname(_INTERN)
# Detection comes from the 2-Jun vision analyzer (adds directional GaussBlur).
# The pipeline lib is regenerated LOCALLY from that GUI's export so we pick up
# its ops without clobbering the shared lib older versions use.
ANALYZER  = os.path.join(_INTERN, "vision_analyzer", "2026_06_02")
LIB_FILE  = os.path.join(_HERE, "analyzer_pipeline_lib.py")
CFG_PATH  = os.path.join(_HERE, "analyzer_config.json")   # GUI-owned: detection
PCFG_PATH = os.path.join(_HERE, "program_config.json")    # program-only logic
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


# ============================================================= cable mask
# Cable detection (HSV / LAB / morphology / branches / combine) is configured
# entirely in the vision-analyzer GUI and consumed here through `pipe`. The
# old bespoke colour helpers (hsv/lab/green-recovery) were removed so there is
# no hidden logic outside the GUI config — tune it there, export, use here.
def drop_small(mask, min_area):
    if min_area <= 0 or mask is None: return mask
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area: keep[lbl == i] = 255
    return keep


def red_mask_union(crop, pipe, cfg):
    """The cable mask = EXACTLY what the vision-analyzer GUI produces.

    `cable_mask_key` chooses which GUI output to use:
      "rgb_mask"   - the RGB detection (mode + params + RGB pipeline)
      "combined"   - the GUI's combined RGB+IR / branch combine
      "up_<name>"  - a specific user branch (e.g. "up_cable")
    Build/tune it in the GUI, save the config, and the program detects the
    same thing — no bespoke colour logic hidden in here anymore."""
    key = cfg.get("cable_mask_key", "rgb_mask")
    m = pipe.final_mask(crop, key=key)
    if m is None:
        m = np.zeros(crop.shape[:2], np.uint8)
    if m.ndim == 3:
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    return drop_small(m, int(cfg.get("params", {}).get("Min_area", 0)))


# ============================================================= YOLO + stable box low-pass
class HookFinder:
    """T-hook box with two low-pass filters layered:

      • position EMA (fast, alpha=0.35)  — the centre tracks the
        actual T-hook movement.
      • size median-of-last-N (slow, N=25 frames) — width / height
        change very little frame-to-frame in reality, but raw YOLO
        boxes wobble by 10-20 px on every detection. Replacing the
        raw size with a rolling median keeps the crop dimensions
        stable so the rotated front-view doesn't dance.

    Together this makes the crop *look* like it's locked onto the
    T-hook with a steady camera, which is what the user asked for.
    """
    def __init__(self, model_path, conf, ema_alpha_pos=0.20,
                 size_median_n=31, expire_misses=BOX_EXPIRE,
                 pos_deadband_px=3.0, size_deadband_px=4.0):
        self.model = None; self.names = {}; self.conf = conf
        self.alpha_pos     = ema_alpha_pos
        self.size_median_n = size_median_n
        self.expire_misses = expire_misses
        # high-pass dead-band: ignore sub-threshold wobble on the emitted
        # box so the crop a human reads doesn't shake. Movement only
        # passes through once it clears the band (then snaps to the LP).
        self.pos_deadband  = float(pos_deadband_px)
        self.size_deadband = float(size_deadband_px)
        self.held_box = None                # (cx, cy, w, h) floats, emitted
        self.last_thook = None; self.last_drone = None
        self.ema_centre = None              # (cx, cy)
        self.size_history = deque(maxlen=size_median_n)  # list of (w, h)
        self.miss_count = 0
        try:
            from ultralytics import YOLO
            if os.path.exists(model_path):
                self.model = YOLO(model_path); self.names = self.model.names
                print("YOLO:", model_path, "classes:", self.names)
        except Exception as e:
            print("ultralytics unavailable:", e)

    def reset(self):
        self.last_thook = self.last_drone = None
        self.ema_centre = None
        self.held_box = None
        self.size_history = deque(maxlen=self.size_median_n)
        self.miss_count = 0

    def _update_filters(self, box):
        if box is None: return
        x1, y1, x2, y2 = box
        cx = (x1 + x2) * 0.5; cy = (y1 + y2) * 0.5
        w  = float(x2 - x1);  h  = float(y2 - y1)
        if self.ema_centre is None:
            self.ema_centre = np.array([cx, cy], np.float32)
        else:
            self.ema_centre = (self.alpha_pos * np.array([cx, cy], np.float32)
                                + (1 - self.alpha_pos) * self.ema_centre)
        self.size_history.append((w, h))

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
            self.last_thook = th; self.miss_count = 0
            self._update_filters(th)
        else:
            self.miss_count += 1
            if self.miss_count >= self.expire_misses:
                self.last_thook = None
                self.ema_centre = None
                self.held_box = None
                self.size_history.clear()
        if dr is not None: self.last_drone = dr
        return self._out(), dr or self.last_drone

    def _out(self):
        """Reconstruct a stable box: median size (slow low-pass) + EMA
        centre (low-pass), then passed through a dead-band so any
        sub-threshold wobble is dropped before it reaches the crop."""
        if self.last_thook is None:
            self.held_box = None
            return None
        if self.ema_centre is None or not self.size_history:
            return self.last_thook
        sizes = np.array(self.size_history, dtype=np.float32)
        w = float(np.median(sizes[:, 0]))
        h = float(np.median(sizes[:, 1]))
        cx, cy = float(self.ema_centre[0]), float(self.ema_centre[1])
        if self.held_box is None:
            self.held_box = [cx, cy, w, h]
        else:
            if abs(cx - self.held_box[0]) >= self.pos_deadband:
                self.held_box[0] = cx
            if abs(cy - self.held_box[1]) >= self.pos_deadband:
                self.held_box[1] = cy
            if abs(w - self.held_box[2]) >= self.size_deadband:
                self.held_box[2] = w
            if abs(h - self.held_box[3]) >= self.size_deadband:
                self.held_box[3] = h
        cx, cy, w, h = self.held_box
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


# ============================================================= bar detection (V7 port)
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


# ============================================================= rotate / wraps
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


def count_wraps(rot_mask, bar_y, bar_h, bar_w):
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
    pitch = float(np.median([centres[i] - centres[i-1]
                             for i in range(1, len(centres))])) if len(centres) >= 2 else 0.0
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
    wraps_lines = min(len(centres), PLAUS_MAX)
    wraps_topo  = min(holes, PLAUS_MAX)
    return {"consensus": int(max(wraps_lines, wraps_topo)),
            "wraps_lines": int(wraps_lines), "wraps_topo": int(wraps_topo),
            "lines": int(len(centres)), "pitch_px": pitch,
            "centres": centres, "band": (y_lo, y_hi),
            "filt_mask": filt}


# ============================================================= FRONT-VIEW wraps (1 Jun, no rotation)
def _runs_true(flags, min_len=1, gap=2):
    """Group True columns in a 1-D boolean array into runs, bridging
    short False gaps (<= `gap`). Returns list of (start, end) inclusive."""
    runs = []; start = None; last_true = None; blanks = 0
    for i, f in enumerate(flags):
        if f:
            if start is None: start = i
            last_true = i; blanks = 0
        else:
            if start is not None:
                blanks += 1
                if blanks > gap:
                    runs.append((start, last_true)); start = None
    if start is not None: runs.append((start, last_true))
    return [r for r in runs if (r[1] - r[0] + 1) >= min_len]


def _bar_y_at(x, cx, cy, slope):
    return cy + slope * (x - cx)


def _close_gaps(mask, bar_w):
    """Bridge small breaks in the red cable WITHOUT eroding, so a wrap
    loop stays closed and its enclosed background hole survives the
    topology test. (connect_and_slim erodes, which re-opens the loops.)"""
    k = max(3, int(round(bar_w / 30.0)))
    if k % 2 == 0: k += 1
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def _enclosure_holes(mask, bar, min_area_frac=0.0004, band_factor=2.5):
    """Enclosed BACKGROUND holes that hug the bar = true wraps.

    A wrap loops fully around the bar, so behind the loop there is a
    pocket of background completely surrounded by red — a hole that does
    NOT touch the image border. A drape laid over the top leaves its two
    ends open at the bottom, so it encloses nothing. Counting these holes
    (near the bar line only) is what separates a real wrap from the
    initial "2-shape" placement.

    Returns the sorted list of hole-centroid X positions (one per wrap)."""
    H, W = mask.shape
    cx, cy, ang = bar["cx"], bar["cy"], bar["angle"]
    bh = bar["bbox"][3]
    inv = (mask == 0).astype(np.uint8) * 255
    n, lbl, st, cen = cv2.connectedComponentsWithStats(inv, 8)
    border = set(lbl[0, :].tolist() + lbl[-1, :].tolist()
                 + lbl[:, 0].tolist() + lbl[:, -1].tolist())
    min_area = max(15, int(min_area_frac * H * W))
    slope = math.tan(math.radians(ang))
    half = max(bh * band_factor, 25.0)
    centres = []
    for i in range(1, n):
        if i in border: continue
        if int(st[i, cv2.CC_STAT_AREA]) < min_area: continue
        cxi, cyi = float(cen[i][0]), float(cen[i][1])
        if abs(cyi - _bar_y_at(cxi, cx, cy, slope)) > half: continue
        centres.append(int(round(cxi)))
    return sorted(centres)


def frontview_wraps(red_mask, bar, cfg):
    """Measure wraps + pitch on the NON-rotated front-view red mask.

    The user reads the raw front view, so everything here stays in the
    original (un-rotated) image coordinates; we only use the detected
    bar line geometry (cx, cy, angle, height) to know where the bar is.

    Outputs:
        wraps          int  — enclosed loops (true wraps), capped
        placed         bool — cable crosses the bar but encloses nothing
                              yet (the initial 2-strand drape); wraps==0
        crossings      int  — columns with red BOTH above & below the bar
        holes          int  — enclosed loops detected (== wraps pre-cap)
        wrap_x         list — X of each wrap along the bar (px)
        pitch_px       float — median spacing between wraps (px)
        pitches        list — per-wrap spacing (px)
        band           (y_lo, y_hi) for drawing
        cross_mask     uint8 — connected/slimmed mask used for counting
    """
    H, W = red_mask.shape
    fc = cfg.get("wrap_state", {}).get("frontview", {})
    above_band = int(fc.get("above_band_px", 70))
    below_band = int(fc.get("below_band_px", 55))
    col_thr_frac = float(fc.get("col_red_thr_frac", 0.12))
    min_run_px = int(fc.get("min_crossing_run_px", 4))
    max_wraps = int(fc.get("max_wraps", 6))
    require_encl = bool(fc.get("require_enclosure_for_wrap", True))

    cx, cy, ang = bar["cx"], bar["cy"], bar["angle"]
    bx, by, bw, bh = bar["bbox"]
    slope = math.tan(math.radians(ang))
    m = _close_gaps(red_mask, bw)

    x_lo = max(0, int(bx)); x_hi = min(W, int(bx + bw))
    above_cnt = np.zeros(W, np.int32)
    below_cnt = np.zeros(W, np.int32)
    for x in range(x_lo, x_hi):
        ybar = int(round(_bar_y_at(x, cx, cy, slope)))
        a0 = max(0, ybar - bh // 2 - above_band); a1 = max(0, ybar - bh // 2)
        b0 = min(H, ybar + bh // 2); b1 = min(H, ybar + bh // 2 + below_band)
        if a1 > a0: above_cnt[x] = int(np.count_nonzero(m[a0:a1, x]))
        if b1 > b0: below_cnt[x] = int(np.count_nonzero(m[b0:b1, x]))
    a_thr = max(2, int(col_thr_frac * above_band))
    b_thr = max(2, int(col_thr_frac * below_band))
    crossing = (above_cnt >= a_thr) & (below_cnt >= b_thr)
    cross_runs = _runs_true(crossing, min_len=min_run_px, gap=max(2, bw // 40))
    crossing_centres = [int((s + e) // 2) for s, e in cross_runs]

    hole_centres = _enclosure_holes(m, bar)
    wrap_x = sorted(hole_centres) if require_encl else sorted(crossing_centres)
    wraps = min(len(wrap_x), max_wraps)
    placed = (wraps == 0 and len(crossing_centres) >= 1)

    # Pitch = spacing along the bar between consecutive wraps. Prefer the
    # enclosed-wrap positions; if no full loop is resolved yet (e.g. mid
    # wrapping, or just draped), fall back to the strand-crossing spacing
    # so the per-wrap pitch is still reported while wrapping.
    pitch_src = sorted(wrap_x) if len(wrap_x) >= 2 else sorted(crossing_centres)
    pitches = [pitch_src[i] - pitch_src[i - 1] for i in range(1, len(pitch_src))]
    pitch_px = float(np.median(pitches)) if pitches else 0.0

    y_lo = max(0, int(cy - bh // 2 - above_band))
    y_hi = min(H, int(cy + bh // 2 + below_band))
    return {"wraps": int(wraps), "placed": bool(placed),
            "crossings": int(len(crossing_centres)),
            "holes": int(len(hole_centres)),
            "wrap_x": wrap_x, "crossing_x": crossing_centres,
            "pitch_px": pitch_px, "pitches": pitches,
            "band": (y_lo, y_hi), "cross_mask": m}


# ============================================================= multi-method extras (V8 port)
class MotionStack:
    def __init__(self): self.reset()
    def reset(self):
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=24, detectShadows=False)
        self.knn  = cv2.createBackgroundSubtractorKNN(
            history=300, dist2Threshold=400.0, detectShadows=False)
        self.prev_gray = None; self.flow_prev = None


def mog2_mask(stack, bgr):
    m = stack.mog2.apply(bgr)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)[1]


def knn_mask(stack, bgr):
    m = stack.knn.apply(bgr)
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


def canny_mask(bgr):
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    return cv2.Canny(g, 60, 150)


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


def cable_angle_deg(red_mask, bar_y, bar_h):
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


# ============================================================= side-view: YAW-90 axial projection
def _side_strip_image(density_above, density_below, above_band, below_band,
                      strip_h):
    """Render the side strip: top half = HIGH (above bar, warm red),
    bottom half = BELOW bar (cool blue), white centre line = the bar."""
    W = len(density_above)
    norm_a = above_band if above_band > 0 else 1
    norm_b = below_band if below_band > 0 else 1
    da = np.clip((np.asarray(density_above) * 255.0 / norm_a), 0, 255).astype(np.uint8)
    db = np.clip((np.asarray(density_below) * 255.0 / norm_b), 0, 255).astype(np.uint8)
    half = strip_h // 2
    img = np.zeros((strip_h, W, 3), np.uint8)
    for x in range(W):
        v = int(da[x])
        if v > 0:
            bh = min(half, max(1, v * half // 255))
            img[half - bh:half, x] = (0, 0, v)
    for x in range(W):
        v = int(db[x])
        if v > 0:
            bh = min(strip_h - half, max(1, v * (strip_h - half) // 255))
            img[half:half + bh, x] = (v, 0, 0)
    cv2.line(img, (0, half), (W - 1, half), (255, 255, 255), 1)
    return img


def axial_side_view_front(red_mask, bar, side_cfg):
    """SIDE projection with NO rotation. For every column along the bar
    we have (drawn at its true tilt), count cable pixels HIGHER than the
    bar line (= high / above) and LOWER than the bar line (= below),
    using the real detected bar. Top half of the strip = high/above,
    bottom half = below. This is the 'side count in the bar that we have'
    the user asked for — measured straight on the un-rotated front view."""
    H, W = red_mask.shape
    above_band = int(side_cfg.get("above_band_px", 60))
    below_band = int(side_cfg.get("below_band_px", 30))
    strip_h    = int(side_cfg.get("strip_h_px", 90))
    cx, cy, ang = bar["cx"], bar["cy"], bar["angle"]
    bx, by, bw, bh = bar["bbox"]
    slope = math.tan(math.radians(ang))
    density_above = np.zeros(W, np.int32)
    density_below = np.zeros(W, np.int32)
    x_lo = max(0, int(bx)); x_hi = min(W, int(bx + bw))
    for x in range(x_lo, x_hi):
        ybar = int(round(cy + slope * (x - cx)))
        a0 = max(0, ybar - bh // 2 - above_band); a1 = max(0, ybar - bh // 2)
        b0 = min(H, ybar + bh // 2); b1 = min(H, ybar + bh // 2 + below_band)
        if a1 > a0: density_above[x] = int(np.count_nonzero(red_mask[a0:a1, x]))
        if b1 > b0: density_below[x] = int(np.count_nonzero(red_mask[b0:b1, x]))
    img = _side_strip_image(density_above, density_below,
                            above_band, below_band, strip_h)
    return img, density_above, density_below


def axial_side_view(rot_mask, bar_y, bar_h, side_cfg):
    """Synthesised yaw-90 (look-down-bar-axis) view.

    Idea: a true yaw-rotated view requires depth — we don't have it
    in the recording. The next-best is to PROJECT the cable mask onto
    the bar's length axis: for every X column near the bar, count
    above-bar and below-bar cable pixels separately, then stack them
    as a (above_band + below_band) vertical strip. This shows where
    along the bar's length each wrap sits, which is what the user
    cares about (is the cable hitting the centre of the bar? evenly
    spaced? off to one side?).

    Returns:
        side_img        (H_strip, W, 3) uint8 — coloured strip
        density_above   (W,) int — cable px above bar per X column
        density_below   (W,) int — cable px below bar per X column
    """
    H, W = rot_mask.shape
    above_band = int(side_cfg.get("above_band_px", 60))
    below_band = int(side_cfg.get("below_band_px", 30))
    strip_h    = int(side_cfg.get("strip_h_px", 90))

    bar_top    = max(0, bar_y - bar_h // 2)
    bar_bottom = min(H, bar_y + bar_h // 2)
    above_lo   = max(0, bar_top - above_band)
    below_hi   = min(H, bar_bottom + below_band)

    above_strip = rot_mask[above_lo:bar_top, :]
    below_strip = rot_mask[bar_bottom:below_hi, :]
    density_above = (above_strip > 0).sum(axis=0)
    density_below = (below_strip > 0).sum(axis=0)

    # Normalise to 0..255 for the strip image. The "y" axis of the
    # synthetic side view = radial position (top half = above bar,
    # bottom half = below bar); the "x" axis = position along the bar.
    norm_a = above_band if above_band > 0 else 1
    norm_b = below_band if below_band > 0 else 1
    da = np.clip((density_above * 255.0 / norm_a), 0, 255).astype(np.uint8)
    db = np.clip((density_below * 255.0 / norm_b), 0, 255).astype(np.uint8)

    half = strip_h // 2
    img = np.zeros((strip_h, W, 3), np.uint8)
    # top half = above-bar cable density (paint as warm: red)
    for x in range(W):
        v = int(da[x])
        if v > 0:
            ybar_h = min(half, max(1, v * half // 255))
            img[half - ybar_h:half, x] = (0, 0, v)
    # bottom half = below-bar cable density (paint as cool: blue)
    for x in range(W):
        v = int(db[x])
        if v > 0:
            ybar_h = min(strip_h - half, max(1, v * (strip_h - half) // 255))
            img[half:half + ybar_h, x] = (v, 0, 0)
    cv2.line(img, (0, half), (W - 1, half), (255, 255, 255), 1)
    return img, density_above, density_below


# ============================================================= skeleton-derived pitch + cable centerline
def skeleton_pitch_centerline(skel, bar_y, bar_h, bar_w, min_sep=6):
    """Read the skeleton above and around the bar.

    Returns (pitch_px, centres_y, cable_x_at_y) — pitch_px is the
    median Y spacing between wrap centres (peaks in the row-sum of
    the skeleton near the bar); cable_x_at_y is the median X column
    of the skeleton at each Y row (the cable's centerline)."""
    H, W = skel.shape
    half_h = max(30, int(bar_h * 2.0))
    y_lo = max(0, bar_y - half_h); y_hi = min(H, bar_y + half_h)
    band = skel[y_lo:y_hi]
    # row sum -> 1D signal; peaks = wrap rows
    row = (band > 0).sum(axis=1).astype(np.float32)
    # simple peak find
    centres = []
    last = -10 * min_sep
    for y in range(1, row.shape[0] - 1):
        if row[y] >= max(1.0, 0.05 * W):
            if row[y] >= row[y - 1] and row[y] >= row[y + 1]:
                if y - last >= min_sep:
                    centres.append(y); last = y
    pitch_px = float(np.median([centres[i] - centres[i-1]
                                 for i in range(1, len(centres))])) \
                if len(centres) >= 2 else 0.0
    # cable centerline = median x at each y where skeleton has any pixel
    cable_x_at_y = []
    for y in range(skel.shape[0]):
        xs = np.flatnonzero(skel[y] > 0)
        if len(xs) > 0:
            cable_x_at_y.append((y, int(np.median(xs))))
    return pitch_px, centres, cable_x_at_y, (y_lo, y_hi)


# ============================================================= state machine
class WrapState:
    """Wrap state per video.

    Inputs per frame:
        wraps_smoothed   (int)
        motion_frac      (float in [0,1]) — motion area / crop area
        red_area         (int)
        red_frac         (float)
    Internally we look at last few frames of these to label the state.

    Latched flags:
        success          — wrap count reached configured N at least once
        failed_attempts  — # times wraps approached N (>=1) without
                           reaching N before going back to 0

    State labels emitted: APPROACH, WRAP_ACTIVE, WRAP_HOLD, UNWRAP,
    DONE, IDLE.
    """
    def __init__(self, cfg):
        sm = cfg.get("wrap_state", {}).get("state_machine", {})
        self.n_succ        = int(sm.get("wrap_success_n", 2))
        self.approach_red  = int(sm.get("approach_red_area_max", 1500))
        self.approach_mot  = float(sm.get("approach_motion_max_frac", 0.04))
        self.active_mot    = float(sm.get("wrap_active_motion_min_frac", 0.05))
        self.settle_min    = int(sm.get("settle_min_frames", 20))
        self.carry_mot_max = float(sm.get("carry_motion_max_frac", 0.04))
        self.unwrap_drop   = int(sm.get("unwrap_wrap_drop_required", 1))
        self.median_n      = int(sm.get("median_n", 11))
        self.q_wraps   = deque(maxlen=self.median_n)
        self.q_motion  = deque(maxlen=self.median_n)
        self.q_red     = deque(maxlen=self.median_n)
        self.q_placed  = deque(maxlen=self.median_n)
        self.state          = "IDLE"
        self.success        = False
        self.failed_attempts = 0
        self.frames_in_state = 0
        self.last_peak_wraps = 0

    def update(self, wraps, motion_frac, red_area, has_thook, placed=False):
        if not has_thook:
            self.state = "IDLE"; self.frames_in_state += 1
            return self.state, self.success, self.failed_attempts
        self.q_wraps.append(int(wraps))
        self.q_motion.append(float(motion_frac))
        self.q_red.append(int(red_area))
        self.q_placed.append(1 if placed else 0)
        med_wraps  = int(np.median(list(self.q_wraps)))
        med_motion = float(np.median(list(self.q_motion)))
        med_red    = float(np.median(list(self.q_red)))
        med_placed = float(np.mean(list(self.q_placed)))

        # latched success
        if med_wraps >= self.n_succ:
            self.success = True

        prev = self.state

        if med_wraps == 0:
            # APPROACH if low red & low motion, DONE if we previously
            # succeeded and now wraps == 0, PLACED if the cable is laid
            # over the hook (the 2-strand drape) but encloses nothing.
            if self.last_peak_wraps >= max(1, self.n_succ - 1) and (
                    self.success or self.failed_attempts > 0):
                self.state = "DONE"
            elif med_placed >= 0.5:
                self.state = "PLACED"
            elif med_red <= self.approach_red and med_motion <= self.approach_mot:
                self.state = "APPROACH"
            else:
                self.state = "APPROACH"
        elif med_wraps >= self.n_succ:
            self.state = "WRAP_HOLD"
            self.last_peak_wraps = med_wraps
        else:
            # partial wrap visible
            if med_motion >= self.active_mot:
                # decide between WRAP_ACTIVE (count rising) and UNWRAP
                if len(self.q_wraps) >= self.median_n:
                    first_half = list(self.q_wraps)[:self.median_n // 2]
                    last_half  = list(self.q_wraps)[self.median_n // 2:]
                    if np.mean(last_half) > np.mean(first_half) + 0.2:
                        self.state = "WRAP_ACTIVE"
                    elif np.mean(last_half) < np.mean(first_half) - 0.2:
                        self.state = "UNWRAP"
                    else:
                        self.state = "WRAP_ACTIVE"
                else:
                    self.state = "WRAP_ACTIVE"
            else:
                # low-motion partial wrap: cable is on bar but settled at 1
                self.state = "WRAP_HOLD" if med_wraps >= 1 else "APPROACH"
            self.last_peak_wraps = max(self.last_peak_wraps, med_wraps)

        # failed-attempt logic: if we just transitioned from a
        # WRAP_ACTIVE / partial state back to APPROACH/DONE without
        # ever reaching n_succ
        if (prev in ("WRAP_ACTIVE", "WRAP_HOLD", "UNWRAP")
                and self.state in ("APPROACH", "DONE", "PLACED")
                and self.last_peak_wraps < self.n_succ
                and not self.success):
            self.failed_attempts += 1
            self.last_peak_wraps = 0

        if prev != self.state: self.frames_in_state = 0
        else: self.frames_in_state += 1
        return self.state, self.success, self.failed_attempts


STATE_COLOURS = {
    "IDLE":        (120, 120, 120),
    "APPROACH":    (140, 200,  60),
    "PLACED":      ( 60, 200, 230),   # cable draped on hook, not wrapped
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


class BarStabilizer:
    """Low-pass + high-pass dead-band on the detected bar geometry.

    The rotated skeleton (panel 3) shook because the bar angle / centre
    that the rotation is built from wobbled a degree or two every frame.
    We EMA-smooth (cx, cy, angle), median-smooth (w, h), then pass each
    through a dead-band so sub-threshold wobble never reaches the
    rotation — the de-rotated picture (and the front view) hold still."""
    def __init__(self, cfg):
        bs = cfg.get("bar_stabilizer", {})
        self.alpha    = float(bs.get("ema_alpha", 0.20))
        self.pos_db   = float(bs.get("pos_deadband_px", 3.0))
        self.ang_db   = float(bs.get("angle_deadband_deg", 1.0))
        self.size_db  = float(bs.get("size_deadband_px", 4.0))
        self.size_n   = int(bs.get("size_median_n", 21))
        self.reset()

    def reset(self):
        self.ema = None              # [cx, cy, angle]
        self.held = None             # [cx, cy, angle, w, h]
        self.size_hist = deque(maxlen=self.size_n)

    def push(self, bar):
        if bar is None: return None
        cx, cy, ang = bar["cx"], bar["cy"], bar["angle"]
        v = np.array([cx, cy, ang], np.float32)
        self.ema = v.copy() if self.ema is None else (
            self.alpha * v + (1 - self.alpha) * self.ema)
        bw, bh = bar["bbox"][2], bar["bbox"][3]
        self.size_hist.append((float(bw), float(bh)))
        mw = float(np.median([s[0] for s in self.size_hist]))
        mh = float(np.median([s[1] for s in self.size_hist]))
        if self.held is None:
            self.held = [float(self.ema[0]), float(self.ema[1]),
                         float(self.ema[2]), mw, mh]
        else:
            if abs(self.ema[0] - self.held[0]) >= self.pos_db:
                self.held[0] = float(self.ema[0])
            if abs(self.ema[1] - self.held[1]) >= self.pos_db:
                self.held[1] = float(self.ema[1])
            if abs(self.ema[2] - self.held[2]) >= self.ang_db:
                self.held[2] = float(self.ema[2])
            if abs(mw - self.held[3]) >= self.size_db: self.held[3] = mw
            if abs(mh - self.held[4]) >= self.size_db: self.held[4] = mh
        hcx, hcy, hang, hw, hh = self.held
        out = dict(bar)
        out["cx"], out["cy"], out["angle"] = hcx, hcy, hang
        x = int(round(hcx - hw * 0.5)); y = int(round(hcy - hh * 0.5))
        out["bbox"] = (max(0, x), max(0, y), int(round(hw)), int(round(hh)))
        return out


class SmoothSkeleton:
    """A smoother skeleton that STAYS ON THE CABLE.

    v1's morphological skeleton sits on the cable but is spiky / broken
    into fragments. The first v2 attempt fitted one centroid line, which
    drifted into the GAP between strands (off the cable) — wrong. So this
    version keeps the skeleton ON the cable and just cleans it up:

      1. bridge gaps in the red mask (so the skeleton is one connected
         line, not scattered pieces);
      2. open the boundary with a small ellipse to shave off the little
         protrusions that create skeleton spurs;
      3. skeletonise that cleaned mask (still centred on the cable);
      4. prune short spur branches;
      5. dilate the result a little so it draws as a smooth, continuous
         line instead of a 1-px dotted thread.

    Returns a uint8 skeleton MASK (same shape as the input) to overlay on
    the cable — visible and moving with the cable like v1, but smooth."""
    def __init__(self, cfg):
        sc = cfg.get("wrap_state", {}).get("smooth_skeleton", {})
        self.local_close = int(sc.get("local_close_k", 3))
        self.spur_iters  = int(sc.get("prune_spur_iters", 4))
        self.thick       = int(sc.get("draw_thickness", 3))
        self.min_blob    = int(sc.get("min_blob_px", 60))
        self.min_px      = int(sc.get("min_cable_px", 120))
        # directional gap-bridging (handles red-over-green dropouts):
        self.max_bridge  = float(sc.get("max_bridge_px", 130))
        self.max_angle   = float(sc.get("bridge_max_angle_deg", 26))
        self.tan_r       = int(sc.get("tangent_radius_px", 16))
        self.bridge_min_comp = int(sc.get("bridge_min_comp_px", 40))
        # final cleanup: drop tiny speck components, then require a minimum
        # TOTAL skeleton area to show anything at all — start-up noise is a
        # little scattered red, the real cable is a lot, so a total gate
        # kills the noise without erasing a fragmented-but-real cable.
        self.min_final   = int(sc.get("min_speck_px", 80))
        self.min_total   = int(sc.get("min_total_px", 700))
        self.reset()

    def reset(self):
        pass

    _NB = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)

    @classmethod
    def _prune(cls, sk, iters):
        """Trim spur branches by iteratively removing skeleton endpoints
        (pixels with a single 8-neighbour). Keeps the line on the cable."""
        if iters <= 0:
            return sk
        s = (sk > 0).astype(np.uint8)
        for _ in range(iters):
            nb = cv2.filter2D(s, -1, cls._NB, borderType=cv2.BORDER_CONSTANT)
            ends = (s == 1) & (nb <= 1)
            if not ends.any():
                break
            s[ends] = 0
        return (s * 255).astype(np.uint8)

    @classmethod
    def _bridge(cls, sk, max_gap, max_ang_deg, tan_r, min_comp):
        """Connect skeleton fragment ends that are COLLINEAR (end-to-end),
        across a gap, without fattening the line. This re-links the cable
        where the red mask drops out (e.g. behind / over the green hook)
        while NOT joining a different cable that merely passes near
        sideways: a side neighbour fails the angle test no matter how close
        it is, and a truly collinear fragment is joined even if it's far.

        `min_comp` skips endpoints belonging to tiny components, so stray
        noise specks are never used as bridge anchors (kills the random
        'wrong spot' joins and the start-up noise)."""
        s = (sk > 0).astype(np.uint8)
        n_cc, lbl = cv2.connectedComponents(s, 8)
        if n_cc <= 1:
            return (s * 255).astype(np.uint8)
        comp_pix = {c: np.argwhere(lbl == c) for c in range(1, n_cc)}
        nb = cv2.filter2D(s, -1, cls._NB, borderType=cv2.BORDER_CONSTANT)
        eps = np.argwhere((s == 1) & (nb == 1))          # endpoints [y,x]
        if len(eps) < 2:
            return (s * 255).astype(np.uint8)
        info = []                                        # (p, comp, tangent)
        for (y, x) in eps:
            c = int(lbl[y, x]); P = comp_pix[c]
            if len(P) < min_comp:                        # ignore noise specks
                continue
            d = np.hypot(P[:, 0] - y, P[:, 1] - x)
            loc = P[d <= tan_r]
            if len(loc) >= 3:
                t = np.array([y, x], float) - loc.mean(0)   # outward tangent
                nrm = float(np.hypot(*t))
                t = t / nrm if nrm > 1e-6 else None
            else:
                t = None
            if t is not None:
                info.append((np.array([y, x], float), c, t))
        cosA = math.cos(math.radians(max_ang_deg))
        cands = []
        for i in range(len(info)):
            pi, ci, ti = info[i]
            for j in range(i + 1, len(info)):
                pj, cj, tj = info[j]
                if cj == ci: continue
                v = pj - pi; d = float(np.hypot(*v))
                if d < 2 or d > max_gap: continue
                u = v / d
                a, b = float(np.dot(u, ti)), float(np.dot(-u, tj))
                if a >= cosA and b >= cosA:
                    cands.append((0.5 * (a + b) - 0.002 * d, i, j))
        cands.sort(reverse=True)
        used = set()
        for _, i, j in cands:
            if i in used or j in used: continue
            pi, pj = info[i][0], info[j][0]
            cv2.line(s, (int(pi[1]), int(pi[0])), (int(pj[1]), int(pj[0])), 1, 1)
            used.add(i); used.add(j)
        return (s * 255).astype(np.uint8)

    def update(self, mask, bar):
        bar_w = bar["bbox"][2] if bar else 60
        # Only a SMALL local close (never the big isotropic one that fattened
        # the mask and merged a neighbouring cable). Larger along-cable gaps
        # are re-linked directionally by _bridge instead.
        m = _close_gaps(mask, bar_w)
        if self.local_close >= 3:
            k = self.local_close | 1
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        m = drop_small(m, self.min_blob)
        if cv2.countNonZero(m) < self.min_px:
            return None
        sk = skeleton_mask(m)
        sk = self._prune(sk, self.spur_iters)            # de-spike
        sk = self._bridge(sk, self.max_bridge, self.max_angle, self.tan_r,
                          self.bridge_min_comp)
        if self.thick >= 2:                              # thicken for a clean line
            sk = cv2.dilate(sk, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.thick, self.thick)))
        sk = drop_small(sk, self.min_final)              # remove tiny specks
        if cv2.countNonZero(sk) < self.min_total:        # not enough = noise
            return None
        return sk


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
    cv2.putText(panel, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(panel, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, fg, 1, cv2.LINE_AA)
    return panel


def _overlay_mask(crop, mask, color):
    out = crop.copy()
    if mask is None or mask.size == 0: return out
    if mask.shape != crop.shape[:2]:
        mask = cv2.resize(mask, (crop.shape[1], crop.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    sel = mask > 0
    if sel.any():
        out[sel] = (0.40 * out[sel] + 0.60 * np.array(color)).astype(np.uint8)
    return out


# ============================================================= per-frame analysis
def analyze_frame(frame, finder, pipe, cfg, zoom, stack, bar_stab=None,
                  smooth_skel=None):
    blank = dict(th_box=None, dr_box=None, front_crop=None,
                  front_mask_red=None, bar=None, wraps=None, frontview=None,
                  side_img=None, skeleton=None, cable_pitch_px=0.0,
                  cable_centerline=[],
                  metrics=dict(red_area=0, motion_area=0,
                               mog2_area=0, knn_area=0, gray_diff_area=0,
                               flow_mag=0.0, edge_density=0.0,
                               cable_angle_deg=float("nan"),
                               wraps_consensus=0,
                               front_wraps=0, front_placed=False,
                               front_crossings=0, front_holes=0,
                               front_pitch_px=0.0,
                               motion_frac=0.0, red_frac=0.0))
    th_box, dr_box = finder.boxes(frame)
    blank["th_box"] = th_box; blank["dr_box"] = dr_box
    if th_box is None:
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
    # Low-pass / dead-band the bar geometry so the rotation (panel 3) and
    # the front view don't shake from per-frame bar-detection jitter.
    if bar is not None and bar_stab is not None:
        bar = bar_stab.push(bar)
    crop_area = crop.shape[0] * crop.shape[1]
    motion_area = int(cv2.countNonZero(cv2.bitwise_or(m_mog2, m_diff)))

    if bar is None:
        return {**blank, "front_crop": crop, "front_mask_red": red_mask,
                "th_box": th_box, "dr_box": dr_box,
                "metrics": dict(red_area=int(cv2.countNonZero(red_mask)),
                    motion_area=motion_area,
                    mog2_area=int(cv2.countNonZero(m_mog2)),
                    knn_area=int(cv2.countNonZero(m_knn)),
                    gray_diff_area=int(cv2.countNonZero(m_diff)),
                    flow_mag=float(np.linalg.norm(flow, axis=2).mean())
                              if flow is not None else 0.0,
                    edge_density=float(cv2.countNonZero(edges))
                                  / max(1, edges.size),
                    cable_angle_deg=float("nan"),
                    wraps_consensus=0,
                    front_wraps=0, front_placed=False,
                    front_crossings=0, front_holes=0, front_pitch_px=0.0,
                    motion_frac=motion_area / max(1, crop_area),
                    red_frac=float(cv2.countNonZero(red_mask)) / max(1, crop_area)),
                "extras": {"mog2": m_mog2, "knn": m_knn, "diff": m_diff,
                           "flow": flow, "edges": edges, "skel": skel,
                           "raw_crop": crop, "raw_red": red_mask}}

    rot_crop, rot_red0, bar_y_rot = rotate_with_mask(crop, red_mask, bar)
    rot_red = connect_and_slim(rot_red0, bar["bbox"][2])
    wraps = count_wraps(rot_red, bar_y_rot, bar["bbox"][3], bar["bbox"][2])

    # FRONT-VIEW (non-rotated) wrap + pitch measurement on the raw red
    # mask. This is the count the user analyses and the one that drives
    # the state machine; the rotated count above is kept for reference.
    fv = frontview_wraps(red_mask, bar, cfg)

    # Skeleton on rotated red mask -> pitch and centerline
    rot_skel = skeleton_mask(rot_red)
    sk_pitch, sk_centres, cable_cl, sk_band = skeleton_pitch_centerline(
        rot_skel, bar_y_rot, bar["bbox"][3], bar["bbox"][2],
        min_sep=int(cfg.get("wrap_state", {}).get(
            "skeleton_pitch", {}).get("min_centre_separation_px", 6)))

    # SMOOTH skeleton (v2): find it on the RAW (non-rotated) red mask — the
    # SAME image the cable is detected in — then rotate the skeleton with the
    # exact same matrix as the crop, so image + skeleton turn together and
    # the line stays on the cable (no rotate-then-skeletonise artefacts).
    smooth_skel_mask = None
    if smooth_skel is not None:
        sk_raw = smooth_skel.update(red_mask, bar)       # raw-image space
        if sk_raw is not None:
            Hc, Wc = crop.shape[:2]
            M = cv2.getRotationMatrix2D((bar["cx"], bar["cy"]),
                                        bar["angle"], 1.0)
            smooth_skel_mask = cv2.warpAffine(
                sk_raw, M, (Wc, Hc), flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # YAW-90 axial side view
    # SIDE projection — NON-rotated, counted relative to the real bar
    # (higher than bar = high/above, lower = below).
    side_img, da, db = axial_side_view_front(
        red_mask, bar,
        cfg.get("wrap_state", {}).get("side_axis_projection", {}))

    ang = cable_angle_deg(rot_red, bar_y_rot, bar["bbox"][3])

    red_area = int(cv2.countNonZero(rot_red))
    metrics = dict(red_area=red_area,
        motion_area=motion_area,
        mog2_area=int(cv2.countNonZero(m_mog2)),
        knn_area=int(cv2.countNonZero(m_knn)),
        gray_diff_area=int(cv2.countNonZero(m_diff)),
        flow_mag=float(np.linalg.norm(flow, axis=2).mean())
                  if flow is not None else 0.0,
        edge_density=float(cv2.countNonZero(edges)) / max(1, edges.size),
        cable_angle_deg=float(ang) if ang is not None else float("nan"),
        wraps_consensus=int(wraps["consensus"]),
        front_wraps=int(fv["wraps"]), front_placed=bool(fv["placed"]),
        front_crossings=int(fv["crossings"]), front_holes=int(fv["holes"]),
        front_pitch_px=float(fv["pitch_px"]),
        motion_frac=motion_area / max(1, crop_area),
        red_frac=red_area / max(1, crop_area))

    return dict(th_box=th_box, dr_box=dr_box,
                front_crop=rot_crop, front_mask_red=rot_red,
                raw_crop=crop, raw_red=red_mask, frontview=fv,
                bar=bar, bar_y_rot=bar_y_rot, wraps=wraps,
                side_img=side_img,
                density_above=da, density_below=db,
                skeleton=rot_skel,
                smooth_skel_mask=smooth_skel_mask,
                cable_pitch_px=float(sk_pitch),
                skel_centres_y=sk_centres,
                cable_centerline=cable_cl,
                skel_band=sk_band,
                metrics=metrics,
                extras={"mog2": m_mog2, "knn": m_knn, "diff": m_diff,
                        "flow": flow, "edges": edges, "skel": skel,
                        "raw_crop": crop, "raw_red": red_mask})


# ============================================================= composite render
def build_skeleton_panel(info):
    """Panel-3 image on its own: the ROTATED crop with the SMOOTH skeleton
    (v2) overlaid ON the cable. The smooth skeleton is a cleaned, de-spurred
    thickened skeleton of the cable mask, so it follows the cable like v1
    but without the spiky fragments. Used both in the composite and for the
    dedicated skeleton video / snapshots."""
    crop = info.get("front_crop")
    if crop is None:
        p3 = np.zeros((240, 320, 3), np.uint8)
        _label(p3, "3. skeleton - no T-hook", (180, 100, 240))
        return p3
    p3 = crop.copy()
    band = info.get("skel_band")
    if band:
        y0, y1 = band
        cv2.rectangle(p3, (0, y0), (p3.shape[1] - 1, y1), (180, 100, 240), 1)
        for cy_off in info.get("skel_centres_y") or []:
            yy = y0 + int(cy_off)
            cv2.line(p3, (0, yy), (p3.shape[1] - 1, yy), (180, 100, 240), 1)
    # the SMOOTH skeleton mask — bright cyan, sitting on the cable
    sm = info.get("smooth_skel_mask")
    if sm is None:
        sm = info.get("skeleton")        # fallback to raw skeleton
    if sm is not None and sm.any():
        if sm.shape != p3.shape[:2]:
            sm = cv2.resize(sm, (p3.shape[1], p3.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
        sel = sm > 0
        p3[sel] = (0, 255, 255)
    _label(p3, "3. SMOOTH skeleton (on cable)  pitch=%.1f px  n=%d"
                  % (info.get("cable_pitch_px", 0.0),
                     len(info.get("skel_centres_y") or [])),
            (0, 255, 255))
    return p3


def render_composite(frame, info, smoothed, state, success, fail_count,
                      frame_idx, fps):
    H, W = frame.shape[:2]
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
    _label(left, "RAW + YOLO  state=%s  succ=%s  fails=%d"
                  % (state, success, fail_count),
            STATE_COLOURS.get(state, (255, 255, 255)))

    if info.get("front_crop") is None:
        blank = np.zeros((H, W, 3), np.uint8)
        _label(blank, "T-hook not found")
        info = {**info, "front_crop": blank, "front_mask_red": None,
                 "bar": None, "wraps": None, "side_img": None,
                 "skeleton": None,
                 "extras": {"raw_crop": blank, "mog2": None, "knn": None,
                            "diff": None, "flow": None, "edges": None,
                            "skel": None, "raw_red": None}}

    extras = info.get("extras") or {}
    crop = info["front_crop"]; red = info["front_mask_red"]
    bar = info.get("bar"); bar_y = info.get("bar_y_rot")
    wraps = info.get("wraps"); skel = info.get("skeleton")
    fv = info.get("frontview")
    raw_crop = info.get("raw_crop")
    if raw_crop is None: raw_crop = extras.get("raw_crop", crop)
    raw_red = info.get("raw_red")
    if raw_red is None: raw_red = extras.get("raw_red")

    cw = W // 2; ch = H // 2

    # Panel 1: FRONT view — NON-rotated raw crop (the image the user
    # analyses). Red overlay + the detected bar line + per-wrap markers
    # measured directly here. Faint grey verticals = crossing columns
    # (placement evidence); bright orange = enclosing wraps with pitch.
    if raw_crop is not None:
        p1 = raw_crop.copy()
    else:
        p1 = crop.copy()
    if raw_red is not None and raw_red.shape[:2] == p1.shape[:2] and raw_red.any():
        p1[raw_red > 0] = (0.45 * p1[raw_red > 0]
                            + 0.55 * np.array([0, 200, 200])).astype(np.uint8)
    if bar is not None:
        bx, by, bw, bh = bar["bbox"]
        cxb, cyb, angb = bar["cx"], bar["cy"], bar["angle"]
        slope = math.tan(math.radians(angb))
        x0 = int(max(0, bx)); x1b = int(min(p1.shape[1] - 1, bx + bw))
        y0 = int(round(cyb + slope * (x0 - cxb)))
        y1b = int(round(cyb + slope * (x1b - cxb)))
        cv2.line(p1, (x0, y0), (x1b, y1b), (0, 0, 255), 1)
    if fv is not None:
        y_lo, y_hi = fv["band"]
        cv2.rectangle(p1, (0, y_lo), (p1.shape[1] - 1, y_hi), (200, 200, 0), 1)
        for cxx in fv.get("crossing_x", []):
            cv2.line(p1, (int(cxx), y_lo), (int(cxx), y_hi), (90, 90, 90), 1)
        wx = fv.get("wrap_x", [])
        for i, xw in enumerate(wx, 1):
            cv2.line(p1, (int(xw), y_lo), (int(xw), y_hi), (0, 165, 255), 2)
            cv2.putText(p1, str(i), (int(xw) - 4, max(12, y_lo - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        # per-gap pitch labels (between enclosed wraps if any, else between
        # the visible strand crossings)
        pitch_pts = sorted(wx) if len(wx) >= 2 else sorted(fv.get("crossing_x", []))
        for i in range(1, len(pitch_pts)):
            midx = (pitch_pts[i] + pitch_pts[i - 1]) // 2
            cv2.putText(p1, "%dpx" % (pitch_pts[i] - pitch_pts[i - 1]),
                        (int(midx) - 14, min(p1.shape[0] - 4, y_hi + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    fw     = fv["wraps"]    if fv else 0
    fplace = fv["placed"]   if fv else False
    fpitch = fv["pitch_px"] if fv else 0.0
    _label(p1, "1. FRONT raw  wraps=%d (sm=%d)%s  pitch=%.0fpx"
                  % (fw, smoothed, "  PLACED(drape)" if fplace else "", fpitch))

    # Panel 2: YAW-90 axial side view
    side = info.get("side_img")
    if side is None:
        side = np.zeros((90, p1.shape[1], 3), np.uint8)
    # also write density profile underneath
    da = info.get("density_above");  db = info.get("density_below")
    p2_h = p1.shape[0]; p2 = np.zeros((p2_h, p1.shape[1], 3), np.uint8)
    sh = side.shape[0]; ph = p2_h
    # paint side strip on top half, a 1D profile chart on bottom half
    p2[:sh] = side
    if da is not None and db is not None:
        chart = np.zeros((ph - sh, p2.shape[1], 3), np.uint8)
        amax = max(int(da.max()) if len(da) else 1,
                    int(db.max()) if len(db) else 1, 1)
        ch_h = chart.shape[0]
        mid_y = ch_h // 2
        cv2.line(chart, (0, mid_y), (chart.shape[1] - 1, mid_y),
                  (90, 90, 90), 1)
        for x in range(min(chart.shape[1], len(da))):
            v = int(da[x]) * (mid_y - 2) // amax
            if v > 0:
                cv2.line(chart, (x, mid_y), (x, mid_y - v),
                          (0, 255, 255), 1)
        for x in range(min(chart.shape[1], len(db))):
            v = int(db[x]) * (ch_h - mid_y - 2) // amax
            if v > 0:
                cv2.line(chart, (x, mid_y), (x, mid_y + v),
                          (255, 200, 0), 1)
        p2[sh:] = chart
    _label(p2, "2. SIDE proj (no rotate)  top=HIGH/above bar  bot=BELOW",
            (200, 220, 255))

    # Panel 3: skeleton overlay on the ROTATED crop (rotated only at
    # display time so the overlay lines up). Built by build_skeleton_panel
    # so the dedicated skeleton video uses the exact same picture.
    p3 = build_skeleton_panel(info)

    # Panel 4: motion union
    motion_union = None
    for m in (extras.get("mog2"), extras.get("diff")):
        if m is None: continue
        if motion_union is None: motion_union = m.copy()
        else: motion_union = cv2.bitwise_or(motion_union, m)
    p4 = _overlay_mask(extras.get("raw_crop", crop), motion_union, (0, 255, 0))
    m = info["metrics"]
    _label(p4, "4. motion (MOG2 or diff)  frac=%.3f" % m["motion_frac"])

    # Panel 5: state colour-band + signal printout
    p5 = np.zeros_like(p1)
    bg = STATE_COLOURS.get(state, (60, 60, 60))
    p5[:] = (bg[0] // 4, bg[1] // 4, bg[2] // 4)
    cv2.putText(p5, state, (20, p5.shape[0] // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, bg, 4, cv2.LINE_AA)
    cv2.putText(p5, "success=%s" % success, (20, p5.shape[0] // 2 + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(p5, "failed_attempts=%d" % fail_count,
                (20, p5.shape[0] // 2 + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(p5, "wraps_smoothed=%d" % smoothed,
                (20, p5.shape[0] // 2 + 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(p5, "red_frac=%.4f" % m["red_frac"],
                (20, p5.shape[0] // 2 + 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(p5, "front: wraps=%d placed=%s holes=%d cross=%d pitch=%.0fpx"
                % (m.get("front_wraps", 0), m.get("front_placed", False),
                   m.get("front_holes", 0), m.get("front_crossings", 0),
                   m.get("front_pitch_px", 0.0)),
                (20, p5.shape[0] // 2 + 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 200, 230), 1)
    _label(p5, "5. STATE")

    # Panel 6: optical flow arrows on the raw crop (V8 carry-over,
    # useful for direction information that scalar motion misses)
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
        cv2.putText(p6, "|v|=%.2f" % m["flow_mag"], (8, p6.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    _label(p6, "6. optical-flow")

    # ---------------------------------------------------------------
    # Layout — designed for an eye check, not for compactness.
    #   • Top row: RAW (medium left), BIG FRONT view (large, centre),
    #     YAW-90 side projection (medium right).
    #   • Bottom row: skeleton, motion, optical-flow, STATE — four
    #     equal panels so each method is its own large picture.
    # ---------------------------------------------------------------
    # CONSTANT cell sizes — depend only on the input-frame W,H, never
    # on the dynamic crop dimensions. This is what keeps the writer
    # happy and prevents the FFmpeg "Failed to write frame" warnings
    # we saw before. The crop shape can change every frame as YOLO
    # wiggles, but the panels stay the same size.
    big_w   = int(W * 1.6)            # FRONT view: widest cell
    big_h   = int(H * 1.6)            # square-ish to give the wraps room
    side_w  = W
    side_h  = big_h
    left_w  = W
    left_h  = big_h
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
    # pad bottom row to match top width if needed (always constant)
    if bot.shape[1] != top.shape[1]:
        pad = np.zeros((bot.shape[0], top.shape[1] - bot.shape[1], 3), np.uint8)
        bot = np.hstack([bot, pad])
    upper = np.vstack([top, bot])

    # status strip
    t = max(0, frame_idx) / max(1.0, fps)
    strip = np.zeros((110, upper.shape[1], 3), np.uint8)
    cv2.putText(strip,
        "t=%6.2fs  fr=%d  state=%-11s  front_wraps=%d(sm=%d)%s  rot=%d  succ=%s  fails=%d"
        % (t, frame_idx, state, m.get("front_wraps", 0), smoothed,
           "  PLACED" if m.get("front_placed") else "",
           m["wraps_consensus"], success, fail_count),
        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
        STATE_COLOURS.get(state, (255, 255, 255)), 2)
    cv2.putText(strip,
        "red_frac=%.4f  motion_frac=%.4f  flow=%.2f  edge=%.3f  front_pitch=%.0fpx  skel_pitch=%.1fpx  ang=%s"
        % (m["red_frac"], m["motion_frac"], m["flow_mag"],
           m["edge_density"], m.get("front_pitch_px", 0.0),
           info.get("cable_pitch_px", 0.0),
           "nan" if math.isnan(m["cable_angle_deg"])
                  else "%+.1f" % m["cable_angle_deg"]),
        (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 220, 255), 1)
    cv2.putText(strip,
        "TOP  RAW + YOLO | BIG FRONT view (raw, no rotate) wraps+pitch | "
        "SIDE proj (no rotate) high=above bar / below",
        (12, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
    cv2.putText(strip,
        "BOT  3.skeleton+pitch | 4.motion (MOG2 or diff) | "
        "5.STATE colour | 6.optical-flow",
        (12, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
    composite = np.vstack([upper, strip])
    panels = {"raw": left, "front": p1, "side": p2, "skeleton": p3,
              "motion": p4, "state": p5, "flow": p6}
    return composite, panels


# ============================================================= video driver
def process_video(in_path, finder, pipe, cfg, zoom, out_mp4, out_csv):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        print("  ! cannot open", in_path); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    csv_f = open(out_csv, "w", newline=""); csv_w = csv.writer(csv_f)
    csv_w.writerow(["frame", "time_s", "state", "wraps_smoothed",
                     "wraps_consensus",
                     "front_wraps", "front_placed", "front_crossings",
                     "front_holes", "front_pitch_px",
                     "success", "failed_attempts",
                     "red_area", "red_frac",
                     "motion_area", "motion_frac",
                     "mog2_area", "knn_area", "gray_diff_area",
                     "flow_mag", "edge_density",
                     "cable_angle_deg", "cable_pitch_px",
                     "bar_y", "bar_angle_deg", "bar_w", "bar_h", "bar_src",
                     "thook_box"])
    lp = LowPass()
    stack = MotionStack()
    sm = WrapState(cfg)
    bar_stab = BarStabilizer(cfg)
    smooth_skel = SmoothSkeleton(cfg)
    finder.reset()
    # Per-video sub-dir for state-transition snapshots (one PNG every
    # time the state machine switches). Lets the user flip through
    # the key moments without seeking through the MP4.
    name = os.path.splitext(os.path.basename(out_mp4))[0]
    states_dir = os.path.join(os.path.dirname(out_mp4), f"{name}_states")
    os.makedirs(states_dir, exist_ok=True)

    # Dedicated SKELETON (panel 3) video + snapshot PNGs for analysis.
    skv_cfg   = cfg.get("wrap_state", {}).get("skeleton_video", {})
    skv_on    = bool(skv_cfg.get("enabled", True))
    snap_every = int(skv_cfg.get("snapshot_every", 15))
    W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)  or 640)
    H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    sk_w, sk_h = int(W0 * 1.5), int(H0 * 1.5)
    skel_mp4  = os.path.join(os.path.dirname(out_mp4), f"{name}_skeleton.mp4")
    skel_dir  = os.path.join(os.path.dirname(out_mp4), f"{name}_skeleton_frames")
    skel_writer = None
    if skv_on:
        os.makedirs(skel_dir, exist_ok=True)

    # The 4 view screenshots (raw / front / side / skeleton) saved per snapshot.
    ps_cfg = cfg.get("wrap_state", {}).get("panel_shots", {})
    ps_on  = bool(ps_cfg.get("enabled", True))
    ps_views = ps_cfg.get("views", ["raw", "front", "side", "skeleton"])
    panels_dir = os.path.join(os.path.dirname(out_mp4), f"{name}_panels")
    if ps_on:
        os.makedirs(panels_dir, exist_ok=True)

    prev_state = None; transition_count = 0
    fi, t0 = 0, time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        info = analyze_frame(fr, finder, pipe, cfg, zoom, stack, bar_stab,
                             smooth_skel)
        # Front-view (non-rotated) enclosure-based wrap count is the one
        # the user analyses and the one that drives the state machine.
        smoothed = lp.push(info["metrics"]["front_wraps"])
        state, success, fails = sm.update(
            smoothed,
            info["metrics"]["motion_frac"],
            info["metrics"]["red_area"],
            info["th_box"] is not None,
            placed=info["metrics"].get("front_placed", False))
        panel, panels = render_composite(fr, info, smoothed, state,
                                          success, fails, fi, fps)
        if writer is None:
            ph, pw = panel.shape[:2]
            writer = cv2.VideoWriter(out_mp4,
                cv2.VideoWriter_fourcc(*"mp4v"), fps, (pw, ph), True)
        writer.write(panel)

        # Dedicated skeleton (panel 3) video + snapshot PNGs.
        if skv_on:
            sk = _letterbox(build_skeleton_panel(info), sk_w, sk_h)
            if skel_writer is None:
                skel_writer = cv2.VideoWriter(skel_mp4,
                    cv2.VideoWriter_fourcc(*"mp4v"), fps, (sk_w, sk_h), True)
            skel_writer.write(sk)
            if (state != prev_state) or (info["th_box"] is not None
                                          and fi % max(1, snap_every) == 0):
                cv2.imwrite(os.path.join(
                    skel_dir, f"skel_{fi:05d}_t{fi/fps:06.2f}s_{state}.png"), sk)

        # the 4 view screenshots (raw / front / side / skeleton), same cadence
        if ps_on and ((state != prev_state) or (info["th_box"] is not None
                                                 and fi % max(1, snap_every) == 0)):
            tag = f"{fi:05d}_t{fi/fps:06.2f}s_{state}"
            for vi, vname in enumerate(ps_views, 1):
                pimg = panels.get(vname)
                if pimg is None: continue
                cv2.imwrite(os.path.join(panels_dir, f"{tag}_{vi}{vname}.png"),
                            _letterbox(pimg, sk_w, sk_h))

        # state-transition snapshot
        if state != prev_state:
            transition_count += 1
            png_name = (f"{transition_count:03d}_t{fi/fps:07.2f}s_"
                         f"{prev_state or 'START'}__to__{state}.png")
            cv2.imwrite(os.path.join(states_dir, png_name), panel)
            prev_state = state
        m = info["metrics"]; bar = info.get("bar")
        csv_w.writerow([
            fi, round(fi / fps, 3), state, smoothed, m["wraps_consensus"],
            m.get("front_wraps", 0), int(m.get("front_placed", False)),
            m.get("front_crossings", 0), m.get("front_holes", 0),
            round(m.get("front_pitch_px", 0.0), 2),
            int(success), fails,
            m["red_area"], round(m["red_frac"], 5),
            m["motion_area"], round(m["motion_frac"], 5),
            m["mog2_area"], m["knn_area"], m["gray_diff_area"],
            round(m["flow_mag"], 4), round(m["edge_density"], 5),
            "" if math.isnan(m["cable_angle_deg"])
                else round(m["cable_angle_deg"], 2),
            round(info.get("cable_pitch_px", 0.0), 2),
            info.get("bar_y_rot") or "",
            round(bar["angle"], 2) if bar else "",
            bar["bbox"][2] if bar else "",
            bar["bbox"][3] if bar else "",
            bar.get("source", "") if bar else "",
            ("%d,%d,%d,%d" % info["th_box"]) if info["th_box"] else ""])
        fi += 1
    cap.release()
    if writer: writer.release()
    if skel_writer: skel_writer.release()
    csv_f.close()
    dt = time.time() - t0
    print("  %s -> %s  (%d frames, %.1fs, %.1f fps)  success=%s fails=%d"
          % (os.path.basename(in_path), out_mp4, fi, dt,
             fi / max(1e-3, dt), sm.success, sm.failed_attempts))
    if skv_on:
        print("  skeleton video -> %s   snapshots -> %s/"
              % (skel_mp4, skel_dir))
    if ps_on:
        print("  panel screenshots (%s) -> %s/"
              % ("/".join(ps_views), panels_dir))


def render_summary_plot(csv_path, png_path, video_name):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("  matplotlib unavailable:", e); return
    import csv as _csv
    rows = list(_csv.DictReader(open(csv_path)))
    if not rows: return
    def col(k, cast=float):
        out = []
        for r in rows:
            v = r.get(k, "")
            try: out.append(cast(v) if v != "" else float("nan"))
            except ValueError: out.append(float("nan"))
        return np.array(out)
    t = col("time_s")
    state = [r["state"] for r in rows]
    fig, ax = plt.subplots(5, 1, figsize=(11, 12), sharex=True)
    fig.suptitle("Wrap-state signals — %s" % video_name, fontsize=13)

    # state ribbon
    ribbon = ax[0]
    # paint coloured bands per state
    cmap = {"APPROACH": "#8cc83c", "PLACED": "#3cc8e6",
             "WRAP_ACTIVE": "#ffa500",
             "WRAP_HOLD": "#00dc00", "UNWRAP": "#c850c8",
             "DONE": "#ffc800", "IDLE": "#787878"}
    prev = state[0]; start_t = t[0]
    for i in range(1, len(state)):
        if state[i] != prev:
            ribbon.axvspan(start_t, t[i], color=cmap.get(prev, "#444"),
                            alpha=0.7)
            start_t = t[i]; prev = state[i]
    ribbon.axvspan(start_t, t[-1], color=cmap.get(prev, "#444"), alpha=0.7)
    ribbon.set_yticks([]); ribbon.set_ylabel("state")
    handles = [plt.Rectangle((0,0),1,1, color=c, alpha=0.7, label=s)
                for s, c in cmap.items()]
    ribbon.legend(handles=handles, loc="upper right", ncol=3, fontsize=8)

    ax[1].plot(t, col("front_wraps"), lw=1.0, color="tab:blue",
                label="front_wraps (enclosed)")
    ax[1].plot(t, col("wraps_smoothed"), lw=1.6, color="tab:orange",
                label="smoothed")
    ax[1].plot(t, col("front_crossings"), lw=0.7, color="gray", alpha=0.6,
                label="crossings (incl. drape)")
    ax[1].set_ylabel("wraps"); ax[1].legend(fontsize=8)
    ax[1].grid(True, alpha=0.3)

    ax[2].plot(t, col("red_frac"), color="tab:red", label="red_frac")
    ax[2].plot(t, col("motion_frac"), color="tab:green", label="motion_frac")
    ax[2].set_ylabel("frac of crop"); ax[2].legend(); ax[2].grid(True, alpha=0.3)

    ax[3].plot(t, col("front_pitch_px"), color="tab:brown", lw=1.4,
                label="front wrap pitch [px]")
    ax[3].plot(t, col("cable_pitch_px"), color="tab:purple", lw=0.8,
                alpha=0.7, label="skeleton wrap pitch [px]")
    ax[3].set_ylabel("pitch px"); ax[3].legend(fontsize=8)
    ax[3].grid(True, alpha=0.3)

    ax[4].plot(t, col("flow_mag"), color="tab:cyan", lw=0.9,
                label="optical flow |v|")
    ax[4].plot(t, col("edge_density") * 50, color="gray", lw=0.7,
                label="edge density (×50)")
    ax[4].set_ylabel("flow / edges"); ax[4].set_xlabel("time [s]")
    ax[4].legend(); ax[4].grid(True, alpha=0.3)

    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(png_path, dpi=120); plt.close(fig)
    print("  summary plot ->", png_path)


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
    ap.add_argument("--config", default=CFG_PATH,
                    help="GUI/detection config (tuned in the vision analyzer)")
    ap.add_argument("--program-config", default=PCFG_PATH,
                    help="program-only logic (stabilisers, state, skeleton)")
    ap.add_argument("--zoom",   type=float, default=4.0)
    ap.add_argument("--out",    default=None)
    ap.add_argument("--csv",    default=None)
    args = ap.parse_args()

    # Detection config = exactly what the vision-analyzer GUI produces (the
    # cable mask is built by `pipe` from this file). Program-only logic lives
    # in a SEPARATE file so saving from the GUI can never wipe it; we merge
    # it in so the rest of the code keeps reading a single `cfg`.
    lib = _load_lib(); pipe = lib.load_pipeline(args.config)
    with open(args.config) as f: cfg = json.load(f)
    if os.path.exists(args.program_config):
        with open(args.program_config) as f: cfg.update(json.load(f))
    print("wrap_state_analyzer (V9 front-view v2, 1 Jun — GUI-driven mask) "
          "loaded;\n  detection:", args.config, "\n  program  :",
          args.program_config if os.path.exists(args.program_config)
          else "(defaults)")
    print(" zoom=%.1f  YOLO conf=%s  cable_mask_key=%s"
          % (args.zoom, cfg.get("params", {}).get("YOLO_Conf"),
             cfg.get("cable_mask_key", "rgb_mask")))
    bs = cfg.get("box_stabilizer", {})
    finder = HookFinder(YOLO_PATH,
        max(0.01, cfg.get("params", {}).get("YOLO_Conf", 30) / 100.0),
        ema_alpha_pos=float(bs.get("pos_ema_alpha", 0.20)),
        size_median_n=int(bs.get("size_median_n", 31)),
        pos_deadband_px=float(bs.get("pos_deadband_px", 3.0)),
        size_deadband_px=float(bs.get("size_deadband_px", 4.0)))
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.input is None:
        default_name = cfg.get("wrap_state", {}).get("default_video",
                                                     "20260427_152214")
        videos = []
        d = os.path.join(VID_ROOT, default_name, "rgb.mp4")
        if os.path.isfile(d): videos.append(d)
        for v in sorted(glob.glob(os.path.join(VID_ROOT, "*", "rgb.mp4"))):
            if v not in videos: videos.append(v)
        for v in sorted(glob.glob(os.path.join(_INTERN, "realsense",
                                                "2026_05_20", "recordings",
                                                "*", "rgb.mp4"))):
            if v not in videos: videos.append(v)
        if not videos:
            print("no videos"); return
        print("processing %d video(s) -> %s" % (len(videos), OUT_DIR))
        for v in videos:
            name = os.path.basename(os.path.dirname(v))
            mp4 = os.path.join(OUT_DIR, f"{name}_wrap_state.mp4")
            csvp = os.path.join(OUT_DIR, f"{name}_wrap_state.csv")
            png = os.path.join(OUT_DIR, f"{name}_wrap_state.png")
            print(" -", name)
            process_video(v, finder, pipe, cfg, args.zoom, mp4, csvp)
            render_summary_plot(csvp, png, name)
        return

    path = resolve_input(args.input)
    if not os.path.isfile(path):
        print("cannot find:", args.input); return
    name = os.path.basename(os.path.dirname(path)) or \
            os.path.splitext(os.path.basename(path))[0]
    mp4 = args.out or os.path.join(OUT_DIR, f"{name}_wrap_state.mp4")
    csvp = args.csv or os.path.join(OUT_DIR, f"{name}_wrap_state.csv")
    png = os.path.join(OUT_DIR, f"{name}_wrap_state.png")
    print(" -", name)
    process_video(path, finder, pipe, cfg, args.zoom, mp4, csvp)
    render_summary_plot(csvp, png, name)


if __name__ == "__main__":
    main()
