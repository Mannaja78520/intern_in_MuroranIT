"""Smartphone-video analyzer for the full warp mission.

The realsense YOLO model is trained on the close-up RealSense feed
and DOES NOT generalise to the wide smartphone shot. So this script
does not use YOLO at all — it uses colour + motion only.

What it tracks on
`drone_team_fly_code/19May/VID20260519170002.mp4`:

  • Red cable (HSV+LAB, same banding as the RealSense pipelines).
  • T-hook region (green stand, configurable HSV bounds; falls back
    to a manual ROI from analyzer_config.json).
  • Drone motion (MOG2 + gray frame-diff; we don't try to localise
    each drone individually, only quantify motion magnitude).
  • Cable centre between drone1 and drone2: when both drones'
    motion blobs are detectable above and to the sides of the
    T-hook, we use the midpoint of their centroids as the
    "drone-pair centre".

State machine for the full mission, modelled after the user's
description: TAKEOFF → APPROACH → WRAP_ACTIVE → WRAP_HOLD →
LIFTING → CARRY → DESCENDING → UNWRAP → LANDING.

This module produces the same kind of artifacts as
`wrap_state_analyzer.py`:
   outputs/smartphone_wrap_state.mp4
   outputs/smartphone_wrap_state.csv
   outputs/smartphone_wrap_state.png

Usage (conda env: intern_muroranIT_py312):
  python smartphone_analyzer.py
  python smartphone_analyzer.py --video /path/to/some.mp4
"""
import argparse
import csv
import json
import math
import os
import time
from collections import deque

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(_HERE, "analyzer_config.json")
OUT_DIR = os.path.join(_HERE, "outputs")


# ============================================================= masks (same as V9)
def hsv_red_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0, 60, 40), (12, 255, 255))
    m2 = cv2.inRange(hsv, (160, 60, 40), (180, 255, 255))
    return cv2.bitwise_or(m1, m2)


def lab_red_mask(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    main = cv2.inRange(lab, (0, 145, 100), (255, 255, 175))
    very = cv2.inRange(lab, (0, 160, 0),   (255, 255, 255))
    return cv2.bitwise_or(main, very)


def red_mask_full(bgr, min_area=20):
    m = cv2.bitwise_or(hsv_red_mask(bgr), lab_red_mask(bgr))
    if min_area <= 0: return m
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area: keep[lbl == i] = 255
    return keep


def green_mask(bgr, lo, hi):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, tuple(int(v) for v in lo),
                              tuple(int(v) for v in hi))


# ============================================================= motion + drone proxy
class MotionStack:
    def __init__(self): self.reset()
    def reset(self):
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=400, varThreshold=24, detectShadows=False)
        self.prev_gray = None


def mog2_motion(stack, bgr):
    m = stack.mog2.apply(bgr)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)[1]


def gray_diff(stack, bgr):
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    if stack.prev_gray is None or stack.prev_gray.shape != g.shape:
        stack.prev_gray = g; return np.zeros_like(g)
    d = cv2.absdiff(g, stack.prev_gray); stack.prev_gray = g
    _, m = cv2.threshold(d, 12, 255, cv2.THRESH_BINARY)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))


def detect_drones(motion_mask, thook_roi):
    """Find the two largest motion blobs OUTSIDE the T-hook ROI.

    Returns up to two (cx, cy, area) tuples — the drones' centres
    by proxy (largest moving things in the scene that are not the
    T-hook)."""
    if motion_mask is None: return []
    n, lbl, st, cen = cv2.connectedComponentsWithStats(motion_mask, 8)
    rx, ry, rw, rh = thook_roi
    cands = []
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 200: continue
        cx, cy = float(cen[i][0]), float(cen[i][1])
        if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
            # inside T-hook ROI — assume this is cable/hook motion,
            # not a drone.
            continue
        cands.append((cx, cy, area))
    cands.sort(key=lambda t: -t[2])
    return cands[:2]


# ============================================================= cable analysis inside T-hook ROI
def red_in_roi(red_mask, roi):
    rx, ry, rw, rh = roi
    H, W = red_mask.shape
    rx2, ry2 = min(W, rx + rw), min(H, ry + rh)
    rx = max(0, rx); ry = max(0, ry)
    return red_mask[ry:ry2, rx:rx2]


def wrap_proxy(red_roi):
    """Wrap proxy for the smartphone view: rough count of horizontal
    red runs in the T-hook ROI. Because the bar is on the floor and
    seen at low angle, wraps appear as short red horizontal segments
    along the bar's length."""
    if red_roi.size == 0: return 0, 0
    H, W = red_roi.shape
    row_red = (red_roi > 0).sum(axis=1)
    thr = max(3, int(0.06 * W))
    active = row_red >= thr
    runs = 0; in_run = False
    for v in active:
        if v and not in_run: runs += 1; in_run = True
        elif not v: in_run = False
    return runs, int(red_roi.sum() // 255)


# ============================================================= state machine for the full mission
MISSION_STATES = ["IDLE", "TAKEOFF", "APPROACH", "WRAP_ACTIVE",
                   "WRAP_HOLD", "LIFTING", "CARRY", "DESCENDING",
                   "UNWRAP", "LANDING"]
STATE_COLOURS = {
    "IDLE":        (120, 120, 120),
    "TAKEOFF":     ( 80, 220, 250),
    "APPROACH":    (140, 200,  60),
    "WRAP_ACTIVE": (  0, 165, 255),
    "WRAP_HOLD":   (  0, 220,   0),
    "LIFTING":     (255, 200,   0),
    "CARRY":       (255, 100,  80),
    "DESCENDING":  (255, 150, 150),
    "UNWRAP":      (200,  80, 200),
    "LANDING":     (180, 180, 180),
}


class MissionState:
    """Mission state for the full smartphone clip.

    Robustness tweaks vs the first cut:

      • WARM-UP (`warmup_frames`, default 60 ≈ 2 s @ 30 fps):
        no failed_attempts can be counted during warm-up because the
        background subtractor + median windows are still filling up
        and the wrap-proxy jitters. Without this the analyser counts
        a fake "failure" in the first second.

      • MIN-DWELL (`min_wrap_dwell_frames`, default 15 ≈ 0.5 s):
        a transition from WRAP_ACTIVE/WRAP_HOLD back to APPROACH /
        TAKEOFF / LANDING only counts as a failed attempt if we
        actually stayed in the wrap state for at least 15 frames AND
        the peak wrap count in that cycle was ≥ 1. A 1-frame blip
        does not.

      • STATE-CHANGE HYSTERESIS: any newly-entered state must stay
        active for at least 4 frames (`state_change_dwell`) before
        being recorded — kills the LIFTING/CARRY/LIFTING/CARRY
        strobing seen at end-of-mission.
    """
    def __init__(self, n_succ=2, median_n=15,
                  warmup_frames=60,
                  min_wrap_dwell_frames=15,
                  state_change_dwell=4):
        self.n_succ = n_succ; self.median_n = median_n
        self.warmup_frames = warmup_frames
        self.min_wrap_dwell = min_wrap_dwell_frames
        self.state_change_dwell = state_change_dwell
        self.q_wraps    = deque(maxlen=median_n)
        self.q_motion   = deque(maxlen=median_n)
        self.q_red_roi  = deque(maxlen=median_n)
        self.q_drone_y  = deque(maxlen=median_n)
        self.state = "IDLE"; self.success = False; self.failed_attempts = 0
        self.peak_wraps_in_cycle = 0
        self.prev_med_drone_y = None
        self.frame_count = 0
        self.frames_in_state = 0
        self.frames_in_wrap_run = 0
        self.pending_state = None
        self.pending_state_frames = 0

    def update(self, wraps, motion_frac, red_in_roi_count, drone_pair):
        self.frame_count += 1
        self.q_wraps.append(wraps)
        self.q_motion.append(motion_frac)
        self.q_red_roi.append(red_in_roi_count)
        if drone_pair:
            mean_y = float(np.mean([d[1] for d in drone_pair]))
            self.q_drone_y.append(mean_y)
        else:
            self.q_drone_y.append(self.q_drone_y[-1] if self.q_drone_y else 9999)

        med_wraps  = int(np.median(list(self.q_wraps)))
        med_motion = float(np.median(list(self.q_motion)))
        med_red    = float(np.median(list(self.q_red_roi)))
        med_y      = float(np.median(list(self.q_drone_y))) if self.q_drone_y \
                     else 9999
        dy = (med_y - self.prev_med_drone_y) if self.prev_med_drone_y \
              is not None else 0.0
        self.prev_med_drone_y = med_y

        prev = self.state

        # propose a new state
        if not drone_pair and med_motion < 0.01:
            proposed = "IDLE"
        elif med_wraps >= self.n_succ:
            proposed = "WRAP_HOLD"
        elif med_wraps >= 1 and med_motion >= 0.04:
            proposed = "WRAP_ACTIVE"
        elif med_red > 0 and med_motion < 0.04 and \
                self.peak_wraps_in_cycle >= 1 and not self.success:
            proposed = "WRAP_ACTIVE"
        elif med_motion >= 0.02 and self.state in (
                "WRAP_HOLD", "LIFTING", "CARRY"):
            if dy < -1.0: proposed = "LIFTING"
            elif dy >  1.0: proposed = "DESCENDING"
            else: proposed = "CARRY"
        elif self.success and med_wraps < self.n_succ and med_motion >= 0.03:
            proposed = "UNWRAP"
        elif self.success and med_wraps == 0 and med_motion < 0.03:
            proposed = "LANDING"
        elif not self.success and med_motion >= 0.02:
            proposed = ("TAKEOFF"
                         if self.prev_med_drone_y is None
                            or self.prev_med_drone_y > 600
                         else "APPROACH")
        else:
            proposed = prev

        # apply dwell hysteresis on state changes
        if proposed == prev:
            self.pending_state = None; self.pending_state_frames = 0
            self.frames_in_state += 1
        else:
            if self.pending_state == proposed:
                self.pending_state_frames += 1
            else:
                self.pending_state = proposed; self.pending_state_frames = 1
            if (self.pending_state_frames >= self.state_change_dwell
                    or proposed in ("WRAP_HOLD",)):
                # WRAP_HOLD latches immediately so we don't miss it
                self.state = proposed
                self.frames_in_state = 1
                self.pending_state = None; self.pending_state_frames = 0
            else:
                self.frames_in_state += 1

        if self.state == "WRAP_HOLD" and med_wraps >= self.n_succ:
            self.success = True

        # track time spent in wrap-running states
        if self.state in ("WRAP_ACTIVE", "WRAP_HOLD"):
            self.frames_in_wrap_run += 1
        else:
            # finishing a wrap run
            if prev in ("WRAP_ACTIVE", "WRAP_HOLD") \
                    and self.state in ("APPROACH", "TAKEOFF", "LANDING"):
                long_enough = self.frames_in_wrap_run >= self.min_wrap_dwell
                past_warmup = self.frame_count > self.warmup_frames
                if (long_enough and past_warmup
                        and self.peak_wraps_in_cycle < self.n_succ
                        and not self.success):
                    self.failed_attempts += 1
                self.peak_wraps_in_cycle = 0
            self.frames_in_wrap_run = 0

        self.peak_wraps_in_cycle = max(self.peak_wraps_in_cycle, med_wraps)
        return self.state


# ============================================================= drawing helpers
def _label(img, txt, fg=(255, 255, 255)):
    cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, fg, 1, cv2.LINE_AA)
    return img


def _overlay(img, mask, color, alpha=0.55):
    if mask is None: return img
    sel = mask > 0
    out = img.copy()
    if sel.any():
        out[sel] = ((1 - alpha) * out[sel]
                     + alpha * np.array(color)).astype(np.uint8)
    return out


def render_panel(frame, red_mask, motion_mask, thook_roi, drone_pair,
                  state, success, fails, wraps, red_count,
                  motion_frac, frame_idx, fps, pair_centre=None):
    H, W = frame.shape[:2]
    # left = original + overlays
    left = _overlay(frame, red_mask, (0, 0, 255), 0.55)
    rx, ry, rw, rh = thook_roi
    cv2.rectangle(left, (rx, ry), (rx + rw, ry + rh), (0, 220, 0), 2)
    cv2.putText(left, "T-hook ROI", (rx, max(12, ry - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2, cv2.LINE_AA)
    for (cx, cy, area) in drone_pair:
        cv2.circle(left, (int(cx), int(cy)), 12, (255, 160, 0), 2)
        cv2.putText(left, "drone", (int(cx) + 14, int(cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 1)
    if pair_centre is not None:
        cv2.drawMarker(left, (int(pair_centre[0]), int(pair_centre[1])),
                        (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(left, "pair centre", (int(pair_centre[0]) + 12,
                                            int(pair_centre[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    _label(left, "MISSION view  state=%s  success=%s  fails=%d"
                 % (state, success, fails),
            STATE_COLOURS.get(state, (255, 255, 255)))

    # right column: motion + status text
    right_w = W // 2
    mm = motion_mask if motion_mask is not None else np.zeros((H, W), np.uint8)
    motion = cv2.cvtColor(mm, cv2.COLOR_GRAY2BGR)
    motion = cv2.resize(motion, (right_w, H // 2))
    _label(motion, "MOG2 motion  frac=%.3f" % motion_frac)

    status = np.zeros((H - H // 2, right_w, 3), np.uint8)
    col = STATE_COLOURS.get(state, (255, 255, 255))
    status[:] = (col[0] // 4, col[1] // 4, col[2] // 4)
    cv2.putText(status, state, (16, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 4, cv2.LINE_AA)
    cv2.putText(status, "t=%5.1fs  fr=%d" % (frame_idx / fps, frame_idx),
                (16, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(status, "wraps_proxy=%d   red_roi_px=%d" % (wraps, red_count),
                (16, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(status, "success=%s   fails=%d" % (success, fails),
                (16, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (200, 220, 255), 1, cv2.LINE_AA)
    if pair_centre is not None:
        cv2.putText(status,
                    "pair centre @ x=%.0f y=%.0f" % pair_centre,
                    (16, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (180, 255, 255), 1, cv2.LINE_AA)

    right = np.vstack([motion, status])
    composite = np.hstack([left, right])
    return composite


# ============================================================= driver
def process(video_path, cfg, out_mp4, out_csv, downscale=1.0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("cannot open:", video_path); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sm = MissionState(n_succ=2)
    stack = MotionStack()
    cfg_sm = cfg.get("wrap_state", {}).get("smartphone", {})
    base_roi = cfg_sm.get("thook_roi_xywh", [380, 320, 360, 280])
    green_lo = cfg_sm.get("green_hsv_lo", [35, 60, 60])
    green_hi = cfg_sm.get("green_hsv_hi", [85, 255, 255])

    csv_f = open(out_csv, "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["frame", "time_s", "state", "wraps_proxy",
                     "red_in_roi_px", "red_total_px",
                     "motion_frac", "n_drones",
                     "drone1_x", "drone1_y", "drone2_x", "drone2_y",
                     "pair_centre_x", "pair_centre_y",
                     "success", "failed_attempts"])

    name = os.path.splitext(os.path.basename(out_mp4))[0]
    states_dir = os.path.join(os.path.dirname(out_mp4), f"{name}_states")
    os.makedirs(states_dir, exist_ok=True)
    prev_state = None; transition_count = 0

    writer = None; fi = 0; t0 = time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        if downscale != 1.0:
            fr = cv2.resize(fr, (0, 0), fx=downscale, fy=downscale)
        # adapt the configured ROI if we downscaled
        roi = list(base_roi)
        if downscale != 1.0:
            roi = [int(v * downscale) for v in roi]

        red_mask    = red_mask_full(fr, min_area=15)
        motion_mask = mog2_motion(stack, fr)
        gd_mask     = gray_diff(stack, fr)
        motion_union = cv2.bitwise_or(motion_mask, gd_mask)
        # green-based T-hook localisation (refines configured ROI)
        gmask = green_mask(fr, green_lo, green_hi)
        gmask = cv2.morphologyEx(gmask, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        ng, glbl, gst, _ = cv2.connectedComponentsWithStats(gmask, 8)
        best = None
        for i in range(1, ng):
            a = int(gst[i, cv2.CC_STAT_AREA])
            if a < 400: continue
            if best is None or a > best[0]:
                best = (a, gst[i, cv2.CC_STAT_LEFT],
                         gst[i, cv2.CC_STAT_TOP],
                         gst[i, cv2.CC_STAT_WIDTH],
                         gst[i, cv2.CC_STAT_HEIGHT])
        if best is not None:
            pad_x = max(80, int(best[3] * 0.5))
            pad_y = max(80, int(best[4] * 0.5))
            roi = [max(0, best[1] - pad_x), max(0, best[2] - pad_y),
                   best[3] + 2 * pad_x, best[4] + 2 * pad_y]

        red_roi = red_in_roi(red_mask, roi)
        wraps, red_count = wrap_proxy(red_roi)
        red_total = int(red_mask.sum() // 255)
        motion_frac = float(cv2.countNonZero(motion_union)) \
                       / max(1, motion_union.size)
        drone_pair = detect_drones(motion_mask, roi)
        pair_centre = None
        if len(drone_pair) == 2:
            pair_centre = (
                0.5 * (drone_pair[0][0] + drone_pair[1][0]),
                0.5 * (drone_pair[0][1] + drone_pair[1][1]))

        state = sm.update(wraps, motion_frac, red_count, drone_pair)

        panel = render_panel(fr, red_mask, motion_union, roi, drone_pair,
                              state, sm.success, sm.failed_attempts,
                              wraps, red_count, motion_frac, fi, fps,
                              pair_centre)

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

        d1 = drone_pair[0] if len(drone_pair) >= 1 else (None, None, None)
        d2 = drone_pair[1] if len(drone_pair) >= 2 else (None, None, None)
        csv_w.writerow([
            fi, round(fi / fps, 3), state, wraps, red_count, red_total,
            round(motion_frac, 5), len(drone_pair),
            "" if d1[0] is None else round(d1[0], 1),
            "" if d1[1] is None else round(d1[1], 1),
            "" if d2[0] is None else round(d2[0], 1),
            "" if d2[1] is None else round(d2[1], 1),
            "" if pair_centre is None else round(pair_centre[0], 1),
            "" if pair_centre is None else round(pair_centre[1], 1),
            int(sm.success), sm.failed_attempts])
        fi += 1
    cap.release()
    if writer: writer.release()
    csv_f.close()
    dt = time.time() - t0
    print("smartphone -> %s   %d frames  %.1fs  %.1f fps   "
          "success=%s  fails=%d"
          % (out_mp4, fi, dt, fi / max(1e-3, dt), sm.success,
             sm.failed_attempts))


def render_summary_plot(csv_path, png_path, video_name):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("matplotlib unavailable:", e); return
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
    t = col("time_s"); state = [r["state"] for r in rows]
    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    fig.suptitle("Mission state — %s" % video_name, fontsize=13)
    cmap = {s: '#%02x%02x%02x' % tuple(reversed(STATE_COLOURS.get(s, (60,60,60))))
            for s in MISSION_STATES}
    prev = state[0]; start_t = t[0]
    for i in range(1, len(state)):
        if state[i] != prev:
            ax[0].axvspan(start_t, t[i], color=cmap.get(prev, "#444"),
                           alpha=0.8)
            start_t = t[i]; prev = state[i]
    ax[0].axvspan(start_t, t[-1], color=cmap.get(prev, "#444"), alpha=0.8)
    ax[0].set_yticks([]); ax[0].set_ylabel("mission state")
    handles = [plt.Rectangle((0,0),1,1, color=cmap[s], alpha=0.8, label=s)
                for s in MISSION_STATES]
    ax[0].legend(handles=handles, loc="upper right", ncol=3, fontsize=7)

    ax[1].plot(t, col("wraps_proxy"), lw=1.0, color="tab:orange")
    ax[1].set_ylabel("wrap proxy"); ax[1].grid(True, alpha=0.3)

    ax[2].plot(t, col("motion_frac"), lw=0.8, color="tab:green",
                label="motion_frac")
    ax[2].plot(t, col("red_in_roi_px") / max(1, col("red_in_roi_px").max()),
                lw=0.8, color="tab:red", label="red_in_roi (norm)")
    ax[2].set_ylabel("motion / red"); ax[2].legend(); ax[2].grid(True, alpha=0.3)

    ax[3].plot(t, col("pair_centre_x"), lw=0.7, label="pair centre x")
    ax[3].plot(t, col("pair_centre_y"), lw=0.7, label="pair centre y")
    ax[3].set_ylabel("pair centre px"); ax[3].set_xlabel("time [s]")
    ax[3].legend(); ax[3].grid(True, alpha=0.3)

    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(png_path, dpi=120); plt.close(fig)
    print("summary plot ->", png_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=CFG_PATH)
    ap.add_argument("--video", default=None,
        help="override video path (defaults to wrap_state.smartphone.video)")
    ap.add_argument("--downscale", type=float, default=0.5,
        help="downscale factor (1.0=no resize; 1080p->540p is faster)")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(args.config) as f: cfg = json.load(f)
    video = args.video or cfg.get("wrap_state", {}).get(
        "smartphone", {}).get("video")
    if not video or not os.path.isfile(video):
        print("no smartphone video:", video); return
    print("processing smartphone video:", video)
    out_mp4 = os.path.join(OUT_DIR, "smartphone_wrap_state.mp4")
    out_csv = os.path.join(OUT_DIR, "smartphone_wrap_state.csv")
    out_png = os.path.join(OUT_DIR, "smartphone_wrap_state.png")
    process(video, cfg, out_mp4, out_csv, downscale=args.downscale)
    render_summary_plot(out_csv, out_png, "smartphone full mission")


if __name__ == "__main__":
    main()
