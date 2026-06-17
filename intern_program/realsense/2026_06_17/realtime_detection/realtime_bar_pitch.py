"""17-Jun v5 - REALTIME bar-pitch via RealSense D435i.

Same YOLO-pose + cable-detection pipeline as 12-Jun v4, but the frame source
is the RealSense D435i live camera instead of a recorded video file.

Camera intrinsics (fx/fy/cx/cy) are read directly from the camera profile so
mm/px calibration requires no manual entry.

Self-contained: all geometry (ported from v3 bar_pitch_manual), cable pipeline
lib, and YOLO pose logic live in this folder — no cross-folder imports.

Run (conda env: intern_muroranIT_py312):

  python realtime_bar_pitch.py
  python realtime_bar_pitch.py --bar-length-mm 185
  python realtime_bar_pitch.py --config /path/to/config.json

Controls:
  q         quit
  SPACE     freeze / unfreeze the displayed frame
  s or p    save the current canvas to outputs/
  k         cycle L/M/R marker mode  (full → small → hidden → full)
  i         toggle HUD description panel
  t         toggle top control banner
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

# Self-contained: pipeline lib is in the same folder
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import analyzer_pipeline_lib  # noqa: E402

try:
    import pyrealsense2 as rs
    _HAS_RS = True
except ImportError:
    _HAS_RS = False

OUT_DIR     = os.path.join(_HERE, "outputs")
CONFIG_PATH = os.path.join(_HERE, "config.json")

FONT      = cv2.FONT_HERSHEY_SIMPLEX
COL_L     = (80, 180, 255)
COL_M     = (0, 255, 255)
COL_R     = (120, 255, 120)
COL_BAR   = (255, 255, 255)
COL_CABLE = (255, 120, 255)
COL_ABOVE = (0, 200, 255)
COL_BELOW = (255, 180, 0)
CAPTION_H = 20

RS_W, RS_H, RS_FPS = 640, 480, 30


# ============================================================ config
def load_config(path):
    with open(path) as f:
        return json.load(f)


# ============================================================ geometry  (ported from v3 bar_pitch_manual)
def _ray(u, v, K):
    return ((u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], 1.0)


def bar_geometry(L, M, R, K, bar_len, m_frac=0.5):
    """Compute bar depth + angle from 3 marked points and known physical length.
    Pure pinhole geometry — no depth sensor needed.  See v3/bar_pitch_manual.py
    for the full derivation."""
    if L is None or R is None:
        return None
    lu, lv = L
    ru, rv = R
    dx, dy = ru - lu, rv - lv
    px_len = math.hypot(dx, dy)
    if px_len < 1.0:
        return None
    g = {
        "px_len": px_len,
        "in_plane_deg": math.degrees(math.atan2(dy, dx)),
        "mm_per_px": bar_len / px_len,
        "Z_fronto_mm": K["fx"] * bar_len / px_len,
        "has_tilt": False, "m_frac": m_frac, "m_img_frac": None,
        "M_mm": m_frac * bar_len,
        "LM_px": None, "MR_px": None,
        "mm_per_px_before": bar_len / px_len,
        "mm_per_px_after": bar_len / px_len,
        "Z_L_mm": None, "Z_R_mm": None, "Z_mid_mm": None,
        "len3d_mm": None, "out_of_plane_deg": None, "nearer": None,
    }
    a = _ray(lu, lv, K)
    b = _ray(ru, rv, K)
    s = min(max(m_frac, 1e-3), 1.0 - 1e-3)
    if M is not None:
        mu, mv = M
        t = ((mu - lu) * dx + (mv - lv) * dy) / (dx * dx + dy * dy)
        t = min(max(t, 1e-3), 1.0 - 1e-3)
        g["m_img_frac"] = t
        g["LM_px"] = t * px_len
        g["MR_px"] = (1.0 - t) * px_len
        g["mm_per_px_before"] = (g["M_mm"] / g["LM_px"] if g["LM_px"] > 1e-6 else 0.0)
        g["mm_per_px_after"] = ((bar_len - g["M_mm"]) / g["MR_px"]
                                if g["MR_px"] > 1e-6 else 0.0)
        k = (s / (1.0 - s)) * ((1.0 - t) / t)   # Z_L / Z_R
        vx, vy, vz = k * a[0] - b[0], k * a[1] - b[1], k - 1.0
        denom = math.sqrt(vx * vx + vy * vy + vz * vz)
        if denom > 1e-9:
            Z_R = bar_len / denom
            Z_L = k * Z_R
            A = (Z_L * a[0], Z_L * a[1], Z_L)
            B = (Z_R * b[0], Z_R * b[1], Z_R)
            g["Z_L_mm"], g["Z_R_mm"] = Z_L, Z_R
            g["Z_mid_mm"] = 0.5 * (Z_L + Z_R)
            g["len3d_mm"] = math.dist(A, B)
            dZ = Z_L - Z_R
            g["out_of_plane_deg"] = math.degrees(
                math.asin(max(-1.0, min(1.0, dZ / bar_len))))
            g["nearer"] = "RIGHT" if dZ > 0 else ("LEFT" if dZ < 0 else "even")
            g["has_tilt"] = True
    if not g["has_tilt"]:
        g["Z_L_mm"] = g["Z_R_mm"] = g["Z_mid_mm"] = g["Z_fronto_mm"]
    return g


def analyze_cable(cable, L, R, g, bar_len):
    """Project cable touch points onto the bar -> position in mm, then pitch."""
    if not cable or L is None or R is None or g is None:
        return [], []
    lu, lv = L
    ru, rv = R
    dx, dy = ru - lu, rv - lv
    L2 = dx * dx + dy * dy
    nx, ny = dy, -dx
    nlen = math.hypot(nx, ny) or 1.0
    Z_L = g.get("Z_L_mm")
    Z_R = g.get("Z_R_mm")
    marks = []
    for (u, v) in cable:
        t = ((u - lu) * dx + (v - lv) * dy) / L2
        perp = ((u - lu) * nx + (v - lv) * ny) / nlen
        tc = min(max(t, 0.0), 1.0)
        if Z_L and Z_R:
            s = tc * Z_L / (Z_R * (1.0 - tc) + tc * Z_L)
        else:
            s = tc
        marks.append({"u": u, "v": v, "t": t, "perp_px": perp,
                      "pos_mm": s * bar_len,
                      "pos_mm_linear": tc * bar_len,
                      "above": perp > 0})
    marks.sort(key=lambda m: m["pos_mm"])
    pitches = [marks[i + 1]["pos_mm"] - marks[i]["pos_mm"]
               for i in range(len(marks) - 1)]
    return marks, pitches


def _linear_pitch(marks):
    lin = sorted(m["pos_mm_linear"] for m in marks)
    return [lin[i + 1] - lin[i] for i in range(len(lin) - 1)]


# ============================================================ drawing  (ported from v3)
def _dashed(img, p0, p1, col, gap=10, th=1):
    p0 = np.array(p0, float)
    p1 = np.array(p1, float)
    d = np.linalg.norm(p1 - p0)
    if d < 1:
        return
    n = int(d // gap)
    for i in range(0, n, 2):
        a = p0 + (p1 - p0) * (i / max(n, 1))
        b = p0 + (p1 - p0) * (min(i + 1, n) / max(n, 1))
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), col, th, cv2.LINE_AA)


def orig_to_disp(ou, ov, x0, y0, scale):
    return (int(round((ou - x0) * scale)), int(round((ov - y0) * scale)))


def make_view(rgb, crop, max_w, max_h, extra_zoom=1.0):
    x0, y0, x1, y1 = crop
    x0 = max(0, min(x0, rgb.shape[1] - 2))
    y0 = max(0, min(y0, rgb.shape[0] - 2))
    x1 = max(x0 + 2, min(x1, rgb.shape[1]))
    y1 = max(y0 + 2, min(y1, rgb.shape[0]))
    sub = rgb[y0:y1, x0:x1]
    base  = min(max_w / sub.shape[1], max_h / sub.shape[0])
    scale = base * extra_zoom
    out_w = max(1, int(round(sub.shape[1] * scale)))
    out_h = max(1, int(round(sub.shape[0] * scale)))
    disp  = cv2.resize(sub, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return disp, x0, y0, scale


def draw_overlay(disp, x0, y0, scale, pts, cable, g, cfg, bar_len,
                 marker_mode="full"):
    def od(p):
        return orig_to_disp(p[0], p[1], x0, y0, scale)

    L, M, R = pts.get("L"), pts.get("M"), pts.get("R")
    if L and R:
        dl, dr = od(L), od(R)
        cv2.line(disp, dl, dr, COL_BAR, 2, cv2.LINE_AA)
        dx, dy = R[0] - L[0], R[1] - L[1]
        nlen = math.hypot(dx, dy) or 1.0
        nx, ny = dy / nlen, -dx / nlen
        ab = cfg["side_panel"]["above_band_px"]
        bl_px = cfg["side_panel"]["below_band_px"]
        for (off, col) in ((ab, COL_ABOVE), (-bl_px, COL_BELOW)):
            a = od((L[0] + nx * off, L[1] + ny * off))
            b = od((R[0] + nx * off, R[1] + ny * off))
            _dashed(disp, a, b, col, 12, 1)
        Z_L = g.get("Z_L_mm") if g else None
        Z_R = g.get("Z_R_mm") if g else None
        ruler_mm = cfg.get("side_panel", {}).get("ruler_mm", 20)
        mm = 0.0
        while mm <= bar_len + 1e-6:
            s = mm / bar_len
            t = (s * Z_R / (Z_L * (1 - s) + s * Z_R)) if (Z_L and Z_R) else s
            bd = od((L[0] + t * dx, L[1] + t * dy))
            major = (round(mm) % 40 == 0)
            ln = 11 if major else 6
            cv2.line(disp,
                     (int(bd[0] + nx * 2), int(bd[1] + ny * 2)),
                     (int(bd[0] + nx * ln), int(bd[1] + ny * ln)),
                     (210, 210, 210), 1, cv2.LINE_AA)
            if major:
                cv2.putText(disp, "%d" % round(mm),
                            (int(bd[0] + nx * (ln + 9) - 8),
                             int(bd[1] + ny * (ln + 9))),
                            FONT, 0.34, (210, 210, 210), 1, cv2.LINE_AA)
            mm += ruler_mm
    for p, col, tag in ((L, COL_L, "L"), (M, COL_M, "M"), (R, COL_R, "R")):
        if p and marker_mode != "hidden":
            d = od(p)
            if marker_mode == "small":
                cv2.circle(disp, d, 3, col, -1)
            else:
                cv2.drawMarker(disp, d, col, cv2.MARKER_TILTED_CROSS, 22, 2)
                cv2.circle(disp, d, 11, col, 2)
                cv2.putText(disp, tag, (d[0] + 12, d[1] - 10),
                            FONT, 0.7, col, 2, cv2.LINE_AA)
    if L and R:
        dx, dy = R[0] - L[0], R[1] - L[1]
        L2 = dx * dx + dy * dy
        for i, (u, v) in enumerate(cable):
            t = ((u - L[0]) * dx + (v - L[1]) * dy) / L2
            foot = (L[0] + t * dx, L[1] + t * dy)
            cv2.line(disp, od(foot), od((u, v)), COL_CABLE, 1, cv2.LINE_AA)
            d = od((u, v))
            cv2.circle(disp, d, 6, COL_CABLE, -1)
            cv2.putText(disp, str(i + 1), (d[0] + 7, d[1] - 7),
                        FONT, 0.5, COL_CABLE, 1, cv2.LINE_AA)


def side_strip(marks, bar_len, cfg, g=None):
    sp   = cfg["side_panel"]
    half = sp["strip_h_px"]
    ab   = max(1, sp["above_band_px"])
    bl   = max(1, sp["below_band_px"])
    W    = 620
    img  = np.full((2 * half + 44, W, 3), 28, np.uint8)
    cy   = half + 20
    pad  = 30

    def x_of(mm):
        return int(pad + (W - 2 * pad) * max(0.0, min(1.0, mm / bar_len)))

    M_mm = g["M_mm"] if g else bar_len * 0.5
    xM   = x_of(M_mm)
    cv2.rectangle(img, (pad, 12), (W - pad, cy), (44, 38, 30), -1)
    cv2.line(img, (pad, cy), (W - pad, cy), COL_BAR, 2, cv2.LINE_AA)
    cv2.line(img, (xM, 12), (xM, 2 * half + 10), (70, 90, 70), 1, cv2.LINE_AA)
    cv2.putText(img,
                "ABOVE the bar line (px)   (along the bar 0-%.0f mm)" % bar_len,
                (pad, 26), FONT, 0.42, COL_ABOVE, 1, cv2.LINE_AA)
    cv2.putText(img, "BELOW",
                (pad, 2 * half + 14), FONT, 0.42, COL_BELOW, 1, cv2.LINE_AA)
    for mm, lab, col in ((0.0, "0", (170, 170, 170)),
                         (M_mm, "M %.0f" % M_mm, COL_M),
                         (bar_len, "%.0f" % bar_len, (170, 170, 170))):
        x = x_of(mm)
        cv2.line(img, (x, cy - 5), (x, cy + 5), col, 1)
        cv2.putText(img, lab, (x - 12, cy + 18), FONT, 0.4, col, 1, cv2.LINE_AA)
    for i, m in enumerate(marks):
        x = x_of(m["pos_mm"])
        if m["above"]:
            h = int(min(m["perp_px"], ab) / ab * (half - 8))
            y = cy - h
            col = COL_ABOVE
        else:
            h = int(min(-m["perp_px"], bl) / bl * (half - 8))
            y = cy + h
            col = COL_BELOW
        cv2.line(img, (x, cy), (x, y), col, 2, cv2.LINE_AA)
        cv2.circle(img, (x, y), 5, col, -1)
        cv2.putText(img, "%d:%dpx" % (i + 1, int(round(m["perp_px"]))),
                    (x - 14, y - 8 if m["above"] else y + 18),
                    FONT, 0.42, col, 1, cv2.LINE_AA)
    above_n = sum(1 for m in marks if m["above"])
    cv2.putText(img,
                "above marks: %d / %d   (bar range 0-%.0f mm)"
                % (above_n, len(marks), bar_len),
                (pad, 2 * half + 34), FONT, 0.46, (220, 220, 220), 1, cv2.LINE_AA)
    return img


def hud_lines(g, marks, pitches, bar_len, fidx, mode):
    """Compact HUD — fixed-width friendly, short labels."""
    lines = ["LIVE f%d  bar %.0fmm  [%s]" % (fidx, bar_len, mode)]
    if g is None:
        lines.append("no T-hook detected")
        return lines
    if g["has_tilt"]:
        lines.append("slope %+.1fde g  OOP %+.1fdeg  (%s)"
                     % (g["in_plane_deg"], g["out_of_plane_deg"], g["nearer"]))
    else:
        lines.append("slope %+.1fdeg  (no tilt)" % g["in_plane_deg"])
    if g["m_img_frac"] is not None:
        lines.append("1px: L-M=%.2fmm  M-R=%.2fmm  avg=%.2f"
                     % (g["mm_per_px_before"], g["mm_per_px_after"], g["mm_per_px"]))
        lines.append("M: %.0fmm  (phys %.2f  img %.2f)"
                     % (g["M_mm"], g["m_frac"], g["m_img_frac"]))
    else:
        lines.append("1px = %.2fmm  (linear)" % g["mm_per_px"])
    if marks:
        lines.append("cable: " + "  ".join("%.0fmm" % m["pos_mm"] for m in marks))
    if pitches:
        lin  = sorted(m["pos_mm_linear"] for m in marks)
        plin = [lin[i + 1] - lin[i] for i in range(len(lin) - 1)]
        if g["has_tilt"]:
            lines.append("pitch scale " + "  ".join("%.1f" % p for p in pitches)
                         + "  (mean %.1f)" % (sum(pitches) / len(pitches)))
            lines.append("pitch linear = " + "  ".join("%.1f" % p for p in plin)
                         + "  (mean %.1f)" % (sum(plin) / len(plin)))
        else:
            lines.append("pitch  " + "  ".join("%.1f" % p for p in pitches)
                         + "  (mean %.1f)" % (sum(pitches) / len(pitches)))
    return lines


def text_panel(lines, w=320, line_h=20, scale=0.44):
    """Fixed-width HUD panel.  `w` is EXACT — the panel is always this wide
    so the right column never changes size between frames."""
    img = np.full((line_h * len(lines) + 10, w, 3), 18, np.uint8)
    y = line_h - 4
    for s in lines:
        cv2.putText(img, s, (8, y), FONT, scale, (235, 235, 235), 1, cv2.LINE_AA)
        y += line_h
    return img


def _pad_w(img, w):
    if img.shape[1] >= w:
        return img
    out = np.zeros((img.shape[0], w, 3), np.uint8)
    out[:, :img.shape[1]] = img
    return out


def _pad_h(img, h):
    if img.shape[0] >= h:
        return img
    out = np.zeros((h, img.shape[1], 3), np.uint8)
    out[:img.shape[0]] = img
    return out


def _vstack(imgs):
    w = max(i.shape[1] for i in imgs)
    return np.vstack([_pad_w(i, w) for i in imgs])


def _hstack(imgs):
    h = max(i.shape[0] for i in imgs)
    return np.hstack([_pad_h(i, h) for i in imgs])


def _labelled(panel_img, text, color=(0, 255, 255)):
    h, w = panel_img.shape[:2]
    out = np.full((h + CAPTION_H, w, 3), 18, np.uint8)
    out[CAPTION_H:CAPTION_H + h, 0:w] = panel_img
    cv2.putText(out, text, (4, CAPTION_H - 6), FONT, 0.42, color, 1, cv2.LINE_AA)
    return out


def raw_thumb(frame, crop, tw=240):
    fh, fw = frame.shape[:2]
    th = int(tw * fh / fw)
    thumb = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
    sx, sy = tw / fw, th / fh
    x0, y0, x1, y1 = crop
    cv2.rectangle(thumb,
                  (int(x0 * sx), int(y0 * sy)),
                  (int(x1 * sx), int(y1 * sy)),
                  (0, 255, 255), 1)
    return _labelled(thumb, "RAW (focus = box)")


def clean_panel(clean_disp):
    return _labelled(clean_disp, "FOCUS (no overlay)", (200, 200, 200))


def compose_realtime(annotated, main_view, raw, hud_img, strip):
    """Layout  (left → right):
      1. bar + markers  (LEFT, large  — same position as v4)
      2. WRAP VIEW      (middle, large — clean + cable tint)
      3. raw + HUD      (right column, stacked — smaller than both main panels)
      BOTTOM: side strip
    Both main panels use the stable crop so neither jumps.
    """
    sp       = np.full((1, 8, 3), 18, np.uint8)
    annotated = _labelled(annotated, "bar + markers", (255, 255, 255))
    main_view = _labelled(main_view, "WRAP VIEW  (cable tint  -  no markers)", (0, 255, 180))
    right_col = _vstack([raw, hud_img]) if hud_img is not None else raw
    row = [annotated, sp, main_view, sp, right_col]
    return _vstack([_hstack(row), strip])


# ============================================================ YOLO pose + cable  (ported from v4)
_POSE_MODEL = None


def load_pose(cfg):
    global _POSE_MODEL
    if _POSE_MODEL is None:
        from ultralytics import YOLO
        _POSE_MODEL = YOLO(cfg["pose"]["model_path"])
    return _POSE_MODEL


def load_cable_pipeline(cfg):
    """Load the cable-detection pipeline from the JSON config in this folder."""
    cfg_path = os.path.join(_HERE, cfg["cable"].get("config", "analyzer_config.json"))
    return analyzer_pipeline_lib.load_pipeline(cfg_path)


def pose_bar(frame, model, cfg):
    """YOLO-pose -> (kp_xy [3,2], box, box_conf, kpt_min) or None.
    Keypoints: 0=Left  1=Right  2=Middle."""
    res = model(frame, conf=cfg["pose"]["conf"], verbose=False)[0]
    if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
        return None
    confs = res.boxes.conf.cpu().numpy()
    i = int(np.argmax(confs))
    kp = res.keypoints.data[i].cpu().numpy()     # (3,3): x, y, conf
    if kp.shape[0] < 3:
        return None
    kmin = float(np.min(kp[:, 2]))
    if kmin < cfg["pose"]["kpt_conf"]:
        return None
    box = [int(v) for v in res.boxes.xyxy[i].cpu().numpy()]
    return kp[:, :2].astype(float), box, float(confs[i]), kmin


def collinear_fix(pts3):
    """Project 3 keypoints onto their PCA best-fit line (total least squares)."""
    P = np.asarray(pts3, float)
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c)
    d = vt[0]
    return c + np.outer((P - c) @ d, d)


def get_cable_mask(frame, ir, pipe, cfg):
    """Get cable binary mask from the analyzer pipeline.
    Passes IR too so 'combined'/'ir_mask' keys work for live D435i streams."""
    key = cfg["cable"].get("cable_mask_key", "rgb_mask")
    m = pipe.final_mask(frame, ir_image=ir, key=key)
    if m is None:
        return np.zeros(frame.shape[:2], np.uint8)
    if m.ndim == 3:
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    return m


def cable_touches(mask, L, R, cfg):
    """Scan along the bar; cable runs crossing within near_band_px become touch marks."""
    if mask is None or L is None or R is None:
        return []
    h, w = mask.shape[:2]
    lu, lv = L
    ru, rv = R
    dx, dy = ru - lu, rv - lv
    blen = math.hypot(dx, dy)
    if blen < 2:
        return []
    ux, uy = dx / blen, dy / blen
    nx, ny = dy / blen, -dx / blen     # bar normal (+ve = above / image up)
    c = cfg["cable"]
    near     = int(c.get("near_band_px",  6))
    scan_up  = int(c.get("above_scan_px", 80))
    min_run  = int(c.get("min_run_px",    4))
    min_gap  = int(c.get("min_gap_px",   10))

    def cable_at(bx, by, o):
        x, y = int(round(bx + nx * o)), int(round(by + ny * o))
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
                cs = (i + j) / 2.0
                bx, by = lu + ux * cs, lv + uy * cs
                ha = 0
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


class Smoother:
    """EMA low-pass on the 3 keypoints to damp per-frame jitter."""
    def __init__(self, alpha):
        self.alpha = alpha
        self.prev  = None

    def __call__(self, P):
        if self.prev is None or self.alpha >= 1.0:
            self.prev = P
        else:
            self.prev = self.alpha * P + (1 - self.alpha) * self.prev
        return self.prev


class CropSmoother:
    """EMA on the crop-box (cx, cy, bw, bh) so the zoom view pans smoothly
    instead of snapping to each new YOLO box.  When the bar is not detected,
    the last known crop is held — so the view never jumps to full-frame."""

    def __init__(self, alpha=0.18):
        self.alpha  = alpha
        self._state = None   # np.array [cx, cy, bw, bh]

    def update(self, padded_crop_or_none, frame_shape):
        """Feed a (x0,y0,x1,y1) padded crop or None. Returns smoothed tuple."""
        if padded_crop_or_none is not None:
            x0, y0, x1, y1 = padded_crop_or_none
            curr = np.array([(x0 + x1) / 2, (y0 + y1) / 2,
                             x1 - x0, y1 - y0], float)
            self._state = (curr if self._state is None
                           else self.alpha * curr + (1 - self.alpha) * self._state)
        if self._state is None:
            fh, fw = frame_shape[:2]
            return (0, 0, fw, fh)     # no history yet: show full frame
        cx, cy, bw, bh = self._state
        fh, fw = frame_shape[:2]
        return (max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2)),
                min(fw, int(cx + bw / 2)), min(fh, int(cy + bh / 2)))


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


def box_crop(box, shape, pad_frac):
    h, w = shape[:2]
    x1, y1, x2, y2 = box
    pw = (x2 - x1) * pad_frac
    ph = (y2 - y1) * pad_frac
    return (max(0, int(x1 - pw)), max(0, int(y1 - ph)),
            min(w, int(x2 + pw)), min(h, int(y2 + ph)))


def analyze_frame(frame, ir, model, pipe, cfg, bar_len, m_frac, K, smoother):
    """Run one frame: YOLO pose -> collinear bar -> cable mask -> touches -> pitch."""
    det  = pose_bar(frame, model, cfg)
    mask = get_cable_mask(frame, ir, pipe, cfg)
    if det is None:
        return None, [], None, [], [], mask
    kp_xy, box, bconf, kmin = det
    if cfg.get("collinear", True):
        kp_xy = collinear_fix(kp_xy)
    kp_xy = smoother(kp_xy)
    L = (float(kp_xy[0][0]), float(kp_xy[0][1]))
    R = (float(kp_xy[1][0]), float(kp_xy[1][1]))
    M = (float(kp_xy[2][0]), float(kp_xy[2][1]))
    g      = bar_geometry(L, M, R, K, bar_len, m_frac)
    cab    = cable_touches(mask, L, R, cfg)
    marks, pitches = analyze_cable(cab, L, R, g, bar_len)
    return (L, R, M, box, bconf, kmin), cab, g, marks, pitches, mask


def render(frame, stable_crop, det, cable_pts, mask, g, marks, pitches, cfg,
           bar_len, fidx, marker_mode="full", show_desc=True):
    """Build the fixed-layout canvas.

    stable_crop  – (x0,y0,x1,y1) from CropSmoother; never jumps between frames.

    Layout
    ------
    LEFT  (large): clean crop + cable tint only — no bar/marker overlays.
                   Cable wraps are always visible here even without a bar detection.
    MID   (small): same crop with bar line + L/M/R markers drawn on top.
    RIGHT (col  ): raw full-frame thumb  +  HUD text.
    BOTTOM       : side strip (cable position along the bar).
    """
    if det is not None:
        L, R, M, box, bconf, kmin = det
        pts = {"L": L, "M": M, "R": R}
    else:
        pts = {"L": None, "M": None, "R": None}
        bconf = kmin = 0.0

    zoom  = cfg["zoom"]
    max_w = zoom["max_display_w"]
    max_h = zoom["max_display_h"]

    # ── bar + markers (LEFT, large) ─────────────────────────────────────────
    ann_v, ax0, ay0, ascale = make_view(frame, stable_crop, max_w, max_h, 1.0)
    tint_mask(ann_v, mask, (ax0, ay0), ascale)
    draw_overlay(ann_v, ax0, ay0, ascale, pts, cable_pts, g, cfg, bar_len, marker_mode)

    # ── WRAP VIEW (middle, same size, clean + cable tint only) ──────────────
    main_v, x0, y0, scale = make_view(frame, stable_crop, max_w, max_h, 1.0)
    tint_mask(main_v, mask, (x0, y0), scale)

    # ── raw thumb (right, small — clearly smaller than both main panels) ─────
    raw = raw_thumb(frame, stable_crop, tw=180)

    hud = None
    if show_desc:
        lines = hud_lines(g, marks, pitches, bar_len, fidx, "AUTO v6-2")
        if det is not None:
            lines.insert(1, "conf %.2f  kpt %.2f  touches %d"
                         % (bconf, kmin, len(cable_pts)))
        hud = text_panel(lines, w=430)

    strip = side_strip(marks, bar_len, cfg, g)
    return compose_realtime(ann_v, main_v, raw, hud, strip)


# ============================================================ RealSense D435i
def start_realsense(w=RS_W, h=RS_H, fps=RS_FPS):
    """Open the D435i, enable Color+IR, return (pipeline, K_dict).
    K_dict has the real camera intrinsics for the requested resolution."""
    if not _HAS_RS:
        raise RuntimeError(
            "pyrealsense2 not installed.\n"
            "Install it with:  pip install pyrealsense2")
    rs_pipe = rs.pipeline()
    rs_cfg  = rs.config()
    rs_cfg.enable_stream(rs.stream.color,    w, h, rs.format.bgr8, fps)
    rs_cfg.enable_stream(rs.stream.infrared, 1, w, h, rs.format.y8,  fps)
    profile = rs_pipe.start(rs_cfg)
    cs   = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intr = cs.get_intrinsics()
    K = {"fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy}
    return rs_pipe, K


# ============================================================ main realtime loop
def run_realtime(cfg, bar_len, m_frac):
    rs_params = cfg.get("realsense", {})
    w   = int(rs_params.get("width",  RS_W))
    h   = int(rs_params.get("height", RS_H))
    fps = int(rs_params.get("fps",    RS_FPS))

    try:
        rs_pipe, K = start_realsense(w, h, fps)
    except Exception as e:
        sys.exit("RealSense D435i init failed: %s\n"
                 "Make sure the camera is connected." % e)

    print("D435i %dx%d@%dfps  fx=%.1f fy=%.1f cx=%.1f cy=%.1f"
          % (w, h, fps, K["fx"], K["fy"], K["cx"], K["cy"]))

    model        = load_pose(cfg)
    pipe         = load_cable_pipeline(cfg)
    smoother     = Smoother(cfg["pose"].get("ema_alpha", 1.0))
    crop_alpha   = float(cfg.get("crop_smoother_alpha", 0.18))
    crop_smooth  = CropSmoother(alpha=crop_alpha)
    os.makedirs(OUT_DIR, exist_ok=True)

    # Fixed output canvas size — window never resizes between frames
    fc      = cfg.get("fixed_canvas", {})
    fixed_w = int(fc.get("w", 1280))
    fixed_h = int(fc.get("h", 640))

    win = "realtime_bar_pitch  D435i"
    try:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    except cv2.error as e:
        sys.exit("Cannot open display window: %s" % e)

    frozen      = False
    last_frame  = None
    last_ir     = None
    last_canvas = None
    fidx        = 0
    saved       = 0
    marker_mode = cfg.get("marker_mode", "full")
    show_desc   = cfg.get("show_desc", True)
    show_top    = True

    print("Controls:  SPACE freeze  s/p save  k markers  i desc  t top-bar  q quit")

    try:
        while True:
            if not frozen:
                frames      = rs_pipe.wait_for_frames()
                color_frame = frames.get_color_frame()
                ir_frame    = frames.get_infrared_frame(1)
                if not color_frame:
                    continue
                frame      = np.asanyarray(color_frame.get_data())
                ir         = np.asanyarray(ir_frame.get_data()) if ir_frame else None
                last_frame = frame
                last_ir    = ir
                fidx      += 1
            else:
                frame = last_frame
                ir    = last_ir
                if frame is None:
                    k = cv2.waitKey(30) & 0xFF
                    if k == ord("q"):
                        break
                    elif k == ord(" "):
                        frozen = False
                    continue

            det, cab, g, marks, pitches, mask = analyze_frame(
                frame, ir, model, pipe, cfg, bar_len, m_frac, K, smoother)

            # Update stable crop from YOLO box; holds last crop when bar not found
            raw_crop = (box_crop(det[3], frame.shape, cfg["zoom"]["pad_frac"])
                        if det is not None else None)
            stable_crop = crop_smooth.update(raw_crop, frame.shape)

            canvas = render(frame, stable_crop, det, cab, mask, g, marks, pitches,
                            cfg, bar_len, fidx, marker_mode, show_desc)

            # Always output exactly fixed_w × fixed_h so the window never resizes
            shown = cv2.resize(canvas, (fixed_w, fixed_h), interpolation=cv2.INTER_AREA)
            last_canvas = shown.copy()

            if show_top:
                tag = "FROZEN" if frozen else "LIVE"
                cv2.putText(
                    shown,
                    "%s  f%d  SPACE freeze  s save  k mark(%s)  i desc  t top  q quit"
                    % (tag, fidx, marker_mode),
                    (8, 18), FONT, 0.5,
                    (0, 200, 255) if frozen else (0, 255, 120), 1, cv2.LINE_AA)
            cv2.imshow(win, shown)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            elif k == ord(" "):
                frozen = not frozen
            elif k in (ord("s"), ord("p")):
                if last_canvas is not None:
                    p = os.path.join(OUT_DIR, "realtime_f%05d.png" % fidx)
                    cv2.imwrite(p, last_canvas)
                    saved += 1
                    print("saved", p)
            elif k == ord("k"):
                marker_mode = {"full": "small", "small": "hidden",
                               "hidden": "full"}[marker_mode]
            elif k == ord("i"):
                show_desc = not show_desc
            elif k == ord("t"):
                show_top = not show_top
    finally:
        rs_pipe.stop()
        cv2.destroyAllWindows()
        print("stopped  (%d frames processed,  %d saves)" % (fidx, saved))


# ============================================================ entry point
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=CONFIG_PATH,
                    help="path to config.json  (default: ./config.json)")
    ap.add_argument("--bar-length-mm", type=float, default=None,
                    help="physical bar length in mm  (overrides config)")
    args = ap.parse_args()

    cfg     = load_config(args.config)
    bar_len = args.bar_length_mm or cfg["bar_length_mm"]
    m_frac  = cfg.get("m_pos_frac", 0.5)
    run_realtime(cfg, bar_len, m_frac)


if __name__ == "__main__":
    main()
