"""11-Jun v1 - MANUAL bar-pitch tool (geometry only, NO depth sensor).

The request (paraphrased):

    Run like 2026_06_01/v2, but the BAR is the keypoint - zoom in on the
    T-hook.  I mark the bar's Left / Middle / Right points MYSELF and I can
    set the bar length (185 mm).  I mark where the cable touches the bar
    MYSELF.  Show, like panel 2, the pixels above the bar line, counted
    along the bar range.  From the 3 points -> VECTOR-calculate the depth
    and angle of the bar, then the pitch of the cable.
    Do NOT use the RealSense depth, and do NOT use Depth-Anything (2-6);
    otherwise the same.   (Automatic detection is v2 - not yet.)

So everything here is computed from PURE GEOMETRY:

  * The bar is a rigid segment of known physical length (bar_length_mm).
  * You click its Left end (L), its Right end (R), and a third point M that
    lies ON the bar.  M is what lifts the answer into 3-D - with only L and R
    you can only see the 2-D line.  You also tell the program where M sits
    PHYSICALLY on the bar (m_pos_frac, 0..1 from L; default 0.5 = the centre).
    This is NOT where M lands in the image: a tilted bar projects its physical
    centre off-centre (near L or near R), and that gap is the signal.
  * With the pinhole intrinsics, the gap between M's physical fraction s and
    its image fraction t tells us which end is nearer and by how much:

        t/(1-t) = (s/(1-s)) * (Z_R/Z_L)
        =>  Z_L / Z_R = (s/(1-s)) * ((1-t)/t)

    Back-project L and R along their rays, scale by Z_L, Z_R, and impose
    |A - B| = bar_length_mm to fix the absolute scale.  That yields the
    real depths Z_L, Z_R, the 3-D bar vector, the in-image angle and the
    out-of-plane tilt - WITHOUT ever reading a depth pixel.
  * Mark cable-touch points; each is projected onto the bar (perspective-
    correct, using Z_L / Z_R) -> its position in mm from the left end ->
    the pitch is the spacing in mm between consecutive marks.
  * The side panel ("like 2") plots each cable mark along the bar range,
    lifted off the centreline by its perpendicular distance to the bar line
    in pixels (above = up, below = down).

If you mark only L and R (no M), it falls back to a fronto-parallel (zero
tilt) estimate:  Z = fx * bar_length_mm / |LR|.  The tilt is a foreshortening
signal, so it is sensitive to click precision and to where M sits - place M at
the centre (default) or toward the NEAR end for the most stable tilt; the 3-D
length (185 mm) and the nearer end are robust.

Run (conda env: intern_muroranIT_py312):

  # interactive - you click (needs a display)
  python bar_pitch_manual.py 20260427_152214 --interactive
  python bar_pitch_manual.py 20260427_152214 --interactive --frame 120

  # headless / scriptable - pass the points, get a screenshot + JSON
  python bar_pitch_manual.py 20260427_152214 --frame 120 \
         --bar "300,150 360,148 420,152" --cable "330,150 360,150 395,151"

Keys (interactive):
  1 / 2 / 3  pick what the next left-click places: Left / M / Right bar point
  0          cable-touch mode (each left-click adds a cable point)
  left-click place the current point   |  right-click  undo last cable / clear bar pt
  z clear bar points   x clear cable points
  [ / ]      bar length  -5 / +5 mm     , / .  M physical fraction -/+ 0.05
  - / =      zoom out / in     f  full-frame <-> zoom-to-T-hook
  w a s d    pan
  n / b      next / previous video frame
  p          save screenshot + JSON     h  toggle help    q  quit
"""
import argparse
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

# --------------------------------------------------------------- paths / const
_HERE = os.path.dirname(os.path.abspath(__file__))
_INTERN = _HERE
while (os.path.basename(_INTERN) != "intern_program"
       and os.path.dirname(_INTERN) != _INTERN):
    _INTERN = os.path.dirname(_INTERN)
OUT_DIR = os.path.join(_HERE, "outputs")
CONFIG_PATH = os.path.join(_HERE, "config.json")

FONT = cv2.FONT_HERSHEY_SIMPLEX
COL_L = (80, 180, 255)     # left  - orange
COL_M = (0, 255, 255)      # mid   - yellow
COL_R = (120, 255, 120)    # right - green
COL_BAR = (255, 255, 255)  # bar axis - white
COL_CABLE = (255, 120, 255)  # cable marks - magenta
COL_ABOVE = (0, 200, 255)  # warm
COL_BELOW = (255, 180, 0)  # cool
CAPTION_H = 20             # height of the label header above each titled panel


# ----------------------------------------------------------------- config / IO
def load_config(path):
    with open(path) as f:
        return json.load(f)


def find_rgb(name):
    """Locate <name>/rgb.mp4 under the recording trees (like v2)."""
    cands = [
        os.path.join(_INTERN, "videos", "realsense", "recordings", name, "rgb.mp4"),
    ]   
    for c in cands:
        if os.path.isfile(c):
            return c
    hits = glob.glob(os.path.join(_INTERN, "videos", "realsense", "recordings",
                                  "**", name, "rgb.mp4"), recursive=True)
    hits += glob.glob(os.path.join(_INTERN, "realsense", "**", "recordings",
                                   name, "rgb.mp4"), recursive=True)
    return hits[0] if hits else None


def load_frame(video_path, idx):
    """Return (frame_bgr, n_frames) at frame index idx (clamped)."""
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idx = max(0, min(idx, n - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    return (frame if ok else None), n


def fit_intrinsics(K, w, h):
    """Scale the 640x480 intrinsics to this frame size, recentre principal pt."""
    s = w / 640.0
    return {"fx": K["fx"] * s, "fy": K["fy"] * s, "cx": w / 2.0, "cy": h / 2.0}


# ----------------------------------------------------------------- geometry
def _ray(u, v, K):
    return ((u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], 1.0)


def bar_geometry(L, M, R, K, bar_len, m_frac=0.5):
    """Compute the bar's depth + angle from the marked points and the known
    physical length, by pinhole geometry only (no depth sensor).

    L, R are the bar ends; M is a third point ON the bar whose PHYSICAL
    position from L is `m_frac` (0..1 of the bar length). The bar is straight,
    so l, m, r are collinear in the image - the third point only helps in 3-D
    because we know its metric fraction: the gap between where M lands in the
    image (t) and where it sits on the real bar (m_frac) is the perspective
    foreshortening, which gives the depth ratio Z_L/Z_R and hence the tilt:

        t/(1-t) = (s/(1-s)) * (Z_R/Z_L)        (s = m_frac, t = image fraction)
        => Z_L/Z_R = (s/(1-s)) * ((1-t)/t)
    """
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
        # fronto-parallel depth (assumes the bar is parallel to the image plane)
        "Z_fronto_mm": K["fx"] * bar_len / px_len,
        "has_tilt": False, "m_frac": m_frac, "m_img_frac": None,
        "M_mm": m_frac * bar_len,
        # two mm/px ranges, split at M (M is NOT always the middle, so the
        # two halves have different physical lengths AND pixel lengths)
        "LM_px": None, "MR_px": None,
        "mm_per_px_before": bar_len / px_len, "mm_per_px_after": bar_len / px_len,
        "Z_L_mm": None, "Z_R_mm": None, "Z_mid_mm": None,
        "len3d_mm": None, "out_of_plane_deg": None, "nearer": None,
    }
    a = _ray(lu, lv, K)
    b = _ray(ru, rv, K)
    s = min(max(m_frac, 1e-3), 1.0 - 1e-3)
    if M is not None:
        mu, mv = M
        # where M lands in the image along L->R (clamped off the ends)
        t = ((mu - lu) * dx + (mv - lv) * dy) / (dx * dx + dy * dy)
        t = min(max(t, 1e-3), 1.0 - 1e-3)
        g["m_img_frac"] = t
        # --- two mm/px ranges (before / after M) ---------------------------
        # physical sub-lengths from the marked M fraction, pixel sub-lengths
        # from where M lands in the image; M can be anywhere (not just 92.5).
        g["LM_px"] = t * px_len
        g["MR_px"] = (1.0 - t) * px_len
        g["mm_per_px_before"] = g["M_mm"] / g["LM_px"] if g["LM_px"] > 1e-6 else 0.0
        g["mm_per_px_after"] = ((bar_len - g["M_mm"]) / g["MR_px"]
                                if g["MR_px"] > 1e-6 else 0.0)
        # Z_L/Z_R from the gap between the physical fraction s and the image t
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
    """Project each cable mark onto the bar -> its real position in mm along
    the bar, then pitch = the spacing in mm between consecutive marks (ONE
    linear list along the bar). The bar's known geometry does the work: the
    3-pt fit gives the depth RATIO Z_L/Z_R (the tilt) + the slope, so a mark at
    image-fraction t maps to the real fraction s perspective-correctly:
        s = t*Z_L / (Z_R*(1-t) + t*Z_L)
    (with no M the ratio is 1 -> plain linear). No absolute camera distance is
    needed - only the ratio + the known bar length."""
    if not cable or L is None or R is None or g is None:
        return [], []
    lu, lv = L
    ru, rv = R
    dx, dy = ru - lu, rv - lv
    L2 = dx * dx + dy * dy
    nx, ny = dy, -dx                      # bar normal; +ve = above (image up)
    nlen = math.hypot(nx, ny) or 1.0
    Z_L = g.get("Z_L_mm")
    Z_R = g.get("Z_R_mm")
    marks = []
    for (u, v) in cable:
        t = ((u - lu) * dx + (v - lv) * dy) / L2          # image fraction
        perp = ((u - lu) * nx + (v - lv) * ny) / nlen     # signed px (+ above)
        tc = min(max(t, 0.0), 1.0)
        if Z_L and Z_R:
            s = tc * Z_L / (Z_R * (1.0 - tc) + tc * Z_L)  # perspective-correct
        else:
            s = tc                                        # linear fallback
        marks.append({"u": u, "v": v, "t": t, "perp_px": perp,
                      "pos_mm": s * bar_len,               # tilt-corrected
                      "pos_mm_linear": tc * bar_len,       # plain linear scale
                      "above": perp > 0})
    marks.sort(key=lambda m: m["pos_mm"])
    pitches = [marks[i + 1]["pos_mm"] - marks[i]["pos_mm"]
               for i in range(len(marks) - 1)]
    return marks, pitches


def _linear_pitch(marks):
    """Pitch (mm) from the plain LINEAR scale (no tilt correction)."""
    lin = sorted(m["pos_mm_linear"] for m in marks)
    return [lin[i + 1] - lin[i] for i in range(len(lin) - 1)]


# ----------------------------------------------------------------- view / zoom
_YOLO = None


def thook_box(rgb, cfg):
    global _YOLO
    if _YOLO is False:
        return None
    mp = cfg["yolo"]["model_path"]
    if _YOLO is None:
        if not os.path.isfile(mp):
            _YOLO = False
            return None
        try:
            from ultralytics import YOLO
            _YOLO = YOLO(mp)
        except Exception:
            _YOLO = False
            return None
    try:
        res = _YOLO(rgb, conf=cfg["yolo"]["conf"], verbose=False)[0]
    except Exception:
        return None
    cls = cfg["yolo"]["class_name"]
    best = None
    for b in res.boxes:
        if _YOLO.names[int(b.cls[0])] != cls:
            continue
        c = float(b.conf[0])
        if best is None or c > best[1]:
            best = ([int(x) for x in b.xyxy[0]], c)
    return best[0] if best else None


def auto_crop(rgb, cfg, use_yolo):
    """Crop region (x0,y0,x1,y1) to zoom to. YOLO box (padded) or full frame."""
    h, w = rgb.shape[:2]
    if use_yolo and cfg["zoom"].get("auto_yolo", True):
        box = thook_box(rgb, cfg)
        if box:
            x1, y1, x2, y2 = box
            pad = cfg["zoom"].get("pad_frac", 0.35)
            pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
            return (max(0, int(x1 - pw)), max(0, int(y1 - ph)),
                    min(w, int(x2 + pw)), min(h, int(y2 + ph)))
    return (0, 0, w, h)


def make_view(rgb, crop, max_w, max_h, extra_zoom):
    """Render the crop fitted inside (max_w, max_h) keeping aspect, then times
    extra_zoom. Returns (disp_img, x0, y0, scale) where display =
    (orig - (x0,y0)) * scale."""
    x0, y0, x1, y1 = crop
    x0 = max(0, min(x0, rgb.shape[1] - 2))
    y0 = max(0, min(y0, rgb.shape[0] - 2))
    x1 = max(x0 + 2, min(x1, rgb.shape[1]))
    y1 = max(y0 + 2, min(y1, rgb.shape[0]))
    sub = rgb[y0:y1, x0:x1]
    base = min(max_w / sub.shape[1], max_h / sub.shape[0])
    scale = base * extra_zoom
    disp = cv2.resize(sub, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return disp, x0, y0, scale


def disp_to_orig(dx, dy, x0, y0, scale):
    return (int(round(x0 + dx / scale)), int(round(y0 + dy / scale)))


def orig_to_disp(ou, ov, x0, y0, scale):
    return (int(round((ou - x0) * scale)), int(round((ov - y0) * scale)))


# ----------------------------------------------------------------- drawing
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


def draw_overlay(disp, x0, y0, scale, pts, cable, g, cfg, bar_len,
                 marker_mode="full"):
    """Draw bar axis, bands, the L/M/R markers and the cable marks on disp.
    marker_mode: 'full' (cross+circle+label), 'small' (tiny dot) or 'hidden'
    (no L/M/R markers) - press 'k' to cycle, to declutter / see the cable."""
    def od(p):
        return orig_to_disp(p[0], p[1], x0, y0, scale)

    L, M, R = pts["L"], pts["M"], pts["R"]
    if L and R:
        dl, dr = od(L), od(R)
        cv2.line(disp, dl, dr, COL_BAR, 2, cv2.LINE_AA)
        # above / below band guide lines (perpendicular offsets, in orig px)
        dx, dy = R[0] - L[0], R[1] - L[1]
        nlen = math.hypot(dx, dy) or 1.0
        nx, ny = dy / nlen, -dx / nlen          # +ve points "up" (above)
        ab = cfg["side_panel"]["above_band_px"]
        bl = cfg["side_panel"]["below_band_px"]
        for (off, col) in ((ab, COL_ABOVE), (-bl, COL_BELOW)):
            a = od((L[0] + nx * off, L[1] + ny * off))
            b = od((R[0] + nx * off, R[1] + ny * off))
            _dashed(disp, a, b, col, 12, 1)
        # perspective mm-ruler ALONG the bar: a tick every ruler_mm placed at
        # its perspective-correct pixel position, so ticks BUNCH where 1 px
        # covers more mm (the farther / compressed end -> e.g. the right when
        # the right is farther). This shows the scale GROWING to that side.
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
            cv2.line(disp, (int(bd[0] + nx * 2), int(bd[1] + ny * 2)),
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
                cv2.circle(disp, d, 3, col, -1)         # tiny point
            else:
                cv2.drawMarker(disp, d, col, cv2.MARKER_TILTED_CROSS, 22, 2)
                cv2.circle(disp, d, 11, col, 2)
                cv2.putText(disp, tag, (d[0] + 12, d[1] - 10), FONT, 0.7, col, 2,
                            cv2.LINE_AA)
    # cable marks + drop line to the bar
    if L and R:
        dx, dy = R[0] - L[0], R[1] - L[1]
        L2 = dx * dx + dy * dy
        for i, (u, v) in enumerate(cable):
            t = ((u - L[0]) * dx + (v - L[1]) * dy) / L2
            foot = (L[0] + t * dx, L[1] + t * dy)
            cv2.line(disp, od(foot), od((u, v)), COL_CABLE, 1, cv2.LINE_AA)
            d = od((u, v))
            cv2.circle(disp, d, 6, COL_CABLE, -1)
            cv2.putText(disp, str(i + 1), (d[0] + 7, d[1] - 7), FONT, 0.5,
                        COL_CABLE, 1, cv2.LINE_AA)
    return disp


def side_strip(marks, bar_len, cfg, g=None):
    """The 'show like 2' panel built from the cable marks only: x = position
    along the bar (0..bar_len mm), y = perpendicular pixels above/below the
    bar line (above up/warm, below down/cool). The M tick sits where YOU
    marked M (M_mm), not at a hardcoded middle."""
    sp = cfg["side_panel"]
    half = sp["strip_h_px"]
    ab = max(1, sp["above_band_px"])
    bl = max(1, sp["below_band_px"])
    W = 620
    img = np.full((2 * half + 44, W, 3), 28, np.uint8)
    cy = half + 20
    pad = 30
    x_of = lambda mm: int(pad + (W - 2 * pad) * max(0.0, min(1.0, mm / bar_len)))
    M_mm = g["M_mm"] if g else bar_len * 0.5
    xM = x_of(M_mm)
    # faint above region + centreline (the bar)
    cv2.rectangle(img, (pad, 12), (W - pad, cy), (44, 38, 30), -1)
    cv2.line(img, (pad, cy), (W - pad, cy), COL_BAR, 2, cv2.LINE_AA)
    # faint vertical marker at M (where you marked it)
    cv2.line(img, (xM, 12), (xM, 2 * half + 10), (70, 90, 70), 1, cv2.LINE_AA)
    cv2.putText(img, "ABOVE the bar line (px)   (along the bar 0-%.0f mm)"
                % bar_len, (pad, 26), FONT, 0.42, COL_ABOVE, 1, cv2.LINE_AA)
    cv2.putText(img, "BELOW", (pad, 2 * half + 14), FONT, 0.42, COL_BELOW, 1,
                cv2.LINE_AA)
    # ticks at 0, M (where you marked it), full mm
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
                    (x - 14, y - 8 if m["above"] else y + 18), FONT, 0.42,
                    col, 1, cv2.LINE_AA)
    above_n = sum(1 for m in marks if m["above"])
    cv2.putText(img, "above marks: %d / %d   (bar range 0-%.0f mm)"
                % (above_n, len(marks), bar_len),
                (pad, 2 * half + 34), FONT, 0.46, (220, 220, 220), 1, cv2.LINE_AA)
    return img


def hud_lines(g, marks, pitches, bar_len, name, frame_idx, n_frames, mode):
    lines = ["%s  f%d/%d  bar %.0fmm  [%s]"
             % (name, frame_idx, n_frames, bar_len, mode)]
    if g is None:
        lines.append("mark Left (1) and Right (3) on the bar to begin")
        return lines
    # the bar's geometry that the pitch uses: slope (in-image angle) + the
    # depth tilt (out-of-plane). NO absolute camera->bar distance is shown -
    # the pitch only needs the slope + the depth RATIO, not the distance.
    if g["has_tilt"]:
        lines.append("bar slope      : %+.1f deg image   %+.1f deg out-of-plane (near %s)"
                     % (g["in_plane_deg"], g["out_of_plane_deg"], g["nearer"]))
    else:
        lines.append("bar slope      : %+.1f deg image   (mark M (2) for the tilt)"
                     % g["in_plane_deg"])
    if g["m_img_frac"] is not None:
        # two LOCAL scales -> see 1 px grow toward the farther/compressed end
        lines.append("scale L-M 1px=%.2fmm  M-R 1px=%.2fmm  (avg %.2f)"
                     % (g["mm_per_px_before"], g["mm_per_px_after"], g["mm_per_px"]))
    else:
        lines.append("scale          : 1 px = %.2f mm   (linear, no M)"
                     % g["mm_per_px"])
    if g["m_img_frac"] is not None:
        lines.append("M on bar       : %.0f mm   (%.2f phys  vs  %.2f image)"
                     % (g["M_mm"], g["m_frac"], g["m_img_frac"]))
    if marks:
        lines.append("cable pos (mm) : "
                     + "  ".join("%.0f" % m["pos_mm"] for m in marks))
    if pitches:
        lin = sorted(m["pos_mm_linear"] for m in marks)
        plin = [lin[i + 1] - lin[i] for i in range(len(lin) - 1)]
        if g["has_tilt"]:
            lines.append("pitch tilt (M) : "
                         + "  ".join("%.1f" % p for p in pitches)
                         + "   (mean %.1f)" % (sum(pitches) / len(pitches)))
            lines.append("pitch linear   : "
                         + "  ".join("%.1f" % p for p in plin)
                         + "   (mean %.1f)" % (sum(plin) / len(plin)))
        else:
            lines.append("PITCH (mm)     : "
                         + "  ".join("%.1f" % p for p in pitches)
                         + "   (mean %.1f)  [linear, no M]" % (sum(pitches) / len(pitches)))
    return lines


def text_panel(lines, w=None, line_h=24, scale=0.5):
    """HUD text panel. Width auto-fits the LONGEST line (plus margin) so no
    line ever runs off the edge; pass w to enforce a minimum width."""
    widths = [cv2.getTextSize(s, FONT, scale, 1)[0][0] for s in lines] or [0]
    need = max(widths) + 20
    W = need if w is None else max(w, need)
    img = np.full((line_h * len(lines) + 12, W, 3), 18, np.uint8)
    y = line_h - 6
    for s in lines:
        cv2.putText(img, s, (10, y), FONT, scale, (235, 235, 235), 1, cv2.LINE_AA)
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
    """Add a thin caption bar (CAPTION_H tall) above an image -> titled panel."""
    h, w = panel_img.shape[:2]
    out = np.full((h + CAPTION_H, w, 3), 18, np.uint8)
    out[CAPTION_H:CAPTION_H + h, 0:w] = panel_img
    cv2.putText(out, text, (4, CAPTION_H - 6), FONT, 0.42, color, 1, cv2.LINE_AA)
    return out


def raw_thumb(frame, crop, tw=240):
    """A RAW full-frame thumbnail panel (with the focused T-hook crop rect
    drawn on it), placed BESIDE the focused view (never overlapping it)."""
    fh, fw = frame.shape[:2]
    th = int(tw * fh / fw)
    thumb = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
    sx, sy = tw / fw, th / fh
    x0, y0, x1, y1 = crop
    cv2.rectangle(thumb, (int(x0 * sx), int(y0 * sy)),
                  (int(x1 * sx), int(y1 * sy)), (0, 255, 255), 1)
    return _labelled(thumb, "RAW (focus = box)")


def clean_panel(clean_disp):
    """The focused crop with NO overlays (no bar / marks / mask) - just the
    image, so you can see what is actually happening in the focus."""
    return _labelled(clean_disp, "FOCUS (no overlay)", (200, 200, 200))


def compose(annotated, clean, raw, hud_img, strip):
    """Lay out the canvas as one ROW: the focused views SIDE BY SIDE (marked +
    clean, near each other), then the RAW + HUD description (hud_img=None hides
    the description). Side strip across the bottom. The marked view stays at
    canvas (0,0) so clicks still map. Everything is kept compact so it fits."""
    sp = np.full((1, 8, 3), 18, np.uint8)             # height-padded spacer
    annotated = _labelled(annotated, "marked focus", (255, 255, 255))
    rightcol = _vstack([raw, hud_img]) if hud_img is not None else raw
    row = [annotated]
    if clean is not None:
        row += [sp, clean]
    row += [sp, rightcol]
    return _vstack([_hstack(row), strip])


# ----------------------------------------------------------------- save
def save_outputs(name, frame_idx, canvas, pts, cable, g, marks, pitches,
                 bar_len, unique=False):
    """Save the screenshot + JSON. With unique=True each call writes a NEW
    numbered file (..._barpitch_01, _02, ...) so you can save many shots
    without overwriting; otherwise it uses the plain (overwriting) name."""
    os.makedirs(OUT_DIR, exist_ok=True)
    base = "%s_f%05d_barpitch" % (name, frame_idx)
    if unique:
        n = 1
        while os.path.exists(os.path.join(OUT_DIR, "%s_%02d.png" % (base, n))):
            n += 1
        stem = "%s_%02d" % (base, n)
    else:
        stem = base
    png = os.path.join(OUT_DIR, stem + ".png")
    cv2.imwrite(png, canvas)
    data = {
        "recording": name, "frame": frame_idx, "bar_length_mm": bar_len,
        "points": {k: pts[k] for k in ("L", "M", "R")},
        "cable_points": cable,
        "bar_geometry": g,
        "cable_marks": marks,
        "pitch_mm": pitches,
        "pitch_mean_mm": (sum(pitches) / len(pitches)) if pitches else None,
        "pitch_linear_mm": _linear_pitch(marks),
    }
    js = os.path.join(OUT_DIR, stem + ".json")
    with open(js, "w") as f:
        json.dump(data, f, indent=2)
    print("  saved", png)
    print("  saved", js)
    return png, js


# ----------------------------------------------------------------- interactive
def run_interactive(video, name, cfg, frame_idx, bar_len, K0, m_frac):
    frame, n_frames = load_frame(video, frame_idx)
    if frame is None:
        print("could not read frame"); return
    h, w = frame.shape[:2]
    K = fit_intrinsics(K0, w, h)
    state = {"pts": {"L": None, "M": None, "R": None}, "cable": [],
             "mode": "L", "zoom": 1.0, "full": False, "show_help": True,
             "panx": 0, "pany": 0, "cursor": None, "m_frac": m_frac,
             "x0": 0, "y0": 0, "scale": 1.0, "cscale": 1.0,
             "disp_w": 0, "disp_h": 0, "show_desc": True,
             "marker_mode": cfg.get("marker_mode", "full")}
    crop = auto_crop(frame, cfg, use_yolo=True)
    win = "bar_pitch_manual  %s" % name
    disp_cfg = cfg.get("display", {})
    max_canvas_h = disp_cfg.get("interactive_max_h", 680)
    max_canvas_w = disp_cfg.get("interactive_max_w", 1400)

    def recrop():
        nonlocal crop
        crop = (auto_crop(frame, cfg, use_yolo=False)
                if state["full"] else auto_crop(frame, cfg, use_yolo=True))

    def on_mouse(event, x, y, flags, _):
        cs = state["cscale"] or 1.0
        cx, cy = x / cs, y / cs - CAPTION_H     # window -> canvas, minus the
        state["cursor"] = (int(cx), int(cy))    # 'marked focus' header -> disp px
        in_view = (0 <= cx <= state["disp_w"] and 0 <= cy <= state["disp_h"])
        if event == cv2.EVENT_LBUTTONDOWN and in_view:
            ou, ov = disp_to_orig(cx, cy, state["x0"], state["y0"], state["scale"])
            if state["mode"] == "cable":
                state["cable"].append((ou, ov))
            else:
                state["pts"][state["mode"]] = (ou, ov)
        elif event == cv2.EVENT_RBUTTONDOWN:
            if state["mode"] == "cable" and state["cable"]:
                state["cable"].pop()
            elif state["mode"] in ("L", "M", "R"):
                state["pts"][state["mode"]] = None

    try:
        cv2.namedWindow(win)
    except cv2.error as e:
        print("no display (", e, ") - running headless demo instead")
        run_headless(video, name, cfg, frame_idx, bar_len, K0, m_frac, None, None)
        return
    cv2.setMouseCallback(win, on_mouse)

    help_lines = ["1/2/3 = place L/M/R   0 = cable   click=place  Rclick=undo",
                  "z clear bar  x clear cable  [ ] bar len  , . M-frac  -/= zoom",
                  "k L/M/R markers (full/small/hidden)  i hide description",
                  "f full  w a s d pan   n/b frame   p save   h help   q quit"]
    while True:
        cx0 = crop[0] + state["panx"]
        cy0 = crop[1] + state["pany"]
        cr = (cx0, cy0, cx0 + (crop[2] - crop[0]), cy0 + (crop[3] - crop[1]))
        disp, x0, y0, scale = make_view(frame, cr, cfg["zoom"]["max_display_w"],
                                        cfg["zoom"].get("max_display_h", 620),
                                        state["zoom"])
        state["scale"], state["x0"], state["y0"] = scale, x0, y0
        state["disp_w"], state["disp_h"] = disp.shape[1], disp.shape[0]
        clean = disp.copy()                     # focus crop, NO overlay
        g = bar_geometry(state["pts"]["L"], state["pts"]["M"],
                         state["pts"]["R"], K, bar_len, state["m_frac"])
        marks, pitches = analyze_cable(state["cable"], state["pts"]["L"],
                                       state["pts"]["R"], g, bar_len)
        draw_overlay(disp, x0, y0, scale, state["pts"], state["cable"], g,
                     cfg, bar_len, state["marker_mode"])
        if state["cursor"] and 0 <= state["cursor"][0] <= disp.shape[1] and \
                0 <= state["cursor"][1] <= disp.shape[0]:
            cv2.circle(disp, state["cursor"], 4, (255, 255, 255), 1)
        raw = raw_thumb(frame, cr)
        hud = (text_panel(hud_lines(g, marks, pitches, bar_len, name, frame_idx,
                                    n_frames, state["mode"]))
               if state["show_desc"] else None)
        strip = side_strip(marks, bar_len, cfg, g)
        canvas = compose(disp, clean_panel(clean), raw, hud, strip)
        if state["show_help"]:
            yy = 20
            for s in help_lines:
                cv2.putText(canvas, s, (10, yy), FONT, 0.45, (0, 255, 180), 1,
                            cv2.LINE_AA)
                yy += 18
        # fit the whole canvas onto the screen so nothing at the bottom is cut
        cs = min(1.0, max_canvas_h / canvas.shape[0], max_canvas_w / canvas.shape[1])
        state["cscale"] = cs
        shown = (cv2.resize(canvas, None, fx=cs, fy=cs,
                            interpolation=cv2.INTER_AREA) if cs < 1.0 else canvas)
        cv2.imshow(win, shown)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("1"):
            state["mode"] = "L"
        elif k == ord("2"):
            state["mode"] = "M"
        elif k == ord("3"):
            state["mode"] = "R"
        elif k == ord("0"):
            state["mode"] = "cable"
        elif k == ord("z"):
            state["pts"] = {"L": None, "M": None, "R": None}
        elif k == ord("x"):
            state["cable"].clear()
        elif k == ord("["):
            bar_len = max(5.0, bar_len - 5.0)
        elif k == ord("]"):
            bar_len += 5.0
        elif k == ord(","):
            state["m_frac"] = max(0.05, round(state["m_frac"] - 0.05, 2))
        elif k == ord("."):
            state["m_frac"] = min(0.95, round(state["m_frac"] + 0.05, 2))
        elif k in (ord("="), ord("+")):
            state["zoom"] = min(8.0, state["zoom"] * 1.25)
        elif k == ord("-"):
            state["zoom"] = max(0.25, state["zoom"] / 1.25)
        elif k == ord("f"):
            state["full"] = not state["full"]
            state["panx"] = state["pany"] = 0
            recrop()
        elif k == ord("w"):
            state["pany"] -= 20
        elif k == ord("s"):
            state["pany"] += 20
        elif k == ord("a"):
            state["panx"] -= 20
        elif k == ord("d"):
            state["panx"] += 20
        elif k == ord("h"):
            state["show_help"] = not state["show_help"]
        elif k == ord("k"):
            state["marker_mode"] = {"full": "small", "small": "hidden",
                                    "hidden": "full"}[state["marker_mode"]]
        elif k == ord("i"):
            state["show_desc"] = not state["show_desc"]
        elif k in (ord("n"), ord("b")):
            frame_idx = max(0, min(n_frames - 1,
                                   frame_idx + (1 if k == ord("n") else -1)))
            frame, n_frames = load_frame(video, frame_idx)
            recrop()
        elif k == ord("p"):
            save_outputs(name, frame_idx, canvas, state["pts"], state["cable"],
                         g, marks, pitches, bar_len, unique=True)
    cv2.destroyAllWindows()


# ----------------------------------------------------------------- headless
def _parse_pts(s):
    if not s:
        return []
    out = []
    for tok in s.replace(",", " ").split():
        out.append(float(tok))
    return [(int(out[i]), int(out[i + 1])) for i in range(0, len(out) - 1, 2)]


def auto_demo_bar(frame, cfg):
    """Auto-place a demo L/M/R on the bright crossbar inside the YOLO box.
    Only for the headless fallback so there is always an artefact - the real
    use is interactive manual marking."""
    box = thook_box(frame, cfg)
    h, w = frame.shape[:2]
    if not box:
        return None
    x1, y1, x2, y2 = box
    band_b = y1 + int(0.45 * (y2 - y1))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, (0, 0, 150), (180, 70, 255))
    strip = np.zeros((h, w), np.uint8)
    strip[y1:band_b, x1:x2] = 255
    bright = cv2.bitwise_and(bright, strip)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(bright)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < 30:
        return None
    ys, xs = np.where(lab == big)
    li = int(np.argmin(xs)); ri = int(np.argmax(xs))
    L = (int(xs[li]), int(ys[li]))
    R = (int(xs[ri]), int(ys[ri]))
    M = (int((L[0] + R[0]) / 2), int((L[1] + R[1]) / 2))
    return {"L": L, "M": M, "R": R}


def run_headless(video, name, cfg, frame_idx, bar_len, K0, m_frac, bar_arg, cable_arg):
    frame, n_frames = load_frame(video, frame_idx)
    if frame is None:
        print("could not read frame"); return
    h, w = frame.shape[:2]
    K = fit_intrinsics(K0, w, h)
    if bar_arg:
        bp = _parse_pts(bar_arg)
        pts = {"L": bp[0] if len(bp) > 0 else None,
               "M": bp[1] if len(bp) > 2 else None,
               "R": bp[-1] if len(bp) > 1 else None}
        if len(bp) == 2:
            pts["M"] = None
    else:
        pts = auto_demo_bar(frame, cfg)
        if pts is None:
            print("  no --bar given and could not auto-find the bar - "
                  "nothing to measure (this is the headless fallback; use "
                  "--interactive to mark by hand).")
            pts = {"L": None, "M": None, "R": None}
        else:
            print("  [headless] auto-placed demo bar L/M/R =",
                  pts["L"], pts["M"], pts["R"])
    cable = _parse_pts(cable_arg)
    g = bar_geometry(pts["L"], pts["M"], pts["R"], K, bar_len, m_frac)
    marks, pitches = analyze_cable(cable, pts["L"], pts["R"], g, bar_len)
    crop = auto_crop(frame, cfg, use_yolo=True)
    disp, x0, y0, scale = make_view(frame, crop, cfg["zoom"]["max_display_w"],
                                    cfg["zoom"].get("max_display_h", 620), 1.0)
    clean = disp.copy()                         # focus crop, NO overlay
    draw_overlay(disp, x0, y0, scale, pts, cable, g, cfg, bar_len,
                 cfg.get("marker_mode", "full"))
    raw = raw_thumb(frame, crop)
    hud = text_panel(hud_lines(g, marks, pitches, bar_len, name, frame_idx,
                               n_frames, "headless"))
    strip = side_strip(marks, bar_len, cfg, g)
    canvas = compose(disp, clean_panel(clean), raw, hud, strip)
    for ln in hud_lines(g, marks, pitches, bar_len, name, frame_idx, n_frames,
                        "headless"):
        print("   ", ln)
    save_outputs(name, frame_idx, canvas, pts, cable, g, marks, pitches, bar_len)


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?", help="recording name, e.g. 20260427_152214")
    ap.add_argument("--frame", type=int, default=None, help="video frame index")
    ap.add_argument("--interactive", action="store_true",
                    help="hand-driven mouse mode (needs a display)")
    ap.add_argument("--bar-length-mm", type=float, default=None)
    ap.add_argument("--m-frac", type=float, default=None,
                    help="physical position of M along the bar from L "
                         "(0..1, default 0.5 = centre)")
    ap.add_argument("--bar", default=None,
                    help='headless: "uL,vL uM,vM uR,vR" in original pixels')
    ap.add_argument("--cable", default=None,
                    help='headless: "u1,v1 u2,v2 ..." cable-touch points')
    ap.add_argument("--no-yolo", action="store_true", help="skip the YOLO zoom")
    ap.add_argument("--config", default=CONFIG_PATH)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.no_yolo:
        cfg["zoom"]["auto_yolo"] = False
    name = args.input or cfg["video"]["default_recording"]
    frame_idx = args.frame if args.frame is not None else cfg["video"]["default_frame"]
    bar_len = args.bar_length_mm if args.bar_length_mm else cfg["bar_length_mm"]
    m_frac = args.m_frac if args.m_frac is not None else cfg.get("m_pos_frac", 0.5)
    K0 = cfg["intrinsics"]

    video = find_rgb(name)
    if video is None:
        sys.exit("no rgb.mp4 for recording '%s' under the recording trees" % name)
    print("[ %s ]  %s" % (name, video))

    has_display = bool(os.environ.get("DISPLAY")) or sys.platform in ("darwin", "win32")
    if args.interactive and has_display:
        run_interactive(video, name, cfg, frame_idx, bar_len, K0, m_frac)
    else:
        if args.interactive and not has_display:
            print("  --interactive needs a display ($DISPLAY unset) - "
                  "running headless instead.")
        run_headless(video, name, cfg, frame_idx, bar_len, K0, m_frac,
                     args.bar, args.cable)


if __name__ == "__main__":
    main()
