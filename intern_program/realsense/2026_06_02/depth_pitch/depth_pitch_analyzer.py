"""2-Jun depth_pitch - Depth-Anything depth + this-method bar + V2 pitch.

Evolution of `../../2026_06_01/depth_pitch/`.  Same goal:

    depth of the T-hook & bar -> ACTUAL bar (known length -> mm/px scale &
    slope) -> cable -> ACTUAL wrap PITCH in millimetres.

What changed on 2-Jun (the user's asks):

  * DEPTH from **Depth-Anything-V2** instead of the RealSense emitter.
    The emitter only had depth on the ten calibration stills and the thin
    rod/cable were mostly holes.  DA is dense on the rod and runs on every
    frame.  DA is not metric, so we anchor it with ONE RealSense still:
    fit `disp = a/Z + b` (R^2~0.98, ~24 mm err) and read `Z = a/(disp-b)`.
    `--depth emitter` falls back to the raw RealSense depth.

  * BAR found with the **bright-crossbar method** kept from 1-Jun
    ("use this method to find the bar").

  * PITCH found with the **V2 frontview method** (`frontview_wraps`,
    ported verbatim from `../../2026_06_01/v2/`): a crossing = a column
    with red both above and below the bar; pitch = median spacing between
    crossings (or enclosed wraps) along the bar, x mm/px = actual mm.
    The V2 cable-over-green recovery is ported too, so the crossing that
    hides against the green post is still detected.

  * The per-recording camera **roll/pitch** (`orientation.json`) is read
    and shown.

Each step is its own screenshot, the clip is an annotated video, plus CSV,
`_metric_model.json` and a `_summary.png`.

Usage (conda env: intern_muroranIT_py312):
    python depth_pitch_analyzer.py 20260520_180258
    python depth_pitch_analyzer.py --depth emitter 20260520_180258
    python depth_pitch_analyzer.py                 # batch all May-20
"""
import argparse
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

import da_depth

_HERE = os.path.dirname(os.path.abspath(__file__))
_INTERN = _HERE
while (os.path.basename(_INTERN) != "intern_program"
       and os.path.dirname(_INTERN) != _INTERN):
    _INTERN = os.path.dirname(_INTERN)
MAY20_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings",
                          "2026_05_20", "recordings")
OUT_DIR = os.path.join(_HERE, "outputs")
CFG_PATH = os.path.join(_HERE, "analyzer_config.json")
FONT = cv2.FONT_HERSHEY_SIMPLEX

_DA = None  # lazy Depth-Anything model


def load_cfg():
    with open(CFG_PATH) as f:
        return json.load(f)


def get_da():
    global _DA
    if _DA is None:
        _DA = da_depth.DA()
    return _DA


# ----------------------------------------------------------------- depth utils
def backproject(u, v, z_mm, K):
    X = (u - K["cx"]) * z_mm / K["fx"]
    Y = (v - K["cy"]) * z_mm / K["fy"]
    return np.array([X, Y, float(z_mm)], np.float64)


def small_median_Z(Zmap, u, v, win=2):
    h, w = Zmap.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return None
    p = Zmap[max(0, v - win):min(h, v + win + 1),
             max(0, u - win):min(w, u + win + 1)]
    vals = p[p > 0]
    return float(np.median(vals)) if vals.size else None


def robust_depth_along(Zmap, A, B, n=40, win=2, inlier_mm=400.0):
    """Robust line fit of metric depth Z(t) sampled along the bar A->B.
    With DA there are no holes, so this gives reliable zL/zR/z_mid + tilt."""
    ts, zs = [], []
    for t in np.linspace(0.02, 0.98, n):
        u = int(round(A[0] + (B[0] - A[0]) * t))
        v = int(round(A[1] + (B[1] - A[1]) * t))
        z = small_median_Z(Zmap, u, v, win)
        if z:
            ts.append(t); zs.append(z)
    if len(zs) < 4:
        return dict(zL=None, zR=None, z_mid=None, scatter=None, span=0.0)
    ts = np.array(ts); zs = np.array(zs)
    med = np.median(zs)
    keep = np.abs(zs - med) <= inlier_mm
    if keep.sum() < 3:
        keep = np.ones_like(zs, bool)
    tin, zin = ts[keep], zs[keep]
    m, c = (np.polyfit(tin, zin, 1) if tin.max() - tin.min() > 1e-3
            else (0.0, float(np.median(zin))))
    fit = lambda t: float(m * t + c)
    return dict(zL=fit(0.0), zR=fit(1.0), z_mid=fit(0.5),
                scatter=float(np.std(zin - (m * tin + c))),
                span=float(tin.max() - tin.min()))


def colourise_depth(Zmap, lo, hi):
    d = np.clip(Zmap.astype(np.float32), lo, hi)
    norm = ((d - lo) / max(1.0, hi - lo) * 255).astype(np.uint8)
    col = cv2.applyColorMap(255 - norm, cv2.COLORMAP_TURBO)
    col[Zmap == 0] = (40, 40, 40)
    return col


def depth_map_for_still(rec_dir, idx, cfg):
    """Return (Zmap_mm, anchor_ab, fit_err, fit_r2) for a calibration still
    using the chosen depth source."""
    rgb = cv2.imread(os.path.join(rec_dir, "calibration", f"frame_{idx:02d}.jpg"))
    rs = cv2.imread(os.path.join(rec_dir, "calibration",
                                 f"frame_{idx:02d}_depth.png"),
                    cv2.IMREAD_UNCHANGED)
    if cfg["depth"]["source"] == "emitter":
        return rgb, (rs.astype(np.float32) if rs is not None else None), None, None, None
    disp = get_da().disp(rgb)
    ab = da_depth.fit_metric(disp, rs, cfg["depth"]["da_zmax_fit_mm"]) \
        if rs is not None else None
    if ab is None:
        # no RealSense anchor -> relative DA only; scale 1mm per disp unit
        Z = disp.copy()
        return rgb, Z.astype(np.float32), None, None, None
    err, r2 = da_depth.fit_quality(disp, rs, ab, cfg["depth"]["da_zmax_fit_mm"])
    return rgb, da_depth.disp_to_Z(disp, ab), ab, err, r2


# ------------------------------------------------------------- yolo / detection
_YOLO = None


def yolo_model(cfg):
    global _YOLO
    if _YOLO is None:
        from ultralytics import YOLO
        _YOLO = YOLO(cfg["yolo"]["model_path"])
    return _YOLO


def detect_thook_box(img, cfg):
    m = yolo_model(cfg)
    res = m(img, conf=cfg["yolo"]["conf"], verbose=False)[0]
    best = None
    for b in res.boxes:
        if m.names[int(b.cls[0])] != cfg["yolo"]["class_name"]:
            continue
        conf = float(b.conf[0])
        if best is None or conf > best[1]:
            best = ([int(v) for v in b.xyxy[0]], conf)
    return best


def detect_bar(img, box, cfg):
    """Bright silver crossbar in the top band of the YOLO box (this method).
    Returns (A_left, B_right, angle_deg, thickness_px) or None."""
    bc = cfg["bar"]
    if bc.get("manual_endpoints"):
        (ax, ay), (bx, by) = bc["manual_endpoints"]
        if ax > bx:
            (ax, ay), (bx, by) = (bx, by), (ax, ay)
        ang = math.degrees(math.atan2(by - ay, bx - ax))
        return (ax, ay), (bx, by), ang, bc.get("thickness_px", 8)
    x1, y1, x2, y2 = box
    band_b = y1 + int(bc["band_frac"] * (y2 - y1))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, (0, 0, bc["bright_v_min"]),
                         (180, bc["bright_s_max"], 255))
    strip = np.zeros(img.shape[:2], np.uint8)
    strip[y1:band_b, x1:x2] = 255
    bar = cv2.bitwise_and(bright, strip)
    bar = cv2.morphologyEx(bar, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_RECT,
                                                     (bc["hclose_k"], 3)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bar)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.where(lab == big)
    if len(xs) < bc["min_bar_px"]:
        return None
    thick = max(4, int(stats[big, cv2.CC_STAT_HEIGHT]))
    pts = np.column_stack([xs, ys]).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, .01, .01).ravel()
    if abs(vx) < 1e-6:
        return None
    at = lambda x: (int(round(x)), int(round(y0 + (x - x0) * vy / vx)))
    A, B = at(int(xs.min())), at(int(xs.max()))
    ang = math.degrees(math.atan2(B[1] - A[1], B[0] - A[0]))
    if abs(ang) > bc["max_bar_angle_deg"]:
        return None
    return A, B, ang, min(thick, 20)


def bar_dict(A, B, ang, thick):
    """V2 frontview_wraps bar format."""
    cx = (A[0] + B[0]) / 2.0
    cy = (A[1] + B[1]) / 2.0
    bx = min(A[0], B[0]); bw = abs(B[0] - A[0])
    by = min(A[1], B[1]) - thick // 2
    return {"cx": cx, "cy": cy, "angle": ang,
            "bbox": (bx, by, bw, max(4, thick))}


# ------------------------------------------------------------------ cable mask
def red_cable_mask(img, cfg):
    cc = cfg["cable_color"]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (cc["H1_low"], cc["S_min"], cc["V_min"]),
                     (cc["H1_high"], 255, 255))
    m2 = cv2.inRange(hsv, (cc["H2_low"], cc["S_min"], cc["V_min"]),
                     (cc["H2_high"], 255, 255))
    mask = cv2.bitwise_or(m1, m2)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    mask = cv2.bitwise_and(mask, cv2.inRange(lab[:, :, 1], cc["lab_a_min"], 255))
    og = cfg.get("cable_over_green", {})
    if og.get("enabled"):
        mask = cv2.bitwise_or(mask, _cable_over_green(img, hsv, lab, og))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return _drop_small(mask, cc["min_area"])


def _cable_over_green(img, hsv, lab, og):
    """Ported v2 recovery: the cable on the green post is a thin non-green
    gap embedded in green -> close green to fill it, take filled AND NOT
    green, keep the reddish."""
    green = cv2.inRange(hsv, tuple(og["green_hsv_lo"]), tuple(og["green_hsv_hi"]))
    if int((green > 0).sum()) < 40:
        return np.zeros(img.shape[:2], np.uint8)
    k = og["fill_k"]
    filled = cv2.morphologyEx(green, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    on_green = cv2.bitwise_and(filled, cv2.bitwise_not(green))
    reddish = cv2.bitwise_or(
        cv2.inRange(hsv, (0, og["S_min"], og["V_min"]), (og["H1_high"], 255, 255)),
        cv2.inRange(hsv, (og["H2_low"], og["S_min"], og["V_min"]), (180, 255, 255)))
    reddish = cv2.bitwise_or(reddish, cv2.inRange(lab[:, :, 1], og["lab_a_min"], 255))
    return cv2.bitwise_and(on_green, reddish)


def _drop_small(mask, min_area):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 255
    return out


# ==================================================== V2 frontview pitch (ported)
def _runs_true(flags, min_len=1, gap=2):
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
    if start is not None:
        runs.append((start, last_true))
    return [r for r in runs if (r[1] - r[0] + 1) >= min_len]


def _bar_y_at(x, cx, cy, slope):
    return cy + slope * (x - cx)


def _close_gaps(mask, bar_w):
    k = max(3, int(round(bar_w / 30.0)))
    if k % 2 == 0: k += 1
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def _enclosure_holes(mask, bar, min_area_frac=0.0004, band_factor=2.5):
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
        if i in border:
            continue
        if int(st[i, cv2.CC_STAT_AREA]) < min_area:
            continue
        cxi, cyi = float(cen[i][0]), float(cen[i][1])
        if abs(cyi - _bar_y_at(cxi, cx, cy, slope)) > half:
            continue
        centres.append(int(round(cxi)))
    return sorted(centres)


def frontview_wraps(red_mask, bar, fc):
    """V2 method (ported): wraps + crossings + pitch_px on the front-view
    red mask using the bar geometry only."""
    H, W = red_mask.shape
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
        if a1 > a0:
            above_cnt[x] = int(np.count_nonzero(m[a0:a1, x]))
        if b1 > b0:
            below_cnt[x] = int(np.count_nonzero(m[b0:b1, x]))
    a_thr = max(2, int(col_thr_frac * above_band))
    b_thr = max(2, int(col_thr_frac * below_band))
    crossing = (above_cnt >= a_thr) & (below_cnt >= b_thr)
    cross_runs = _runs_true(crossing, min_len=min_run_px, gap=max(2, bw // 40))
    crossing_centres = [int((s + e) // 2) for s, e in cross_runs]
    hole_centres = _enclosure_holes(m, bar)
    wrap_x = sorted(hole_centres) if require_encl else sorted(crossing_centres)
    wraps = min(len(wrap_x), max_wraps)
    placed = (wraps == 0 and len(crossing_centres) >= 1)
    pitch_src = sorted(wrap_x) if len(wrap_x) >= 2 else sorted(crossing_centres)
    pitches = [pitch_src[i] - pitch_src[i - 1] for i in range(1, len(pitch_src))]
    pitch_px = float(np.median(pitches)) if pitches else 0.0
    return {"wraps": int(wraps), "placed": bool(placed),
            "crossings": int(len(crossing_centres)),
            "holes": int(len(hole_centres)),
            "wrap_x": wrap_x, "crossing_x": crossing_centres,
            "pitch_px": pitch_px, "pitches": pitches}


# --------------------------------------------------------------------- orient
def load_orientation(rec_dir):
    p = os.path.join(rec_dir, "orientation.json")
    if not os.path.isfile(p):
        return None
    o = json.load(open(p)).get("orientation_deg", {})
    return {"roll": o.get("roll"), "pitch": o.get("pitch")}


# ------------------------------------------------------------- drawing helpers
def _hud(img, lines, org=(8, 46), scale=0.5, colour=(255, 255, 255)):
    x, y = org
    for ln in lines:
        (w, h), _ = cv2.getTextSize(ln, FONT, scale, 1)
        cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + 4), (0, 0, 0), -1)
        cv2.putText(img, ln, (x, y), FONT, scale, colour, 1, cv2.LINE_AA)
        y += int(h + 12)


def _title(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (30, 30, 30), -1)
    cv2.putText(img, text, (8, 19), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


# ------------------------------------------------------------- metric model
def build_metric_model(rec_dir, cfg, name):
    K = cfg["intrinsics"]
    rgb, Zmap, ab, err, r2 = depth_map_for_still(rec_dir, 1, cfg)
    if rgb is None or Zmap is None:
        raise RuntimeError("no calibration still / depth")
    det = detect_thook_box(rgb, cfg)
    if det is None:
        raise RuntimeError("YOLO found no T-hook on the still")
    box, _ = det
    bd = detect_bar(rgb, box, cfg)
    if bd is None:
        raise RuntimeError("bar not detected (try bar.manual_endpoints)")
    A, B, ang, thick = bd
    bar_px = math.hypot(B[0] - A[0], B[1] - A[1])
    L_known = float(cfg["bar"]["length_mm"])
    mm_per_px = L_known / bar_px if bar_px > 0 else float("nan")
    dz = robust_depth_along(Zmap, A, B, win=cfg["depth"]["sample_win"])
    # T-hook distance = FOREGROUND of the box (35th pct of valid depth) so
    # the far net behind the structure doesn't pull it back.
    bz = Zmap[box[1]:box[3], box[0]:box[2]]
    bz = bz[bz > 0]
    thook_depth = float(np.percentile(bz, 35)) if bz.size else dz["z_mid"]
    horiz_mm = abs(B[0] - A[0]) * mm_per_px
    tilt = (math.degrees(math.atan2(dz["zR"] - dz["zL"], horiz_mm))
            if dz["zL"] and dz["zR"] and horiz_mm > 1 else None)
    len3d = (float(np.linalg.norm(backproject(B[0], B[1], dz["zR"], K) -
                                  backproject(A[0], A[1], dz["zL"], K)))
             if dz["zL"] and dz["zR"] else None)
    orient = load_orientation(rec_dir)
    model = {
        "recording": name,
        "depth_source": cfg["depth"]["source"],
        "da_anchor_a": round(ab[0], 2) if ab else None,
        "da_anchor_b": round(ab[1], 4) if ab else None,
        "da_fit_median_err_mm": round(err, 1) if err is not None else None,
        "da_fit_r2": round(r2, 4) if r2 is not None else None,
        "bar_A_px": list(A), "bar_B_px": list(B),
        "bar_angle_deg": round(ang, 2),
        "bar_pixel_length": round(bar_px, 1),
        "bar_length_mm_known": L_known,
        "bar_length_is_placeholder": bool(cfg["bar"].get("length_is_placeholder")),
        "mm_per_px": round(mm_per_px, 4),
        "bar_depth_mm": round(dz["z_mid"], 1) if dz["z_mid"] else None,
        "bar_depth_left_mm": round(dz["zL"], 1) if dz["zL"] else None,
        "bar_depth_right_mm": round(dz["zR"], 1) if dz["zR"] else None,
        "bar_depth_scatter_mm": round(dz["scatter"], 1) if dz["scatter"] else None,
        "thook_depth_mm": round(thook_depth, 1) if thook_depth else None,
        "bar_length_mm_measured_from_depth": round(len3d, 1) if len3d else None,
        "depth_out_of_plane_tilt_deg": round(tilt, 2) if tilt is not None else None,
        "camera_roll_deg": orient["roll"] if orient else None,
        "camera_pitch_deg": orient["pitch"] if orient else None,
    }
    with open(os.path.join(OUT_DIR, f"{name}_metric_model.json"), "w") as f:
        json.dump(model, f, indent=2)
    _save_model_steps(name, rgb, Zmap, box, (A, B), model, cfg)
    return model


def _save_model_steps(name, rgb, Zmap, box, ends, model, cfg):
    steps = os.path.join(OUT_DIR, f"{name}_steps")
    os.makedirs(steps, exist_ok=True)
    x1, y1, x2, y2 = box
    A, B = ends
    src = model["depth_source"].upper()

    s1 = rgb.copy()
    cv2.rectangle(s1, (x1, y1), (x2, y2), (255, 120, 0), 2)
    cv2.putText(s1, "muroranIT_t-hook", (x1, y1 - 6), FONT, 0.5, (255, 120, 0),
                1, cv2.LINE_AA)
    _title(s1, "STEP 1  YOLO -> T-hook box")
    _hud(s1, [f"T-hook depth ({src}): {model['thook_depth_mm']} mm "
              f"({(model['thook_depth_mm'] or 0)/1000:.2f} m)",
              f"camera IMU: roll {model['camera_roll_deg']} / "
              f"pitch {model['camera_pitch_deg']} deg"])
    cv2.imwrite(os.path.join(steps, "01_yolo_thook.png"), s1)

    s2 = colourise_depth(Zmap, cfg["depth"]["colormap_lo_mm"],
                         cfg["depth"]["colormap_hi_mm"])
    cv2.rectangle(s2, (x1, y1), (x2, y2), (255, 255, 255), 1)
    cv2.line(s2, A, B, (255, 255, 255), 2)
    fit = (f"DA fit R2={model['da_fit_r2']} err={model['da_fit_median_err_mm']}mm"
           if src == "DA" and model["da_fit_r2"] else "raw RealSense")
    _title(s2, f"STEP 2  metric DEPTH from {src}  -- near=red far=blue")
    _hud(s2, [f"bar depth: {model['bar_depth_mm']} mm "
              f"(scatter {model['bar_depth_scatter_mm']} mm)", fit])
    cv2.imwrite(os.path.join(steps, "02_depth_map.png"), s2)

    s3 = rgb.copy()
    cv2.line(s3, A, B, (0, 0, 255), 2)
    cv2.circle(s3, A, 5, (0, 255, 0), -1); cv2.circle(s3, B, 5, (0, 255, 0), -1)
    flag = "  [PLACEHOLDER]" if model["bar_length_is_placeholder"] else ""
    _title(s3, "STEP 3  ACTUAL bar  (known length -> mm/px + slope)")
    _hud(s3, [
        f"known bar length : {model['bar_length_mm_known']:.0f} mm{flag}",
        f"bar pixel length : {model['bar_pixel_length']:.0f} px",
        f"scale            : {model['mm_per_px']:.3f} mm/px",
        f"bar slope (image): {model['bar_angle_deg']:.1f} deg",
        f"depth tilt ({src}): {model['depth_out_of_plane_tilt_deg']} deg",
        f"len from depth   : {model['bar_length_mm_measured_from_depth']} mm",
    ])
    cv2.imwrite(os.path.join(steps, "03_bar_actual.png"), s3)


# ------------------------------------------------------------------- video
def render_frame(img, model, bar, red_mask, mog_mask, fv, mm_per_px, f):
    vis = img.copy()
    A = tuple(model["bar_A_px"]); B = tuple(model["bar_B_px"])
    vis[red_mask > 0] = (0, 0, 255)
    if mog_mask is not None:
        cnts, _ = cv2.findContours(mog_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (255, 255, 0), 1)
    cv2.line(vis, A, B, (0, 220, 0), 2)
    cv2.circle(vis, A, 4, (0, 255, 0), -1); cv2.circle(vis, B, 4, (0, 255, 0), -1)
    cx, cy, ang = bar["cx"], bar["cy"], bar["angle"]
    slope = math.tan(math.radians(ang))
    xs = sorted(fv["wrap_x"]) if fv["wrap_x"] else sorted(fv["crossing_x"])
    pts = []
    for x in xs:
        y = int(round(_bar_y_at(x, cx, cy, slope)))
        pts.append((x, y))
        cv2.circle(vis, (x, y), 7, (0, 255, 255), 2)
    pitches_mm = [round((pts[i][0] - pts[i - 1][0]) * mm_per_px, 0)
                  for i in range(1, len(pts))]
    for i in range(1, len(pts)):
        mid = ((pts[i][0] + pts[i - 1][0]) // 2,
               (pts[i][1] + pts[i - 1][1]) // 2 - 12)
        cv2.putText(vis, f"{pitches_mm[i-1]:.0f}mm", mid, FONT, 0.45,
                    (0, 255, 255), 1, cv2.LINE_AA)
    _title(vis, f"depth_pitch (DA+V2)  {model['recording']}  frame {f}")
    _hud(vis, [
        f"T-hook {model['thook_depth_mm']}mm | bar {model['bar_length_mm_known']:.0f}mm "
        f"@ {mm_per_px:.3f}mm/px | slope {model['bar_angle_deg']:.1f}deg",
        f"IMU roll {model['camera_roll_deg']} pitch {model['camera_pitch_deg']} | "
        f"depth-tilt {model['depth_out_of_plane_tilt_deg']}deg",
        f"{'WRAP' if fv['wraps'] else ('PLACED/drape' if fv['placed'] else '-')}"
        f"  wraps {fv['wraps']} crossings {fv['crossings']} | "
        f"actual pitch: {', '.join(f'{p:.0f}' for p in pitches_mm) if pitches_mm else '-'} mm",
    ])
    return vis, pitches_mm


def run_video(rec_dir, model, cfg, name):
    rgb_path = os.path.join(rec_dir, "rgb.mp4")
    cap = cv2.VideoCapture(rgb_path)
    if not cap.isOpened():
        print("  no rgb.mp4"); return
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(3)); H = int(cap.get(4))
    A = tuple(model["bar_A_px"]); B = tuple(model["bar_B_px"])
    bar = bar_dict(A, B, model["bar_angle_deg"], cfg["bar"].get("thickness_px", 8))
    mm_per_px = model["mm_per_px"]
    mg = cfg["cable_mog"]; vc = cfg["video"]; fc = cfg["frontview"]
    vw = cv2.VideoWriter(os.path.join(OUT_DIR, f"{name}_depth_pitch.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), vc["fps"], (W, H))
    frames_dir = os.path.join(OUT_DIR, f"{name}_steps", "frames")
    os.makedirs(frames_dir, exist_ok=True)
    csv = open(os.path.join(OUT_DIR, f"{name}_depth_pitch.csv"), "w")
    csv.write("frame,wraps,crossings,placed,pitch_px,pitch_mm,red_px,mog_px\n")
    mog = cv2.createBackgroundSubtractorMOG2(
        history=mg["history"], varThreshold=mg["var_threshold"],
        detectShadows=False) if mg["enabled"] else None
    f = 0; proc = 0; best_score = (-1, -1); best = None
    max_f = vc["max_frames"] or total
    while f < max_f:
        ok, img = cap.read()
        if not ok:
            break
        mog_mask = None
        if mog is not None:
            mm = mog.apply(img)
            mog_mask = _drop_small((mm > 200).astype(np.uint8) * 255, mg["min_area"])
            if f < mg["warmup_frames"]:
                mog_mask = np.zeros((H, W), np.uint8)
        if f % vc["every"] != 0:
            f += 1; continue
        red = red_cable_mask(img, cfg)
        fv = frontview_wraps(red, bar, fc)
        vis, pitches_mm = render_frame(img, model, bar, red, mog_mask, fv,
                                       mm_per_px, f)
        vw.write(vis)
        csv.write(f"{f},{fv['wraps']},{fv['crossings']},{int(fv['placed'])},"
                  f"{fv['pitch_px']:.1f},{fv['pitch_px']*mm_per_px:.1f},"
                  f"{int((red>0).sum())},"
                  f"{int((mog_mask>0).sum()) if mog_mask is not None else 0}\n")
        score = (len(fv["crossing_x"]), int((red > 0).sum()))
        if score > best_score:
            best_score = score
            best = (img.copy(), red.copy(),
                    mog_mask.copy() if mog_mask is not None else None, fv, f)
        if proc % vc["snapshot_every"] == 0:
            cv2.imwrite(os.path.join(frames_dir, f"f{f:05d}.png"), vis)
        proc += 1; f += 1
    cap.release(); vw.release(); csv.close()
    if best is not None:
        _save_cable_steps(name, model, bar, cfg, *best)
    _save_summary(name)
    print(f"  video  -> {name}_depth_pitch.mp4  ({proc} frames)")


def _save_cable_steps(name, model, bar, cfg, img, red, mog_mask, fv, f):
    steps = os.path.join(OUT_DIR, f"{name}_steps")
    A = tuple(model["bar_A_px"]); B = tuple(model["bar_B_px"])
    s4 = img.copy(); s4[red > 0] = (0, 0, 255)
    cv2.line(s4, A, B, (0, 220, 0), 2)
    _title(s4, f"STEP 4a  cable by COLOUR (red HSV+LAB +over-green)  frame {f}")
    cv2.imwrite(os.path.join(steps, "04_cable_color.png"), s4)
    s5 = img.copy()
    if mog_mask is not None:
        s5[mog_mask > 0] = (255, 255, 0)
    cv2.line(s5, A, B, (0, 220, 0), 2)
    _title(s5, f"STEP 4b  cable by MOG2 (comparison)  frame {f}")
    cv2.imwrite(os.path.join(steps, "05_cable_mog.png"), s5)
    s6, _ = render_frame(img, model, bar, red, mog_mask, fv, model["mm_per_px"], f)
    _title(s6, f"STEP 5  V2 crossings -> ACTUAL pitch (mm)  frame {f}")
    cv2.imwrite(os.path.join(steps, "06_pitch.png"), s6)


def _save_summary(name):
    steps = os.path.join(OUT_DIR, f"{name}_steps")
    files = ["01_yolo_thook.png", "02_depth_map.png", "03_bar_actual.png",
             "06_pitch.png"]
    imgs = [cv2.resize(cv2.imread(os.path.join(steps, fn)), (640, 480))
            for fn in files if os.path.isfile(os.path.join(steps, fn))]
    if len(imgs) < 4:
        return
    cv2.imwrite(os.path.join(OUT_DIR, f"{name}_summary.png"),
                np.vstack([np.hstack(imgs[:2]), np.hstack(imgs[2:])]))


# ------------------------------------------------------------------- driver
def process(rec_dir, cfg):
    name = os.path.basename(rec_dir.rstrip("/"))
    print(f"\n[ {name} ]")
    if not os.path.isfile(os.path.join(rec_dir, "calibration", "calibration.json")):
        print("  no calibration stills - skipped"); return
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        model = build_metric_model(rec_dir, cfg, name)
    except RuntimeError as e:
        print(f"  model build failed: {e}"); return
    print(f"  [{model['depth_source']}] bar {model['bar_pixel_length']:.0f}px @ "
          f"{model['mm_per_px']:.3f}mm/px | bar depth {model['bar_depth_mm']}mm"
          + (f" (DA fit R2={model['da_fit_r2']}, err {model['da_fit_median_err_mm']}mm)"
             if model['da_fit_r2'] else "")
          + f" | slope {model['bar_angle_deg']:.1f} tilt "
            f"{model['depth_out_of_plane_tilt_deg']} | IMU pitch "
            f"{model['camera_pitch_deg']} roll {model['camera_roll_deg']}")
    if model["bar_length_is_placeholder"]:
        print("  NOTE: bar.length_mm is PLACEHOLDER 300mm - set your value.")
    run_video(rec_dir, model, cfg, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?")
    ap.add_argument("--depth", choices=["da", "emitter"], default=None,
                    help="override depth source (default from config)")
    args = ap.parse_args()
    cfg = load_cfg()
    if args.depth:
        cfg["depth"]["source"] = args.depth
    if args.input:
        rec = os.path.join(MAY20_ROOT, args.input)
        if not os.path.isdir(rec):
            sys.exit("not a recording: " + rec)
        process(rec, cfg); return
    recs = sorted(d for d in glob.glob(os.path.join(MAY20_ROOT, "*"))
                  if os.path.isdir(d))
    print(f"processing {len(recs)} May-20 recordings (depth={cfg['depth']['source']})")
    for r in recs:
        process(r, cfg)


if __name__ == "__main__":
    main()
