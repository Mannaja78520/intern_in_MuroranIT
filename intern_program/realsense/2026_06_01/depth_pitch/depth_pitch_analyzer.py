"""1-Jun Folder 1 - DEPTH + DETECTION fusion -> actual bar & actual wrap pitch.

The question this answers (user's words):

    "can we use the depth analysis with the pictures we have, integrated
     with our detection?  We can find the depth of the T-hook and the bar
     of the T-hook, and -- since I already know the length of the T-hook
     bar -- find the ACTUAL bar.  The cable we find by colour or MOG.  We
     don't know the pitch; we can find the pitch with this:
        1. find the bar slope and the cable
        2. then know the ACTUAL pitch with the cable"

How it works
------------
The RealSense recordings store, per recording, ten *aligned* still pairs
in `calibration/` :  `frame_NN.jpg` (colour) + `frame_NN_depth.png`
(16-bit depth in millimetres, registered to the colour pixels).  The
moving `rgb.mp4` has NO per-frame depth, but the rig and the camera are
static within a recording, so the geometry measured on the stills holds
for the whole clip.  We therefore:

  STEP 1  YOLO -> the T-hook box; read its DEPTH from the depth still.
  STEP 2  Find the BAR (the bright silver crossbar at the top of the box,
          the rod the cable drapes over); read its depth at both ends and
          back-project to 3-D.
  STEP 3  ACTUAL bar: the known physical bar length / its pixel length
          gives the metric scale (mm per px) along the bar; the depth
          difference between the two ends gives the bar's out-of-plane
          tilt.  -> a calibrated `metric model`.
  STEP 4  Detect the CABLE on the colour video by RED colour and by MOG2
          background subtraction.
  STEP 5  Find where the cable crosses the bar; the spacing between
          successive crossings along the bar, x (mm/px) = the ACTUAL
          wrap PITCH in millimetres.

Every step is saved as its own screenshot in `outputs/<name>_steps/`, the
whole clip is written as an annotated video `outputs/<name>_depth_pitch.mp4`,
the per-frame numbers go to `outputs/<name>_depth_pitch.csv`, the
calibrated geometry to `outputs/<name>_metric_model.json`, and a one-page
`outputs/<name>_summary.png` collects the headline panels.

Usage (conda env: intern_muroranIT_py312):
    python depth_pitch_analyzer.py 20260520_180258   # one recording
    python depth_pitch_analyzer.py                    # batch all May-20

Only the May-20 recordings carry depth stills, so those are the inputs.
"""
import argparse
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_INTERN = _HERE
while (os.path.basename(_INTERN) != "intern_program"
       and os.path.dirname(_INTERN) != _INTERN):
    _INTERN = os.path.dirname(_INTERN)
# May-20 recordings (the ones with depth stills)
MAY20_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings",
                          "2026_05_20", "recordings")
OUT_DIR = os.path.join(_HERE, "outputs")
CFG_PATH = os.path.join(_HERE, "analyzer_config.json")

FONT = cv2.FONT_HERSHEY_SIMPLEX


# --------------------------------------------------------------------- config
def load_cfg():
    with open(CFG_PATH) as f:
        return json.load(f)


# ----------------------------------------------------------------- depth utils
def backproject(u, v, z_mm, K):
    """Pixel (u,v) + depth z (mm) -> 3-D point (mm) in the camera frame."""
    X = (u - K["cx"]) * z_mm / K["fx"]
    Y = (v - K["cy"]) * z_mm / K["fy"]
    return np.array([X, Y, float(z_mm)], np.float64)


def fg_depth(depth, u, v, r, slab_mm):
    """Median FOREGROUND depth (mm) in a window around (u,v).

    Keeps only samples within `slab_mm` of the nearest valid sample so the
    near object (bar/cable) wins over the far background net; returns None
    if there is no valid depth in the window."""
    h, w = depth.shape[:2]
    u0, u1 = max(0, u - r), min(w, u + r + 1)
    v0, v1 = max(0, v - r), min(h, v + r + 1)
    patch = depth[v0:v1, u0:u1]
    vals = patch[patch > 0].astype(np.float32)
    if vals.size == 0:
        return None
    near = vals.min()
    fg = vals[vals <= near + slab_mm]
    return float(np.median(fg))


def small_median_depth(depth, u, v, win=2):
    """Median of the valid depth in a small (2*win+1) window - the rod is
    thin so we keep the window tight and let the along-bar robust fit reject
    the floor/background that bleeds in at a few samples."""
    h, w = depth.shape[:2]
    p = depth[max(0, v - win):min(h, v + win + 1),
              max(0, u - win):min(w, u + win + 1)]
    vals = p[p > 0]
    return float(np.median(vals)) if vals.size else None


def robust_bar_depth(depth, A, B, n=40, win=2, inlier_mm=400.0):
    """Sample depth along the bar A->B and fit a robust line depth(t).

    The silver rod is thin and reflective: most rod pixels are depth HOLES,
    and only the green post / junction near the bar centre returns valid
    depth.  We take the median of the valid samples, keep those within
    `inlier_mm` of it, and fit a line.  We also report the t-range the
    inliers actually cover - if that range is small, the endpoint depths
    (and so the tilt and 3-D length) are EXTRAPOLATIONS and flagged
    low-confidence by the caller.

    Returns a dict: zL, zR, z_mid, n_inliers, scatter_mm, t_lo, t_hi
    (or all-None if there is too little valid depth)."""
    none = dict(zL=None, zR=None, z_mid=None, n_inliers=0,
                scatter_mm=None, t_lo=None, t_hi=None)
    ts, zs = [], []
    for t in np.linspace(0.02, 0.98, n):
        u = int(round(A[0] + (B[0] - A[0]) * t))
        v = int(round(A[1] + (B[1] - A[1]) * t))
        z = small_median_depth(depth, u, v, win)
        if z:
            ts.append(t); zs.append(z)
    if len(zs) < 4:
        return none
    ts = np.array(ts); zs = np.array(zs)
    med = np.median(zs)
    keep = np.abs(zs - med) <= inlier_mm
    if keep.sum() < 3:
        keep = np.ones_like(zs, bool)
    tin, zin = ts[keep], zs[keep]
    if tin.max() - tin.min() > 1e-3:
        m, c = np.polyfit(tin, zin, 1)
    else:                       # all inliers at one spot -> flat line
        m, c = 0.0, float(np.median(zin))
    fit = lambda t: float(m * t + c)
    scatter = float(np.std(zin - (m * tin + c)))
    return dict(zL=fit(0.0), zR=fit(1.0), z_mid=fit(0.5),
                n_inliers=int(keep.sum()), scatter_mm=scatter,
                t_lo=float(tin.min()), t_hi=float(tin.max()))


def colourise_depth(depth, lo, hi):
    d = np.clip(depth.astype(np.float32), lo, hi)
    norm = ((d - lo) / max(1.0, (hi - lo)) * 255).astype(np.uint8)
    col = cv2.applyColorMap(255 - norm, cv2.COLORMAP_TURBO)  # near = warm
    col[depth == 0] = (40, 40, 40)                            # holes = dark grey
    return col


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
    return best  # ([x1,y1,x2,y2], conf) or None


def detect_bar(img, box, cfg):
    """Find the bright silver crossbar in the top band of the YOLO box.

    Returns (A, B, angle_deg, n_px) with A on the left, B on the right, or
    None.  A manual override in the config short-circuits this."""
    bc = cfg["bar"]
    if bc.get("manual_endpoints"):
        (ax, ay), (bx, by) = bc["manual_endpoints"]
        if ax > bx:
            (ax, ay), (bx, by) = (bx, by), (ax, ay)
        ang = math.degrees(math.atan2(by - ay, bx - ax))
        return (ax, ay), (bx, by), ang, 0
    x1, y1, x2, y2 = box
    band_b = y1 + int(bc["band_frac"] * (y2 - y1))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, (0, 0, bc["bright_v_min"]),
                         (180, bc["bright_s_max"], 255))
    strip = np.zeros(img.shape[:2], np.uint8)
    strip[y1:band_b, x1:x2] = 255
    bar = cv2.bitwise_and(bright, strip)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (bc["hclose_k"], 3))
    bar = cv2.morphologyEx(bar, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bar)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.where(lab == big)
    if len(xs) < bc["min_bar_px"]:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, .01, .01).ravel()
    if abs(vx) < 1e-6:
        return None
    at = lambda x: (int(round(x)), int(round(y0 + (x - x0) * vy / vx)))
    A, B = at(int(xs.min())), at(int(xs.max()))
    ang = math.degrees(math.atan2(B[1] - A[1], B[0] - A[0]))
    if abs(ang) > bc["max_bar_angle_deg"]:
        return None  # locked onto a vertical extrusion, not the crossbar
    return A, B, ang, int(len(xs))


def red_cable_mask(img, cc):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (cc["H1_low"], cc["S_min"], cc["V_min"]),
                     (cc["H1_high"], 255, 255))
    m2 = cv2.inRange(hsv, (cc["H2_low"], cc["S_min"], cc["V_min"]),
                     (cc["H2_high"], 255, 255))
    mask = cv2.bitwise_or(m1, m2)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    mask = cv2.bitwise_and(mask, cv2.inRange(lab[:, :, 1], cc["lab_a_min"], 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return _drop_small(mask, cc["min_area"])


def _drop_small(mask, min_area):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 255
    return out


# ------------------------------------------------------------- metric model
def build_metric_model(rec_dir, cfg, out_dir, name):
    """Calibrate the bar geometry from the depth stills. Saves step
    screenshots 01-03 and the model JSON; returns the model dict + the
    representative still (BGR) used for the screenshots."""
    K = cfg["intrinsics"]
    calib = json.load(open(os.path.join(rec_dir, "calibration",
                                        "calibration.json")))
    bars, thook_depths = [], []
    bar_zL, bar_zR, bar_zmid, len3d, scatters, tspans = [], [], [], [], [], []
    rep_rgb = rep_depth = rep_box = rep_bar = None
    for meta in calib["frames"]:
        idx = int(meta["index"])
        rgb = cv2.imread(os.path.join(rec_dir, "calibration",
                                      f"frame_{idx:02d}.jpg"))
        depth = cv2.imread(os.path.join(rec_dir, "calibration",
                                        f"frame_{idx:02d}_depth.png"),
                           cv2.IMREAD_UNCHANGED)
        if rgb is None or depth is None:
            continue
        det = detect_thook_box(rgb, cfg)
        if det is None:
            continue
        box, _ = det
        bd = detect_bar(rgb, box, cfg)
        # overall T-hook distance: foreground depth at the box centre
        zc = fg_depth(depth, (box[0] + box[2]) // 2, (box[1] + box[3]) // 2,
                      cfg["depth"]["sample_radius_px"] * 3,
                      cfg["depth"]["fg_slab_mm"])
        if zc:
            thook_depths.append(zc)
        if bd is None:
            continue
        A, B, ang, npx = bd
        bars.append((A, B, ang))
        bdz = robust_bar_depth(depth, A, B)
        if bdz["zL"] and bdz["zR"]:
            bar_zL.append(bdz["zL"]); bar_zR.append(bdz["zR"])
            bar_zmid.append(bdz["z_mid"]); scatters.append(bdz["scatter_mm"])
            tspans.append(bdz["t_hi"] - bdz["t_lo"])
            P1 = backproject(A[0], A[1], bdz["zL"], K)
            P2 = backproject(B[0], B[1], bdz["zR"], K)
            len3d.append(float(np.linalg.norm(P2 - P1)))
        if rep_rgb is None:
            rep_rgb, rep_depth, rep_box, rep_bar = rgb, depth, box, bd

    if not bars:
        raise RuntimeError("bar not detected on any calibration still "
                           "(try bar.manual_endpoints in the config)")

    # robust medians across the stills
    A = (int(np.median([b[0][0] for b in bars])),
         int(np.median([b[0][1] for b in bars])))
    B = (int(np.median([b[1][0] for b in bars])),
         int(np.median([b[1][1] for b in bars])))
    ang = float(np.median([b[2] for b in bars]))
    bar_px = float(math.hypot(B[0] - A[0], B[1] - A[1]))
    L_known = float(cfg["bar"]["length_mm"])
    mm_per_px = L_known / bar_px if bar_px > 0 else float("nan")
    zL = float(np.median(bar_zL)) if bar_zL else None
    zR = float(np.median(bar_zR)) if bar_zR else None
    bar_depth = float(np.median(bar_zmid)) if bar_zmid else None
    scatter = float(np.median(scatters)) if scatters else None
    thook_depth = float(np.median(thook_depths)) if thook_depths else bar_depth
    measured_len3d = float(np.median(len3d)) if len3d else None
    tspan = float(np.median(tspans)) if tspans else 0.0
    # Confidence: the silver rod is mostly depth-holes, so valid depth only
    # comes from the post/junction near the centre. If the inliers don't
    # span much of the bar, the endpoint depths (-> tilt, 3-D length) are
    # extrapolated and untrustworthy; the *junction* depth still is.
    depth_conf = "ok" if tspan >= 0.5 else "low"
    # out-of-plane tilt: depth change across the bar's horizontal extent (mm)
    horiz_mm = abs(B[0] - A[0]) * mm_per_px
    depth_tilt_deg = None
    if zL and zR and horiz_mm > 1:
        depth_tilt_deg = float(math.degrees(math.atan2(zR - zL, horiz_mm)))

    model = {
        "recording": name,
        "bar_A_px": list(A), "bar_B_px": list(B),
        "bar_angle_deg": round(ang, 2),
        "bar_pixel_length": round(bar_px, 1),
        "bar_length_mm_known": L_known,
        "bar_length_is_placeholder": bool(cfg["bar"].get("length_is_placeholder")),
        "mm_per_px": round(mm_per_px, 4),
        "bar_depth_mm": round(bar_depth, 1) if bar_depth else None,
        "thook_depth_mm": round(thook_depth, 1) if thook_depth else None,
        "depth_confidence": depth_conf,
        "depth_valid_span_frac": round(tspan, 2),
        "bar_depth_left_mm": round(zL, 1) if zL else None,
        "bar_depth_right_mm": round(zR, 1) if zR else None,
        "bar_length_mm_measured_from_depth": round(measured_len3d, 1)
        if measured_len3d else None,
        "depth_out_of_plane_tilt_deg": round(depth_tilt_deg, 2)
        if depth_tilt_deg is not None else None,
        "bar_depth_scatter_mm": round(scatter, 1) if scatter else None,
        "_depth_note": ("endpoint depth / tilt / 3-D length are EXTRAPOLATED "
                        "from the junction (silver rod returns little depth) "
                        "- treat as low-confidence" if depth_conf == "low"
                        else "depth spans most of the bar - endpoints reliable"),
        "n_stills_used": len(bars),
    }
    with open(os.path.join(out_dir, f"{name}_metric_model.json"), "w") as f:
        json.dump(model, f, indent=2)

    _save_model_steps(out_dir, name, rep_rgb, rep_depth, rep_box, rep_bar,
                      model, cfg)
    return model, rep_rgb


# ------------------------------------------------------------- drawing helpers
def _hud_lines(img, lines, org=(8, 22), scale=0.5, colour=(255, 255, 255),
               bg=True):
    x, y = org
    for ln in lines:
        (w, h), _ = cv2.getTextSize(ln, FONT, scale, 1)
        if bg:
            cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + 4),
                          (0, 0, 0), -1)
        cv2.putText(img, ln, (x, y), FONT, scale, colour, 1, cv2.LINE_AA)
        y += int(h + 12)


def _title(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (30, 30, 30), -1)
    cv2.putText(img, text, (8, 19), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def _save_model_steps(out_dir, name, rgb, depth, box, bar, model, cfg):
    steps = os.path.join(out_dir, f"{name}_steps")
    os.makedirs(steps, exist_ok=True)
    x1, y1, x2, y2 = box
    A = tuple(model["bar_A_px"]); B = tuple(model["bar_B_px"])

    # 01 - YOLO T-hook + depth
    s1 = rgb.copy()
    cv2.rectangle(s1, (x1, y1), (x2, y2), (255, 120, 0), 2)
    cv2.putText(s1, "muroranIT_t-hook", (x1, y1 - 6), FONT, 0.5,
                (255, 120, 0), 1, cv2.LINE_AA)
    _title(s1, "STEP 1  YOLO -> T-hook box")
    _hud_lines(s1, [f"T-hook depth: {model['thook_depth_mm']} mm"
                    f"  ({(model['thook_depth_mm'] or 0)/1000:.2f} m)"],
               org=(8, 46))
    cv2.imwrite(os.path.join(steps, "01_yolo_thook.png"), s1)

    # 02 - depth map
    s2 = colourise_depth(depth, cfg["depth"]["colormap_lo_mm"],
                         cfg["depth"]["colormap_hi_mm"])
    cv2.rectangle(s2, (x1, y1), (x2, y2), (255, 255, 255), 1)
    cv2.line(s2, A, B, (255, 255, 255), 2)
    _title(s2, "STEP 2  aligned DEPTH (mm)  -- near=red, far=blue, holes=grey")
    _hud_lines(s2, [f"bar/junction depth: {model['bar_depth_mm']} mm "
                    f"(scatter {model['bar_depth_scatter_mm']} mm)",
                    f"T-hook depth: {model['thook_depth_mm']} mm | "
                    f"depth conf: {model['depth_confidence']}"], org=(8, 46))
    cv2.imwrite(os.path.join(steps, "02_depth_map.png"), s2)

    # 03 - bar fit / actual bar
    s3 = rgb.copy()
    cv2.line(s3, A, B, (0, 0, 255), 2)
    cv2.circle(s3, A, 5, (0, 255, 0), -1)
    cv2.circle(s3, B, 5, (0, 255, 0), -1)
    _title(s3, "STEP 3  ACTUAL bar  (known length -> mm/px scale + slope)")
    flag = "  [PLACEHOLDER - set bar.length_mm]" if \
        model["bar_length_is_placeholder"] else ""
    conf = model["depth_confidence"]
    _hud_lines(s3, [
        f"known bar length : {model['bar_length_mm_known']:.0f} mm{flag}",
        f"bar pixel length : {model['bar_pixel_length']:.0f} px",
        f"scale            : {model['mm_per_px']:.3f} mm/px",
        f"bar slope (image): {model['bar_angle_deg']:.1f} deg",
        f"depth tilt       : {model['depth_out_of_plane_tilt_deg']} deg"
        f"  [{conf}]",
        f"len from depth   : {model['bar_length_mm_measured_from_depth']} mm"
        f"  [{conf}]",
    ], org=(8, 46))
    cv2.imwrite(os.path.join(steps, "03_bar_actual.png"), s3)


# ------------------------------------------------------------- crossings/pitch
def find_crossings(mask, A, B, cfg):
    """Find where the cable crosses OVER the bar.

    A column t along the bar is a crossing when the cable mask is present
    BOTH above and below the bar there (the cable straddles the rod) - that
    is what "going over the bar" looks like, and it ignores a cable that
    merely hangs to one side.  The mask is dilated a little first so the
    short gap where the cable is hidden against the green post is bridged.

    Returns (centres_t, dbg) where centres_t are crossing positions in px
    from A and dbg is [(px_point, t), ...]."""
    pc = cfg["pitch"]
    L = math.hypot(B[0] - A[0], B[1] - A[1])
    if L < 1:
        return [], []
    ux, uy = (B[0] - A[0]) / L, (B[1] - A[1]) / L
    nx, ny = -uy, ux
    band = pc["cross_band_px"]
    near = pc.get("near_band_px", 4)        # ignore pixels right on the rod
    m = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    h, w = m.shape[:2]
    n = int(round(L))
    straddle = np.zeros(n + 1, bool)
    for t in range(n + 1):
        px, py = A[0] + ux * t, A[1] + uy * t
        up = dn = False
        for s in range(near, band + 1):
            qx, qy = int(round(px - nx * s)), int(round(py - ny * s))   # above
            if 0 <= qx < w and 0 <= qy < h and m[qy, qx]:
                up = True; break
        for s in range(near, band + 1):
            qx, qy = int(round(px + nx * s)), int(round(py + ny * s))   # below
            if 0 <= qx < w and 0 <= qy < h and m[qy, qx]:
                dn = True; break
        straddle[t] = up and dn
    # group runs of straddle columns into crossings
    centres, dbg = [], []
    t = 0
    while t <= n:
        if straddle[t]:
            t0 = t
            while t <= n and straddle[t]:
                t += 1
            if (t - t0) >= pc["min_run_px"]:
                c = (t0 + t - 1) / 2.0
                if centres and (c - centres[-1]) < pc["min_gap_px"]:
                    centres[-1] = (centres[-1] + c) / 2.0
                else:
                    centres.append(c)
        else:
            t += 1
    for c in centres:
        dbg.append(((int(round(A[0] + ux * c)), int(round(A[1] + uy * c))), c))
    return centres, dbg


# ------------------------------------------------------------------- main loop
def run_video(rec_dir, model, cfg, out_dir, name):
    rgb_path = os.path.join(rec_dir, "rgb.mp4")
    cap = cv2.VideoCapture(rgb_path)
    if not cap.isOpened():
        print("  no rgb.mp4"); return
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(3)); H = int(cap.get(4))
    A = tuple(model["bar_A_px"]); B = tuple(model["bar_B_px"])
    mm_per_px = model["mm_per_px"]
    cc = cfg["cable_color"]; mg = cfg["cable_mog"]; vc = cfg["video"]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(os.path.join(out_dir, f"{name}_depth_pitch.mp4"),
                         fourcc, vc["fps"], (W, H))
    frames_dir = os.path.join(out_dir, f"{name}_steps", "frames")
    os.makedirs(frames_dir, exist_ok=True)
    csv = open(os.path.join(out_dir, f"{name}_depth_pitch.csv"), "w")
    csv.write("frame,n_crossings,cross_px,pitch_px,pitch_mm,"
              "cable_color_px,cable_mog_px\n")

    mog = cv2.createBackgroundSubtractorMOG2(
        history=mg["history"], varThreshold=mg["var_threshold"],
        detectShadows=False) if mg["enabled"] else None

    f = 0
    max_f = vc["max_frames"] or total
    proc = 0
    best_panels = None
    best_score = (-1, -1)
    while f < max_f:
        ok, img = cap.read()
        if not ok:
            break
        # always feed MOG so the background model keeps learning
        mog_mask = None
        if mog is not None:
            mog_mask = mog.apply(img)
            mog_mask = _drop_small((mog_mask > 200).astype(np.uint8) * 255,
                                   mg["min_area"])
        if f % vc["every"] != 0:
            f += 1
            continue
        col_mask = red_cable_mask(img, cc) if cc["enabled"] else \
            np.zeros((H, W), np.uint8)
        warm = f < mg["warmup_frames"]
        use = mg.get("combine", "color")
        if use == "mog" and mog_mask is not None and not warm:
            cable = mog_mask
        elif use == "or" and mog_mask is not None and not warm:
            cable = cv2.bitwise_or(col_mask, mog_mask)
        elif use == "and" and mog_mask is not None and not warm:
            cable = cv2.bitwise_and(col_mask, mog_mask)
        else:
            cable = col_mask

        centres, dbg = find_crossings(cable, A, B, cfg)
        pitches_px = [centres[i + 1] - centres[i]
                      for i in range(len(centres) - 1)]
        pitches_mm = [round(p * mm_per_px, 1) for p in pitches_px]
        cross_px = [round(c, 1) for c in centres]

        vis = render_frame(img, model, cable, col_mask, mog_mask, dbg,
                           pitches_mm, f, cfg)
        vw.write(vis)
        csv.write(f"{f},{len(centres)},\"{cross_px}\","
                  f"\"{[round(p,1) for p in pitches_px]}\",\"{pitches_mm}\","
                  f"{int((col_mask>0).sum())},"
                  f"{int((mog_mask>0).sum()) if mog_mask is not None else 0}\n")

        # keep the most illustrative frame for the cable/pitch screenshots:
        # the one with the most crossings, tie-broken by most red cable.
        score = (len(centres), int((col_mask > 0).sum()))
        if score > best_score:
            best_score = score
            best_panels = (img.copy(), col_mask.copy(),
                           mog_mask.copy() if mog_mask is not None else None,
                           dbg, pitches_mm, f)
        if proc % vc["snapshot_every"] == 0:
            cv2.imwrite(os.path.join(frames_dir, f"f{f:05d}.png"), vis)
        proc += 1
        f += 1

    cap.release(); vw.release(); csv.close()
    if best_panels is not None:
        _save_cable_steps(out_dir, name, model, cfg, *best_panels)
    _save_summary(out_dir, name, model, cfg)
    print(f"  video  -> {name}_depth_pitch.mp4  ({proc} frames)")


def render_frame(img, model, cable, col_mask, mog_mask, dbg, pitches_mm,
                 f, cfg):
    vis = img.copy()
    A = tuple(model["bar_A_px"]); B = tuple(model["bar_B_px"])
    # cable tint (red where colour, cyan outline where MOG)
    vis[col_mask > 0] = (0, 0, 255)
    if mog_mask is not None:
        cnts, _ = cv2.findContours(mog_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (255, 255, 0), 1)
    # bar
    cv2.line(vis, A, B, (0, 220, 0), 2)
    cv2.circle(vis, A, 4, (0, 255, 0), -1)
    cv2.circle(vis, B, 4, (0, 255, 0), -1)
    # crossings + pitch labels
    for i, (pt, t) in enumerate(dbg):
        cv2.circle(vis, pt, 7, (0, 255, 255), 2)
        if i > 0 and (i - 1) < len(pitches_mm):
            prev = dbg[i - 1][0]
            mid = ((pt[0] + prev[0]) // 2, (pt[1] + prev[1]) // 2 - 12)
            cv2.putText(vis, f"{pitches_mm[i-1]:.0f}mm", mid, FONT, 0.45,
                        (0, 255, 255), 1, cv2.LINE_AA)
    _title(vis, f"depth_pitch  {model['recording']}  frame {f}")
    lines = [
        f"T-hook depth {model['thook_depth_mm']} mm | "
        f"bar {model['bar_length_mm_known']:.0f} mm @ {model['mm_per_px']:.3f} mm/px",
        f"bar slope {model['bar_angle_deg']:.1f} deg | "
        f"depth tilt {model['depth_out_of_plane_tilt_deg']} deg",
        f"crossings: {len(dbg)} | actual pitch: "
        f"{', '.join(f'{p:.0f}' for p in pitches_mm) if pitches_mm else '-'} mm",
    ]
    _hud_lines(vis, lines, org=(8, 46))
    return vis


def _save_cable_steps(out_dir, name, model, cfg, img, col_mask, mog_mask,
                      dbg, pitches_mm, f):
    steps = os.path.join(out_dir, f"{name}_steps")
    A = tuple(model["bar_A_px"]); B = tuple(model["bar_B_px"])
    # 04 colour
    s4 = img.copy(); s4[col_mask > 0] = (0, 0, 255)
    cv2.line(s4, A, B, (0, 220, 0), 2)
    _title(s4, f"STEP 4a  cable by COLOUR (red HSV+LAB)  frame {f}")
    cv2.imwrite(os.path.join(steps, "04_cable_color.png"), s4)
    # 05 MOG
    s5 = img.copy()
    if mog_mask is not None:
        s5[mog_mask > 0] = (255, 255, 0)
    cv2.line(s5, A, B, (0, 220, 0), 2)
    _title(s5, f"STEP 4b  cable by MOG2 background subtraction  frame {f}")
    cv2.imwrite(os.path.join(steps, "05_cable_mog.png"), s5)
    # 06 pitch
    s6 = render_frame(img, model, col_mask, col_mask, mog_mask, dbg,
                      pitches_mm, f, cfg)
    _title(s6, f"STEP 5  crossings -> ACTUAL pitch (mm)  frame {f}")
    cv2.imwrite(os.path.join(steps, "06_pitch.png"), s6)


def _save_summary(out_dir, name, model, cfg):
    """Tile steps 01/02/03/06 into one page."""
    steps = os.path.join(out_dir, f"{name}_steps")
    files = ["01_yolo_thook.png", "02_depth_map.png",
             "03_bar_actual.png", "06_pitch.png"]
    imgs = []
    for fn in files:
        p = os.path.join(steps, fn)
        if os.path.isfile(p):
            imgs.append(cv2.resize(cv2.imread(p), (640, 480)))
    if len(imgs) < 4:
        return
    top = np.hstack([imgs[0], imgs[1]])
    bot = np.hstack([imgs[2], imgs[3]])
    cv2.imwrite(os.path.join(out_dir, f"{name}_summary.png"),
                np.vstack([top, bot]))


# ------------------------------------------------------------------- driver
def process(rec_dir, cfg):
    name = os.path.basename(rec_dir.rstrip("/"))
    print(f"\n[ {name} ]")
    if not os.path.isfile(os.path.join(rec_dir, "calibration",
                                       "calibration.json")):
        print("  no depth stills (calibration/) - skipped"); return
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        model, _ = build_metric_model(rec_dir, cfg, OUT_DIR, name)
    except RuntimeError as e:
        print(f"  model build failed: {e}"); return
    print(f"  bar {model['bar_pixel_length']:.0f}px @ {model['mm_per_px']:.3f} "
          f"mm/px | bar depth {model['bar_depth_mm']} mm "
          f"(conf {model['depth_confidence']}) | "
          f"slope {model['bar_angle_deg']:.1f}deg | "
          f"depth-tilt {model['depth_out_of_plane_tilt_deg']}deg")
    if model["bar_length_is_placeholder"]:
        print("  NOTE: bar.length_mm is a PLACEHOLDER (300mm). Set your "
              "measured value in analyzer_config.json for true 'actual' mm.")
    run_video(rec_dir, model, cfg, OUT_DIR, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?", help="recording name, e.g. 20260520_180258")
    args = ap.parse_args()
    cfg = load_cfg()
    if args.input:
        rec = os.path.join(MAY20_ROOT, args.input)
        if not os.path.isdir(rec):
            sys.exit("not a recording: " + rec)
        process(rec, cfg); return
    recs = sorted(d for d in glob.glob(os.path.join(MAY20_ROOT, "*"))
                  if os.path.isdir(d))
    if not recs:
        sys.exit("no May-20 recordings under " + MAY20_ROOT)
    print(f"processing {len(recs)} May-20 recordings")
    for r in recs:
        process(r, cfg)


if __name__ == "__main__":
    main()
