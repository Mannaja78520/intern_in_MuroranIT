"""3-Jun live_analyzer - run it yourself, depth on the whole frame focused on
the T-hook, measure any pixel with the cursor.

New on 3-Jun (per the user's feedback):

  * BAR finder is now "hybrid" (the recommended method): take the 2026_06_01/v2
    finder's reliable bar LINE ANGLE (found in the UPPER box, so it ignores the
    base/pyramid) and TRIM the L/R endpoints along that line by depth - keep
    only the near-foreground on-bar run, so the ends sit on the real bar instead
    of running into the background (v2's weakness). Rotation-tolerant (a
    foreshortened bar is a shorter run) and it rejects the base / other objects.
    Cycle finders with `m` (hybrid -> depth -> v2line).
  * LOW-PASS (EMA + dead-band) on the bar + its measurements so they don't shake
    (toggle `l`); ported in spirit from the v2 BarStabilizer.
  * YOLO box grown to 110% (`yolo_box_scale`) so the T-hook isn't clipped.

What this is (per earlier feedback):

  * It RUNS INTERACTIVELY by default - you open it and drive it; it does NOT
    auto-export a video (use `--render` if you want the file).  You scrub /
    play and move the cursor to measure the pixel you care about yourself.
  * The cable detection uses the **2026_06_01/v2 config** (its HSV/LAB
    params + YOLO model).
  * Depth-Anything runs on the **WHOLE frame** every frame and is shown as a
    full-frame depth picture, with the **T-hook (from YOLO) outlined as the
    focus** - it is not reduced to a white blob over the box.
  * Works on any clip, e.g.
        .../videos/realsense/recordings/20260427_152214/rgb.mp4
    Clips with no RealSense depth still (like 20260427_152214) get an
    APPROX metric scale borrowed from a May-20 still (same camera); pass
    `--relative` for raw relative depth instead.

Window: RAW + overlay (T-hook outline, bar, cable, cursor + readout) on the
left | full-frame DA depth (T-hook outlined) + cable mask on the right.

Run (conda env: intern_muroranIT_py312):

  python live_analyzer.py /home/mannaja/intern_in_MuroranIT/intern_program/videos/realsense/recordings/20260427_152214/rgb.mp4
  python live_analyzer.py 20260520_180258               # a recording name works too
  python live_analyzer.py <clip> --render               # export the full video instead

A point you click is a POINT OF INTEREST that FOLLOWS its feature: it is
tracked frame-to-frame (template match in a small window), so when the spot
it sits on moves (the cable, a hook tip) the marker moves with it and its
measured depth / 3-D keeps describing the SAME physical point as it changes
over time.  Toggle the following with `f`.

Controls: SPACE play/pause | frame SLIDER scrub | <- -> step 1 | , . step 10 |
move mouse over LEFT view -> measure | left-click = drop a point of interest
(it follows the feature) | right-click undo | f follow on/off | h bar
follow/held | l low-pass (anti-shake) on/off | m bar finder (hybrid/depth/
v2line) | c clear | s save screenshot | q quit.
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
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "depth_pitch"))
import depth_pitch_analyzer as dpa  # noqa: E402

_INTERN = _HERE
while (os.path.basename(_INTERN) != "intern_program"
       and os.path.dirname(_INTERN) != _INTERN):
    _INTERN = os.path.dirname(_INTERN)
REC_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings")
MAY20_ROOT = os.path.join(REC_ROOT, "2026_05_20", "recordings")
OUT_DIR = os.path.join(_HERE, "outputs")
CFG_PATH = os.path.join(_HERE, "analyzer_config.json")
FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_cfg():
    cfg = json.load(open(CFG_PATH))
    v2p = cfg["v2_config"]
    if not os.path.isabs(v2p):
        v2p = os.path.normpath(os.path.join(_HERE, v2p))
    cfg["v2"] = json.load(open(v2p))
    cfg["v2_path"] = v2p
    return cfg


# --------------------------------------------------------- input resolution
def resolve_input(arg):
    """Accept a video file path, a recording directory, or a recording name.
    Returns (rgb_path, rec_dir, name)."""
    cand = arg
    if os.path.isfile(cand):                       # full path to a video
        rec_dir = os.path.dirname(cand)
        return cand, rec_dir, os.path.basename(rec_dir)
    for base in ("", MAY20_ROOT, REC_ROOT):        # dir or name
        d = cand if base == "" else os.path.join(base, cand)
        if os.path.isdir(d):
            for fn in ("rgb.mp4", "RGB.mp4"):
                p = os.path.join(d, fn)
                if os.path.isfile(p):
                    return p, d, os.path.basename(d.rstrip("/"))
    return None, None, None


def may20_names():
    """The May-20 recordings (the ones with RealSense depth stills)."""
    return sorted(os.path.basename(d) for d in glob.glob(os.path.join(MAY20_ROOT, "*"))
                  if os.path.isdir(d) and os.path.isfile(os.path.join(d, "rgb.mp4")))


def list_videos(source):
    """Every rgb.mp4 under `source` (a dir of recordings, or a recording dir)
    -> list of full paths, the pool you can select from."""
    out = []
    for fn in ("rgb.mp4", "RGB.mp4"):
        p = os.path.join(source, fn)
        if os.path.isfile(p):
            out.append(p)
    for d in sorted(glob.glob(os.path.join(source, "*"))):
        if os.path.isdir(d):
            for fn in ("rgb.mp4", "RGB.mp4"):
                p = os.path.join(d, fn)
                if os.path.isfile(p):
                    out.append(p); break
    return out


def _vlabel(path):
    return os.path.basename(os.path.dirname(path))


# --------------------------------------------------------- v2 detection config
def v2_cable_mask(img, v2):
    """Red cable mask from the 2026_06_01/v2 GUI params (HSV hue + LAB a/b)."""
    p = v2["params"]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (p["H1_low"], p["S_min"], p["V_min"]),
                     (p["H1_high"], p["S_max"], p["V_max"]))
    m2 = cv2.inRange(hsv, (p["H2_low"], p["S_min"], p["V_min"]),
                     (p["H2_high"], p["S_max"], p["V_max"]))
    mask = cv2.bitwise_or(m1, m2)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    mask = cv2.bitwise_and(mask, cv2.inRange(lab[:, :, 1], p["A_min"], p["A_max"]))
    mask = cv2.bitwise_and(mask, cv2.inRange(lab[:, :, 2], p["B_min"], p["B_max"]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return dpa._drop_small(mask, int(p.get("Min_area", 0)))


def _expand_box(box, scale, W, H):
    """Grow a YOLO box about its centre by `scale` (1.1 = 110%), clamped to the
    frame, so the T-hook isn't clipped at the box edges."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0; cy = (y1 + y2) / 2.0
    hw = (x2 - x1) / 2.0 * scale; hh = (y2 - y1) / 2.0 * scale
    return [max(0, int(round(cx - hw))), max(0, int(round(cy - hh))),
            min(W, int(round(cx + hw))), min(H, int(round(cy + hh)))]


class BarLowpass:
    """Low-pass (EMA) + high-pass dead-band on the bar so the drawn line and the
    measurements stop shaking. Ported in spirit from the 2026_06_01/v2
    BarStabilizer: EMA-smooth the bar's centre / angle / half-length, then a
    dead-band so sub-threshold wobble never moves it. Resets on a frame jump
    (scrub) so it tracks the same whether you play or scrub."""

    def __init__(self, cfg):
        bs = cfg.get("bar_lowpass", {})
        self.alpha = float(bs.get("ema_alpha", 0.25))
        self.pos_db = float(bs.get("pos_deadband_px", 2.0))
        self.ang_db = float(bs.get("angle_deadband_deg", 1.0))
        self.len_db = float(bs.get("len_deadband_px", 4.0))
        self.reset()

    def reset(self):
        self.ema = None; self.held = None; self._last_idx = None

    def push(self, bar, idx=None):
        if bar is None:
            self.ema = None; self.held = None; self._last_idx = idx
            return None
        A, B, ang, th = bar
        cx = (A[0] + B[0]) / 2.0; cy = (A[1] + B[1]) / 2.0
        half = math.hypot(B[0] - A[0], B[1] - A[1]) / 2.0
        a2 = math.degrees(math.atan2(B[1] - A[1], B[0] - A[0]))
        if (self._last_idx is not None and idx is not None
                and abs(idx - self._last_idx) > 3):           # scrub -> reset
            self.ema = None; self.held = None
        self._last_idx = idx
        v = np.array([cx, cy, a2, half], np.float32)
        self.ema = v.copy() if self.ema is None else (
            self.alpha * v + (1 - self.alpha) * self.ema)
        if self.held is None:
            self.held = [float(x) for x in self.ema]
        else:
            for i, db in enumerate((self.pos_db, self.pos_db, self.ang_db, self.len_db)):
                if abs(self.ema[i] - self.held[i]) >= db:
                    self.held[i] = float(self.ema[i])
        hcx, hcy, hang, hhalf = self.held
        r = math.radians(hang)
        Ax = int(round(hcx - hhalf * math.cos(r))); Ay = int(round(hcy - hhalf * math.sin(r)))
        Bx = int(round(hcx + hhalf * math.cos(r))); By = int(round(hcy + hhalf * math.sin(r)))
        return ((Ax, Ay), (Bx, By), hang, th) if Ax <= Bx else ((Bx, By), (Ax, Ay), hang, th)


# --------- shared heavy models (so switching between videos is fast) --------
_DA_SHARED = None
_YOLO_SHARED = None


def shared_da():
    global _DA_SHARED
    if _DA_SHARED is None:
        _DA_SHARED = da_depth.DA()
    return _DA_SHARED


def shared_yolo(model_path):
    global _YOLO_SHARED
    if _YOLO_SHARED is None:
        from ultralytics import YOLO
        _YOLO_SHARED = YOLO(model_path)
    return _YOLO_SHARED


# ------------------------------------------------------------- recording
class Recording:
    def __init__(self, rgb_path, rec_dir, name, cfg, relative=False):
        self.cfg = cfg; self.v2 = cfg["v2"]; self.name = name
        self.K = cfg["intrinsics"]; self.rec_dir = rec_dir
        # YOLO from the v2 config (shared across recordings)
        self.yolo = shared_yolo(cfg["v2"]["export_yolo"]["model_path"])
        self.yolo_conf = cfg["v2"]["params"].get("YOLO_Conf", 30) / 100.0
        # cfg for the reused dpa bar/frontview helpers
        self.dp = {"bar": cfg["bar"], "frontview": cfg["frontview"],
                   "intrinsics": cfg["intrinsics"]}
        self.rgb_path = rgb_path
        self.cap = cv2.VideoCapture(rgb_path)
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.W = int(self.cap.get(3)); self.H = int(self.cap.get(4))
        self.da = shared_da()
        self.ab, self.anchor_kind, self.fit_r2 = self._anchor(relative)
        self.orient = dpa.load_orientation(rec_dir)
        self._fc = {}; self._dc = {}; self._ac = {}; self._bc = {}
        # bar LINE follows the bar (median over a small window); LENGTH is held
        self.bar_follow = bool(cfg.get("bar_follow_default", True))
        # how the bar's L/R endpoints are found:
        #   "hybrid" - v2 line ANGLE + depth-trimmed endpoints (default, 3-Jun)
        #   "depth"  - DA foreground T-shape top bar
        #   "v2line" - the V2 Hough line
        self.bar_method = cfg["bar"].get("bar_method", cfg.get("bar_method", "hybrid"))
        # low-pass (EMA + dead-band) so the drawn bar + measurements don't shake
        self.bar_lp = BarLowpass(cfg)
        self.lp_on = bool(cfg.get("bar_lowpass_on", True))
        # temporal stabilisation (re-lock the scale to the static T-hook)
        self.stab = bool(cfg.get("stabilize_default", False))
        self.ref_disp0 = None
        self._held = None                             # cached held bar model

    def _anchor(self, relative):
        if relative:
            return None, "relative (--relative)", None
        # 1) the clip's own RealSense still
        ab, r2 = self._fit_from_still(self.rec_dir)
        if ab:
            return ab, "metric (own still)", r2
        # 2) borrow a May-20 still (same camera) -> APPROX metric
        borrow = self.cfg["anchor"].get("borrow_from")
        if borrow:
            bdir = os.path.join(MAY20_ROOT, borrow)
            ab, r2 = self._fit_from_still(bdir)
            if ab:
                return ab, f"APPROX (borrowed {borrow})", r2
        return None, "relative (no still)", None

    def _fit_from_still(self, rec_dir):
        rgb_p = os.path.join(rec_dir, "calibration", "frame_01.jpg")
        rs_p = os.path.join(rec_dir, "calibration", "frame_01_depth.png")
        if not (os.path.isfile(rgb_p) and os.path.isfile(rs_p)):
            return None, None
        rgb = cv2.imread(rgb_p)
        rs = cv2.imread(rs_p, cv2.IMREAD_UNCHANGED)
        if rgb is None or rs is None:
            return None, None
        disp = self.da.disp(rgb)
        ab = da_depth.fit_metric(disp, rs)
        if ab is None:
            return None, None
        _, r2 = da_depth.fit_quality(disp, rs, ab)
        return ab, r2

    # -- caches ---------------------------------------------------------
    def frame(self, idx):
        idx = max(0, min(self.n - 1, idx))
        if idx not in self._fc:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, im = self.cap.read()
            self._fc[idx] = im if ok else np.zeros((self.H, self.W, 3), np.uint8)
            if len(self._fc) > 300:
                self._fc.pop(next(iter(self._fc)))
        return self._fc[idx]

    def disp(self, idx):
        idx = max(0, min(self.n - 1, idx))
        if idx not in self._dc:
            self._dc[idx] = self.da.disp(self.frame(idx))
            if len(self._dc) > 300:
                self._dc.pop(next(iter(self._dc)))
        return self._dc[idx]

    def _ref_disp(self, idx):
        """Median DA disparity over the (static) T-hook box - the stabilise
        reference. None if no box this frame."""
        box, _ = self.detect(idx)
        if not box:
            return None
        r = self.disp(idx)[box[1]:box[3], box[0]:box[2]]
        return float(np.median(r)) if r.size else None

    def Zmap(self, idx):
        """Metric depth (mm) if anchored, else None.

        With self.stab on, the frame's disparity is rescaled so the T-hook
        region matches the reference frame's - this cancels Depth-Anything's
        per-frame breathing, so static points (and any point you measure)
        stop drifting over time. Assumes the camera + T-hook are static."""
        if self.ab is None:
            return None
        disp = self.disp(idx)
        if self.stab:
            if self.ref_disp0 is None:
                self.ref_disp0 = self._ref_disp(idx)
            rd = self._ref_disp(idx)
            if self.ref_disp0 and rd and rd > 1e-6:
                disp = disp * (self.ref_disp0 / rd)
        return da_depth.disp_to_Z(disp, self.ab)

    def detect(self, idx):
        """Per-frame YOLO box + bar (no calibration still needed). The box is
        grown to `yolo_box_scale` (110%) so the T-hook is never clipped at the
        edges. Cached."""
        if idx not in self._ac:
            img = self.frame(idx)
            res = self.yolo(img, conf=self.yolo_conf, verbose=False)[0]
            box = None
            for b in res.boxes:
                if self.yolo.names[int(b.cls[0])] == "muroranIT_t-hook":
                    box = _expand_box([int(v) for v in b.xyxy[0]],
                                      float(self.cfg.get("yolo_box_scale", 1.1)),
                                      self.W, self.H); break
            bar = dpa.detect_bar(img, box, self.dp) if box else None
            self._ac[idx] = (box, bar)
            if len(self._ac) > 300:
                self._ac.pop(next(iter(self._ac)))
        return self._ac[idx]

    def held_bar(self, k=15):
        """The HELD bar model: detect the bar (V2 line) + measure its length
        (interior depth) on K frames spread over the clip, take the MEDIAN ->
        a stable bar line + length that does not flicker frame-to-frame (the
        bar is rigid). Cached; press 'b' to re-measure."""
        if self._held is not None:
            return None if self._held == "none" else self._held
        idxs = sorted(set(int(t) for t in np.linspace(0, self.n - 1, k)))
        As, Bs, angs, lens, deps = [], [], [], [], []
        for i in idxs:
            box, _ = self.detect(i)
            if not box:
                continue
            bd = self.bar_endpoints(i, box)
            if not bd:
                continue
            A, B, ang, _ = bd
            As.append(A); Bs.append(B); angs.append(ang)
            bm = self.measure_bar_mm(i, A, B)          # on-bar samples only
            if bm and 80 < bm["length_mm"] < 900:
                lens.append(bm["length_mm"]); deps.append(bm["depth_mm"])
        if not As:
            self._held = "none"
            return None
        self._held = {
            "A": (int(np.median([p[0] for p in As])),
                  int(np.median([p[1] for p in As]))),
            "B": (int(np.median([p[0] for p in Bs])),
                  int(np.median([p[1] for p in Bs]))),
            "ang": float(np.median(angs)),
            "thick": self.cfg["bar"].get("thickness_px", 8),
            "length_mm": float(np.median(lens)) if lens else None,
            "length_std": float(np.std(lens)) if len(lens) > 1 else 0.0,
            "depth_mm": float(np.median(deps)) if deps else None,
            "depth_std": float(np.std(deps)) if len(deps) > 1 else 0.0,
            "n": len(As), "n_len": len(lens)}
        return self._held

    def measure_bar_mm(self, idx, A, B, n=40, inset=0.08):
        """Measure ONLY the part of the line that is actually ON THE BAR.

        The bar is a rigid rod at a near-constant (smoothly varying) depth, so
        the depth sampled along the line stays in a tight band where it sits on
        the bar, and JUMPS to a very different depth where the line crosses the
        background (the net / wall behind, much farther). We sample depth along
        the line, find the dominant consistent-depth band and prefer the NEAREST
        well-populated one (the bar is in front of the back), then keep only the
        samples inside that band - so the far background is dropped and we don't
        accidentally 'measure the back'. The 3-D length is fit on the on-bar
        samples and extrapolated over their span to the full bar.

        Returns {length_mm, depth_mm, inlier_frac, depth_spread_mm} or None.
        None when no depth band gathers enough samples -> the depth varies too
        much, so the line is NOT on one bar (length is not trustworthy)."""
        Z = self.Zmap(idx)
        if Z is None:
            return None
        samp = []                                      # (t, u, v, z)
        for t in np.linspace(inset, 1 - inset, n):
            u = int(round(A[0] + (B[0] - A[0]) * t))
            v = int(round(A[1] + (B[1] - A[1]) * t))
            if 0 <= v < self.H and 0 <= u < self.W and Z[v, u] > 0:
                samp.append((t, u, v, float(Z[v, u])))
        if len(samp) < 6:
            return None
        zv = np.array([s[3] for s in samp])
        band = float(self.cfg["bar"].get("depth_band_mm", 200))
        thr = max(6, int(self.cfg["bar"].get("min_inlier_frac", 0.4) * len(zv)))
        # candidate consistent-depth clusters (centre = each sample's depth);
        # the BAR = the nearest cluster that's populated enough (in front of back)
        cands = []
        for c in zv:
            m = np.abs(zv - c) <= band
            if int(m.sum()) >= thr:
                cands.append(float(np.median(zv[m])))
        if not cands:
            return None                                # depth too scattered: not one bar
        bar_z = min(cands)                             # nearest populated band = the bar
        inl = [s for s in samp if abs(s[3] - bar_z) <= band]
        if len(inl) < 6:
            return None
        P = np.array([dpa.backproject(s[1], s[2], s[3], self.K) for s in inl])
        tin = np.array([s[0] for s in inl])
        span_t = float(tin.max() - tin.min())
        if span_t < 0.2:                               # on-bar samples cover too little
            return None
        c = P.mean(0); axis = np.linalg.svd(P - c)[2][0]
        proj = (P - c) @ axis
        zin = np.array([s[3] for s in inl])
        return {"length_mm": float((proj.max() - proj.min()) / span_t),
                "depth_mm": float(np.median(zin)),
                "inlier_frac": len(inl) / len(samp),
                "depth_spread_mm": float(zin.std())}

    def bar_endpoints(self, idx, box):
        """Per-frame bar LEFT/RIGHT endpoints inside the t-hook box.

        "hybrid" (default): take the v2 finder's reliable bar LINE ANGLE (found
        in the UPPER box, so it ignores the base) and TRIM the endpoints along
        that line by depth - keep only the near-foreground (on-bar) run, so the
        ends sit on the real bar instead of running into the background (v2's
        weakness). Rotation-tolerant: a foreshortened bar is just a shorter run.
        "depth": the DA-foreground top-bar finder. "v2line": the raw v2 line.
        Each falls back to the next if it finds nothing."""
        if box is None:
            return None
        if self.bar_method == "v2line":
            return detect_bar_v2(self.frame(idx), box, self.cfg)
        if self.bar_method == "depth":
            return (detect_bar_depth(self, idx, box, self.cfg)
                    or detect_bar_v2(self.frame(idx), box, self.cfg))
        return (detect_bar_hybrid(self, idx, box, self.cfg)        # hybrid (default)
                or detect_bar_depth(self, idx, box, self.cfg)
                or detect_bar_v2(self.frame(idx), box, self.cfg))

    def smoothed_bar(self, idx, win=None):
        """Bar LINE that FOLLOWS the bar but is steadied: the bar endpoint finder
        is run on a small window of frames CENTRED on idx and the endpoints/angle
        are MEDIANED, so the line tracks real movement of the bar without the
        per-frame jitter (the median rejects the odd bad detection). Centred +
        order-independent, so it behaves the same while scrubbing as playing.
        The bar's physical LENGTH stays the held constant (held_bar) - only the
        on-screen position/orientation moves. Returns (A, B, ang, thick) or
        None; cached per idx."""
        if win is None:
            win = int(self.cfg.get("bar_smooth_win", 2))
        if idx in self._bc:
            return self._bc[idx]
        As, Bs, angs = [], [], []
        for j in range(max(0, idx - win), min(self.n, idx + win + 1)):
            box, _ = self.detect(j)
            if not box:
                continue
            bd = self.bar_endpoints(j, box)
            if not bd:
                continue
            A, B, ang, _ = bd
            As.append(A); Bs.append(B); angs.append(ang)
        if As:
            A = (int(np.median([p[0] for p in As])), int(np.median([p[1] for p in As])))
            B = (int(np.median([p[0] for p in Bs])), int(np.median([p[1] for p in Bs])))
            res = (A, B, float(np.median(angs)), self.cfg["bar"].get("thickness_px", 8))
        else:                                          # no t-hook near idx
            res = None                                 # bar_for decides whether to HOLD
        self._bc[idx] = res
        if len(self._bc) > 300:
            self._bc.pop(next(iter(self._bc)))
        return res

    def bar_for(self, idx):
        """The bar line to draw on frame idx.

        FOLLOW mode: the smoothed/following bar. When the T-hook is NOT seen at
        idx, HOLD the last-seen bar for only up to `bar_hold_frames` frames
        (~5-10), then UNHOLD (return None -> no bar drawn) - so a brief dropout
        coasts but a real disappearance clears the bar instead of freezing it.
        HELD mode ('h'): always the global static held line."""
        if not self.bar_follow:
            hb = self.held_bar()
            return ((tuple(hb["A"]), tuple(hb["B"]), hb["ang"], hb["thick"])
                    if hb else None)
        bar = self.smoothed_bar(idx)
        if bar is not None:
            return bar
        hold = int(self.cfg.get("bar_hold_frames", 8))
        for back in range(1, hold + 1):               # nearest recent detection
            for j in (idx - back, idx + back):
                if 0 <= j < self.n:
                    b = self.smoothed_bar(j)
                    if b is not None:
                        return b
        return None                                    # unheld: T-hook gone

    def bar_view(self, idx):
        """The bar to DRAW + MEASURE: the followed/held bar passed through the
        low-pass (EMA + dead-band) so it does not shake frame-to-frame. Toggle
        the low-pass with 'l'."""
        bar = self.bar_for(idx)
        if not self.lp_on:
            return bar
        return self.bar_lp.push(bar, idx)

    def lr_length_mm(self, idx, A, B, inset_px=5, win=2):
        """The bar's LEFT and RIGHT endpoints in 3-D from the camera distance.
        Samples depth a few px INSIDE each end so it reads the bar, not the
        edge/background, then back-projects the ACTUAL L/R pixels with that
        depth. Returns (length_mm, PA, PB) where PA/PB are the XYZ locations
        (mm) of L and R and length_mm is the straight-line 3-D distance; None
        if no metric depth at the ends."""
        if self.ab is None:
            return None
        def _inset(P, Q):
            v = np.array(Q, float) - np.array(P, float)
            L = float(np.linalg.norm(v)) or 1.0
            return (int(round(P[0] + v[0] / L * inset_px)),
                    int(round(P[1] + v[1] / L * inset_px)))
        a = _inset(A, B); b = _inset(B, A)
        pa = self.probe(idx, a[0], a[1], win); pb = self.probe(idx, b[0], b[1], win)
        if not (pa and pb and pa.get("z") and pb.get("z")):
            return None
        PA = np.array(dpa.backproject(A[0], A[1], pa["z"], self.K))
        PB = np.array(dpa.backproject(B[0], B[1], pb["z"], self.K))
        return float(np.linalg.norm(PA - PB)), PA, PB

    # -- 3-D probe ------------------------------------------------------
    def probe(self, idx, u, v, win=2):
        """Depth + 3-D at a pixel. Returns a dict; 'metric' False if relative."""
        h, w = self.H, self.W
        if not (0 <= u < w and 0 <= v < h):
            return None
        Z = self.Zmap(idx)
        if Z is None:                                  # relative only
            d = self.disp(idx)
            p = d[max(0, v - win):v + win + 1, max(0, u - win):u + win + 1]
            return {"u": u, "v": v, "metric": False, "disp": float(np.median(p))}
        p = Z[max(0, v - win):v + win + 1, max(0, u - win):u + win + 1]
        vals = p[p > 0]
        if not vals.size:
            return {"u": u, "v": v, "metric": True, "z": None}
        z = float(np.median(vals))
        P = dpa.backproject(u, v, z, self.K)
        return {"u": u, "v": v, "metric": True, "z": z,
                "X": P[0], "Y": P[1], "Z": P[2], "dist": float(np.linalg.norm(P))}


# ----------------------------------------------------------- point-of-interest
class PointTracker:
    """A measured point that FOLLOWS its feature across frames.

    When you click, it grabs a small grayscale patch around that pixel as a
    template.  On every displayed frame it re-locates the patch by template
    matching inside a local search window and moves the point to the best
    match - so the marker stays on the SAME physical spot (cable, hook tip)
    even as that spot moves, and the depth / 3-D readout changes accordingly.
    Translation-only (good enough for the small inter-frame motion here); if
    the match is weak the point holds its last position and is flagged LOST."""

    def __init__(self, rec, idx, u, v, cfg=None):
        cfg = cfg or {}
        self.rec = rec
        self.half = int(cfg.get("template_half_px", 10))
        self.search = int(cfg.get("search_radius_px", 28))
        self.thresh = float(cfg.get("match_threshold", 0.30))
        self.pos = (int(u), int(v))
        self.home = (int(u), int(v)); self.home_idx = int(idx)
        self.tmpl = self._patch(idx, u, v)
        self.score = 1.0; self.lost = False

    def _gray(self, idx):
        return cv2.cvtColor(self.rec.frame(idx), cv2.COLOR_BGR2GRAY)

    def _patch(self, idx, u, v):
        g = self._gray(idx); h, w = g.shape; hf = self.half
        u = int(min(max(hf, u), w - hf - 1)); v = int(min(max(hf, v), h - hf - 1))
        return g[v - hf:v + hf + 1, u - hf:u + hf + 1].copy()

    def update(self, idx):
        """Re-locate the point in frame `idx`; returns the (u, v) it moved to."""
        if self.tmpl is None or self.tmpl.std() < 1e-3:    # featureless patch
            return self.pos
        g = self._gray(idx); H, W = g.shape; hf = self.half; sr = self.search
        cu, cv = self.pos
        x0 = int(min(max(0, cu - sr - hf), max(0, W - 1)))
        y0 = int(min(max(0, cv - sr - hf), max(0, H - 1)))
        x1 = int(min(W, cu + sr + hf + 1)); y1 = int(min(H, cv + sr + hf + 1))
        region = g[y0:y1, x0:x1]
        if region.shape[0] < self.tmpl.shape[0] or region.shape[1] < self.tmpl.shape[1]:
            return self.pos
        r = cv2.matchTemplate(region, self.tmpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, mloc = cv2.minMaxLoc(r)
        self.score = float(mx)
        if mx >= self.thresh:
            self.pos = (x0 + mloc[0] + hf, y0 + mloc[1] + hf)
            self.lost = False
        else:
            self.lost = True                              # keep last good pos
        return self.pos


# ------------------------------------------------------------------- drawing
def _box_text(img, lines, org, scale=0.45, fg=(255, 255, 255)):
    x, y = org
    w = max(cv2.getTextSize(s, FONT, scale, 1)[0][0] for s in lines) + 10
    h = int(len(lines) * (scale * 34 + 4)) + 6
    ov = img.copy()
    cv2.rectangle(ov, (x - 5, y - 16), (x - 5 + w, y - 16 + h), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.55, img, 0.45, 0, img)
    yy = y
    for s in lines:
        cv2.putText(img, s, (x, yy), FONT, scale, fg, 1, cv2.LINE_AA)
        yy += int(scale * 34 + 4)


def cursor_lines(info, kind):
    """Both types for a pixel: XYZ (full 3-D back-projection + straight-line
    distance) AND relative (depth only = the camera distance Z)."""
    if info is None:
        return ["off image"]
    if not info["metric"]:
        return [f"px ({info['u']},{info['v']})",
                f"DA depth (relative): {info['disp']:.2f}",
                "higher = nearer  [no metric anchor]"]
    if info.get("z") is None:
        return [f"px ({info['u']},{info['v']})  depth n/a"]
    return [f"px ({info['u']},{info['v']})",
            f"XYZ ({info['X']:.0f},{info['Y']:.0f},{info['Z']:.0f}) mm",
            f"XYZ dist  {info['dist']/1000:.3f} m",
            f"rel (depth only)  {info['z']/1000:.3f} m"]


def marker_readout(rec, idx, markers, tracks=None):
    """Readout for the placed point(s) of interest. ONE point -> its live 3-D /
    depth, which CHANGES frame-to-frame as the tracked feature moves (+ the
    match score / LOST flag). TWO points -> each position plus the 3-D distance
    and depth gap between them (also live as both points follow their spots)."""
    if not markers:
        return []
    if len(markers) == 1:
        u, v = markers[0]
        lines = [f"M1 px ({u},{v})"]
        lines += cursor_lines(rec.probe(idx, u, v), rec.anchor_kind)[1:]
        if tracks and tracks[0] is not None:
            t = tracks[0]
            lines.append(f"match {t.score:.2f}" + ("  LOST" if t.lost else ""))
        return lines
    return pair_lines(rec, idx, markers[-2], markers[-1])


def pair_lines(rec, idx, a, b):
    """Readout for a selected PAIR, BOTH types: the XYZ distance (full 3-D
    between the two back-projected points) AND the relative distance from depth
    only (the difference in camera distance, |Z1-Z2|)."""
    ia, ib = rec.probe(idx, *a), rec.probe(idx, *b)
    if rec.ab is None:                                  # relative depth only
        da = ia["disp"] if ia else 0.0; db = ib["disp"] if ib else 0.0
        return ["PAIR (relative depth, no mm):",
                f"M1 ({a[0]},{a[1]}) depth {da:.2f}",
                f"M2 ({b[0]},{b[1]}) depth {db:.2f}"]
    if not (ia and ib and ia.get("z") and ib.get("z")):
        return ["PAIR: depth n/a at a point"]
    d3 = np.linalg.norm(np.array(dpa.backproject(a[0], a[1], ia["z"], rec.K)) -
                        np.array(dpa.backproject(b[0], b[1], ib["z"], rec.K)))
    return [f"M1 ({ia['X']:.0f},{ia['Y']:.0f},{ia['Z']:.0f})",
            f"M2 ({ib['X']:.0f},{ib['Y']:.0f},{ib['Z']:.0f}) mm",
            f"XYZ dist  {d3:.0f} mm",
            f"rel (depth only)  {abs(ia['z']-ib['z']):.0f} mm"]


def depth_picture(rec, idx, box, bar):
    """Full-frame DA depth, T-hook OUTLINED as the focus (not masked out)."""
    Z = rec.Zmap(idx)
    if Z is not None:
        pic = dpa.colourise_depth(Z, rec.cfg["depth"]["colormap_lo_mm"],
                                  rec.cfg["depth"]["colormap_hi_mm"])
    else:                                              # relative: normalise disp
        d = rec.disp(idx)
        dn = ((d - d.min()) / (d.max() - d.min() + 1e-6) * 255).astype(np.uint8)
        pic = cv2.applyColorMap(dn, cv2.COLORMAP_TURBO)
    if box:
        cv2.rectangle(pic, (box[0], box[1]), (box[2], box[3]), (255, 255, 255), 2)
        cv2.putText(pic, "T-hook", (box[0], box[1] - 5), FONT, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    if bar:
        A, B, _, _ = bar
        cv2.line(pic, A, B, (255, 255, 255), 1)
    return pic


# ---------- V2 Hough bar finder (ported from 2026_06_01/v2, more stable) -----
def _v2_bar_hough(crop):
    H, W = crop.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 60, 150)
    min_len = max(30, W // 8)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=max(40, min_len),
                            minLineLength=min_len, maxLineGap=20)
    if lines is None:
        return None
    best = None
    for ln in lines:
        x1, y1, x2, y2 = ln[0]
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        while ang > 90: ang -= 180
        while ang < -90: ang += 180
        if abs(ang) > 35:
            continue
        length = math.hypot(x2 - x1, y2 - y1)
        score = length - 0.5 * (y1 + y2) / 2.0      # prefer long + high
        if best is None or score > best[0]:
            best = (score, (x1 + x2) / 2.0, (y1 + y2) / 2.0, ang, length)
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]        # cx, cy, ang, length


def _v2_bar_white_green(crop):
    H, W = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    for v_min, s_max, g_s, g_v in ((110, 80, 50, 50), (90, 90, 40, 40),
                                   (70, 100, 30, 30)):
        hook = cv2.bitwise_or(cv2.inRange(hsv, (0, 0, v_min), (180, s_max, 255)),
                              cv2.inRange(hsv, (35, g_s, g_v), (85, 255, 255)))
        bar = cv2.morphologyEx(hook, cv2.MORPH_OPEN, cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(15, W // 20), 1)))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(bar, 8)
        cand = [(st[i, 1], i) for i in range(1, n)
                if st[i, 2] >= max(20, W // 12)
                and st[i, 2] >= st[i, 3] * 1.2 and st[i, 4] >= 50]
        if cand:
            i = min(cand)[1]
            x, y, w, h = (st[i, 0], st[i, 1], st[i, 2], st[i, 3])
            pts = cv2.findNonZero((lbl == i).astype(np.uint8))
            vx, vy, _, _ = cv2.fitLine(pts, cv2.DIST_HUBER, 0, .01, .01).ravel()
            ang = math.degrees(math.atan2(vy, vx))
            while ang > 90: ang -= 180
            while ang < -90: ang += 180
            if abs(ang) > 35:
                ang = 0.0
            return x + w / 2.0, y + h / 2.0, ang, float(w)
    return None


def _clip_line_to_box(px0, py0, ang, box):
    """Clip the infinite line through (px0,py0) at angle `ang` to the YOLO box
    rectangle (Liang-Barsky). Returns (A_left, B_right) on the box boundary, or
    None if the line misses the box. This makes the bar's frame extent = its
    span INSIDE the t-hook box (the crossbar spans the box)."""
    x1, y1, x2, y2 = box
    dx = math.cos(math.radians(ang)); dy = math.sin(math.radians(ang))
    tmin, tmax = -1e9, 1e9
    for p, d, lo, hi in ((px0, dx, x1, x2), (py0, dy, y1, y2)):
        if abs(d) < 1e-9:                              # parallel to this axis
            if p < lo or p > hi:
                return None
        else:
            ta, tb = (lo - p) / d, (hi - p) / d
            if ta > tb:
                ta, tb = tb, ta
            tmin = max(tmin, ta); tmax = min(tmax, tb)
    if tmin > tmax:
        return None
    A = (int(round(px0 + tmin * dx)), int(round(py0 + tmin * dy)))
    B = (int(round(px0 + tmax * dx)), int(round(py0 + tmax * dy)))
    return (A, B) if A[0] <= B[0] else (B, A)


def detect_bar_v2(img, box, cfg, search_frac=0.55):
    """Stable bar line via the V2 Hough/white-green finder, restricted to the
    top of the YOLO box. The detected line (centre + angle) is then CLIPPED to
    the t-hook box, so the bar is measured ONLY inside the box and its frame
    length is the crossbar's span across the box (not a partial Hough segment).
    Returns (A_left, B_right, angle, thickness) in full-frame coords, or the
    bright-crossbar fallback."""
    x1, y1, x2, y2 = box
    cy2 = y1 + int(search_frac * (y2 - y1))
    crop = img[y1:cy2, x1:x2]
    res = _v2_bar_hough(crop) or _v2_bar_white_green(crop)
    if res is None:
        return dpa.detect_bar(img, box, cfg)         # fallback
    cx, cy, ang, _length = res
    clipped = _clip_line_to_box(x1 + cx, y1 + cy, ang, box)
    if clipped is None:
        return dpa.detect_bar(img, box, cfg)         # fallback
    A, B = clipped
    return A, B, ang, cfg["bar"].get("thickness_px", 8)


def detect_bar_depth(rec, idx, box, cfg):
    """Find the bar's LEFT and RIGHT endpoints straight from the Depth-Anything
    depth, using the T-hook YOLO box.

    Inside the box the T-hook is the NEAR foreground and the background (net /
    wall) is clearly farther, so we split the box's DA disparity into near vs
    far (Otsu), keep the largest near blob = the T-shape, and measure the TOP
    bar only: the crossbar sits at the top of the T, so if the foreground runs
    well below it (the vertical post, or a lower bar in the frame) we keep only
    the top band and read THAT bar's extreme-LEFT / extreme-RIGHT foreground
    columns as the two endpoints (the crossbar is the widest thing there, so
    this is tilt-proof). No metric needed (works on raw relative DA).
    Returns (A_left, B_right, angle, thickness) or None if no clear T-shape."""
    x1, y1, x2, y2 = box
    d = rec.disp(idx)[y1:y2, x1:x2].astype(np.float32)     # higher = nearer
    H, W = d.shape
    if d.size < 50:
        return None
    dn = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    # split near (T-hook) vs far (background); use the Otsu binary itself
    _, fg = cv2.threshold(dn, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = (fg > 0).astype(np.uint8)                         # near = foreground
    if not 0.02 < fg.mean() < 0.92:                        # no clear near/far split
        return None
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))     # largest near blob = T-shape
    ys, xs = np.where(lbl == big)
    if xs.size < 30:
        return None
    thick = int(cfg["bar"].get("thickness_px", 8))
    band = max(2 * thick, int(cfg["bar"].get("top_bar_band_px", 18)))
    # keep ONLY the TOP bar: follow the T-shape's TOP EDGE per column and keep a
    # thin band just below it -> the vertical post and anything hanging lower
    # drop out. Then take the blob holding the topmost pixel = the top bar (a
    # wider LOWER bar becomes a separate blob and is ignored). The per-column
    # edge tracks the bar's own slope, so this stays correct when the bar tilts.
    INF = 1 << 30
    top_row = np.full(W, INF, np.int64)
    np.minimum.at(top_row, xs, ys)
    keep = ys <= top_row[xs] + band
    barm = np.zeros((H, W), np.uint8)
    barm[ys[keep], xs[keep]] = 1
    barm = cv2.morphologyEx(barm, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n2, lbl2, _, _ = cv2.connectedComponentsWithStats(barm, 8)
    if n2 <= 1:
        return None
    y0 = int(ys.min()); cols0 = xs[ys == y0]
    lab = int(lbl2[y0, int(np.median(cols0))])             # blob at the topmost pixel
    if lab == 0:
        return None
    bys, bxs = np.where(lbl2 == lab)
    # top-bar ends = the extreme-left / extreme-right columns of THAT blob
    xL = int(bxs.min()); xR = int(bxs.max())
    if xR - xL < max(15, W // 6):                          # not bar-like wide
        return None
    yL = int(np.median(bys[bxs == xL])); yR = int(np.median(bys[bxs == xR]))
    A = (x1 + xL, y1 + yL); B = (x1 + xR, y1 + yR)
    ang = math.degrees(math.atan2(B[1] - A[1], B[0] - A[0]))
    return A, B, ang, thick


def _bar_ends_on_line(rec, idx, box, cx, cy, ang, cfg):
    """Given a bar LINE (full-frame centre cx,cy + angle), find the true L/R
    endpoints by walking the line and keeping the contiguous NEAR-foreground
    (on-bar) run around the centre. Depth drops to the background mark the ends,
    which fixes the v2 line's habit of over-running into the background. Uses DA
    disparity (higher = nearer), so no metric needed. None if the centre isn't
    on the foreground (the line missed the bar)."""
    x1, y1, x2, y2 = box
    disp = rec.disp(idx); H, W = disp.shape
    boxd = disp[y1:y2, x1:x2]
    if boxd.size < 50:
        return None
    lo = float(np.percentile(boxd, 15)); hi = float(np.percentile(boxd, 95))
    rng = max(1e-6, hi - lo)
    dxx = math.cos(math.radians(ang)); dyy = math.sin(math.radians(ang))

    def samp(t):
        u = int(round(cx + dxx * t)); v = int(round(cy + dyy * t))
        if x1 <= u < x2 and y1 <= v < y2 and 0 <= u < W and 0 <= v < H:
            return float(disp[v, u])
        return None
    cvals = [s for s in (samp(t) for t in range(-4, 5)) if s is not None]
    if len(cvals) < 4:
        return None
    ref = float(np.median(cvals))
    if ref < lo + float(cfg["bar"].get("bar_fg_frac", 0.45)) * rng:   # centre not near
        return None
    band = rng * float(cfg["bar"].get("bar_depth_band_frac", 0.30))
    gaptol = int(cfg["bar"].get("bar_walk_gap", 4))
    maxt = (x2 - x1) + (y2 - y1)

    def walk(sign):
        t = 0; good = 0; miss = 0
        while abs(t) < maxt:
            t += sign; val = samp(t)
            if val is not None and abs(val - ref) <= band:
                good = t; miss = 0
            else:
                miss += 1
                if miss > gaptol:
                    break
        return good
    tL = walk(-1); tR = walk(1)
    A = (int(round(cx + dxx * tL)), int(round(cy + dyy * tL)))
    B = (int(round(cx + dxx * tR)), int(round(cy + dyy * tR)))
    return (A, B) if A[0] <= B[0] else (B, A)


def detect_bar_hybrid(rec, idx, box, cfg):
    """v2 line ANGLE + depth-trimmed ENDPOINTS (the recommended method).

    The v2 Hough / white-green finder gives a reliable bar LINE (centre + angle)
    found in the UPPER part of the box, so it ignores the base/pyramid; but its
    endpoints sometimes run into the background. We take that line's angle and
    centre and trim the ends along it by depth (`_bar_ends_on_line`), keeping
    only the near-foreground on-bar run - so the L/R points sit on the real bar.
    Rotation-tolerant (a foreshortened bar is a shorter run) and it rejects the
    base/background. Returns (A, B, angle, thickness) or None."""
    x1, y1, x2, y2 = box
    cy2 = y1 + int(0.55 * (y2 - y1))                       # upper box, like v2
    crop = rec.frame(idx)[y1:cy2, x1:x2]
    res = _v2_bar_hough(crop) or _v2_bar_white_green(crop)
    if res is None:
        return None
    cxc, cyc, ang, _len = res
    ep = _bar_ends_on_line(rec, idx, box, x1 + cxc, y1 + cyc, ang, cfg)
    if ep is None:
        return None
    A, B = ep
    if math.hypot(B[0] - A[0], B[1] - A[1]) < int(cfg["bar"].get("bar_min_width_px", 12)):
        return None                                        # too short to be the bar
    return A, B, ang, int(cfg["bar"].get("thickness_px", 8))


def annotate_full(rec, idx):
    """Full-res annotated frame (T-hook outline, bar, cable, wrap markers)
    in ORIGINAL pixel coordinates, plus the detections + per-wrap pitch.
    The BAR LINE FOLLOWS the bar per frame, steadied by a window-median +
    low-pass (rec.bar_view) so it doesn't shake. Press 'h' for a fully static
    held line, 'l' to toggle the low-pass."""
    img = rec.frame(idx).copy()
    box, _ = rec.detect(idx)
    bar = rec.bar_view(idx)
    red = v2_cable_mask(img, rec.v2)
    if box:
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (0, 200, 255), 1)
    img[red > 0] = (0, 0, 255)
    pitches = []
    if bar:
        A, B, ang, thick = bar
        cv2.line(img, A, B, (0, 220, 0), 2)
        # the bar's LEFT and RIGHT points, marked on the t-hook
        cv2.circle(img, A, 6, (0, 255, 0), -1); cv2.circle(img, B, 6, (0, 255, 0), -1)
        cv2.putText(img, "L", (A[0] - 16, A[1] - 9), FONT, 0.6, (0, 255, 0), 2,
                    cv2.LINE_AA)
        cv2.putText(img, "R", (B[0] + 8, B[1] - 9), FONT, 0.6, (0, 255, 0), 2,
                    cv2.LINE_AA)
        bd = dpa.bar_dict(A, B, ang, thick)
        fv = dpa.frontview_wraps(red, bd, rec.cfg["frontview"])
        cx, cy = bd["cx"], bd["cy"]; slope = math.tan(math.radians(ang))
        mmpp = rec.cfg["bar"]["length_mm"] / max(1.0, math.hypot(B[0]-A[0], B[1]-A[1]))
        xs = sorted(fv["wrap_x"]) if fv["wrap_x"] else sorted(fv["crossing_x"])
        pts = [(x, int(round(dpa._bar_y_at(x, cx, cy, slope)))) for x in xs]
        for p in pts:
            cv2.circle(img, p, 7, (0, 255, 255), 2)
        pitches = [round((pts[i][0]-pts[i-1][0]) * mmpp) for i in range(1, len(pts))]
    return img, box, bar, red, pitches


def _crop_rect(W, H, zoom, center):
    cw = max(16, int(round(W / zoom))); ch = max(16, int(round(H / zoom)))
    cx, cy = center
    x0 = int(min(max(0, cx - cw // 2), W - cw))
    y0 = int(min(max(0, cy - ch // 2), H - ch))
    return x0, y0, cw, ch


HEADER_H = 178          # text banner ABOVE the video (keeps the image clean)


def _short_anchor(rec):
    ak = rec.anchor_kind
    for key, lab in (("own still", "RS-anchored"), ("frozen", "RS frozen"),
                     ("RealSense anchor", "RS-matched"), ("APPROX", "DA approx"),
                     ("relative", "relative")):
        if key in ak:
            return lab
    return ak[:14]


def build_header(rec, idx, zoom, box, bar, pitches, cur_orig, markers, width,
                 tracks=None, tracking=False):
    """Status banner ABOVE the video (so the image stays clean), laid out in
    well-spaced rows so nothing overlaps: title, status, the BAR's L/R points,
    the L-R length from the camera distance, pitch; with live CURSOR + POINT
    read-outs in their own column on the right."""
    hd = np.full((HEADER_H, width, 3), (22, 22, 22), np.uint8)

    def put(s, x, y, c=(235, 235, 235), sc=0.46):
        cv2.putText(hd, s, (x, y), FONT, sc, c, 1, cv2.LINE_AA)

    rx = max(360, width - 416)                         # right read-out column
    # right-column background (only down to y=150 so the keys row stays clear)
    cv2.rectangle(hd, (rx - 12, 0), (width, 150), (22, 22, 22), -1)
    cv2.line(hd, (rx - 12, 8), (rx - 12, 146), (70, 70, 70), 1)

    # ---- LEFT: title, status, bar, length, pitch (short lines, generous gaps) --
    put(f"live_analyzer   {rec.name}   f {idx}/{rec.n-1}   zoom {zoom:.1f}x",
        12, 28, (0, 230, 255), 0.5)
    stab = "  STAB" if getattr(rec, "stab", False) else ""
    lp = "  LP" if getattr(rec, "lp_on", False) else ""
    follow = "FOLLOW" if getattr(rec, "bar_follow", True) else "HELD"
    pit = f"   pitch {', '.join(map(str, pitches))} mm" if pitches else ""
    put(f"depth {_short_anchor(rec)}   bar {follow}/"
        f"{getattr(rec, 'bar_method', 'hybrid')}{lp}{stab}{pit}", 12, 54,
        (170, 205, 170), 0.46)
    if bar:
        A, B = bar[0], bar[1]
        px_len = int(round(math.hypot(B[0] - A[0], B[1] - A[1])))
        lr = rec.lr_length_mm(idx, A, B)
        if lr:
            length_mm, PA, PB = lr                     # endpoint XYZ locations
            put(f"BAR  L  px ({A[0]},{A[1]})    XYZ "
                f"({PA[0]:.0f},{PA[1]:.0f},{PA[2]:.0f}) mm", 12, 82, (255, 255, 255), 0.5)
            put(f"     R  px ({B[0]},{B[1]})    XYZ "
                f"({PB[0]:.0f},{PB[1]:.0f},{PB[2]:.0f}) mm", 12, 108, (255, 255, 255), 0.5)
            put(f"L-R  {px_len} px    XYZ {length_mm:.0f} mm    rel (depth only) "
                f"{abs(PA[2] - PB[2]):.0f} mm", 12, 134, (90, 235, 90), 0.5)
        else:
            put(f"BAR  L ({A[0]},{A[1]})    R ({B[0]},{B[1]})    {px_len} px",
                12, 82, (255, 255, 255), 0.56)
            msg = ("XYZ / length  n/a  (relative depth - no metric anchor)"
                   if rec.ab is None else "XYZ / length  depth not available at the ends")
            put(msg, 12, 108, (150, 150, 150) if rec.ab is None else (0, 175, 255), 0.5)
    else:
        put("BAR  not found  (no t-hook box in view)", 12, 82, (0, 175, 255), 0.56)

    # ---- RIGHT: live CURSOR + POINT read-outs ----
    put("CURSOR", rx, 28, (200, 200, 200), 0.5)
    if cur_orig:
        for i, ln in enumerate(cursor_lines(rec.probe(idx, *cur_orig), rec.anchor_kind)):
            put(ln, rx, 50 + i * 19, (255, 255, 255), 0.45)
    else:
        put("move mouse over video", rx, 50, (130, 130, 130), 0.45)
    px2 = rx + 208
    if markers:
        tg = " TRACK ON" if tracking else " TRACK OFF"
        put("POINT" + ("S" if len(markers) >= 2 else "") + tg, px2, 28,
            (0, 230, 230) if tracking else (120, 160, 160), 0.5)
        for i, ln in enumerate(marker_readout(rec, idx, markers, tracks)):
            put(ln, px2, 50 + i * 19, (0, 230, 230), 0.44)
    elif tracks is not None:
        put("click to drop a point", px2, 28, (130, 130, 130), 0.46)
        put("(it follows the spot;", px2, 50, (110, 110, 110), 0.42)
        put(" toggle with f)", px2, 70, (110, 110, 110), 0.42)

    # ---- keys (full width, drawn last so nothing covers it; fits in the body) -
    put("keys  space=play  1-9/slider=video  wheel=zoom  click=point  f=track  "
        "c=clear  t=stab  h=hold  l=lowpass  m=finder  b=bar  0=pan  s=save  q=quit",
        12, 170, (140, 140, 140), 0.4)
    return hd


def build_composite(rec, idx, zoom, pan, cursor_disp, markers, tracks=None,
                    tracking=False):
    """Header banner (all text) on top of a CLEAN video: left = main view
    zoomed `zoom`x on `pan` (cursor/markers map back to true pixels), right =
    full-frame DA depth (zoom box) + cable mask.
    Returns (composite, crop_tuple, depth_panel_tuple). The crop's last two
    fields are the (x,y) offset of the main view inside the composite, so the
    mouse callback can convert window coords -> main-local."""
    W, H = rec.W, rec.H
    full, box, bar, red, pitches = annotate_full(rec, idx)
    if pan is None:
        pan = (((box[0] + box[2]) // 2, (box[1] + box[3]) // 2) if box
               else (W // 2, H // 2))
    x0, y0, cw, ch = _crop_rect(W, H, zoom, pan)
    main = cv2.resize(full[y0:y0 + ch, x0:x0 + cw], (W, H),
                      interpolation=cv2.INTER_NEAREST)
    sx, sy = W / cw, H / ch
    to_disp = lambda ox, oy: (int(round((ox - x0) * sx)), int(round((oy - y0) * sy)))
    to_orig = lambda dx, dy: (int(round(x0 + dx / sx)), int(round(y0 + dy / sy)))
    # markers (graphics only on the image; the numbers/3-D go in the header)
    for i, (mu, mv) in enumerate(markers):
        if x0 <= mu < x0 + cw and y0 <= mv < y0 + ch:
            dp = to_disp(mu, mv)
            lost = bool(tracks and i < len(tracks) and tracks[i] is not None
                        and tracks[i].lost)
            col = (0, 160, 255) if lost else (0, 255, 255)  # orange if tracking lost
            cv2.drawMarker(main, dp, col, cv2.MARKER_CROSS, 16, 2)
            cv2.putText(main, str(i + 1), (dp[0] + 7, dp[1] - 6), FONT, 0.5,
                        col, 1, cv2.LINE_AA)
    if len(markers) >= 2:
        cv2.line(main, to_disp(*markers[-2]), to_disp(*markers[-1]), (0, 255, 255), 1)
    cur_orig = None
    if cursor_disp:
        cxd, cyd = cursor_disp
        cur_orig = to_orig(cxd, cyd)
        cv2.line(main, (cxd, 0), (cxd, H), (70, 70, 70), 1)
        cv2.line(main, (0, cyd), (W, cyd), (70, 70, 70), 1)
        cv2.circle(main, (cxd, cyd), 5, (255, 255, 255), 1)
    # right strip (thumbnail labels are outside the main video -> fine)
    rw = 320; rh = H // 2
    depth = depth_picture(rec, idx, box, bar)
    cv2.rectangle(depth, (x0, y0), (x0 + cw, y0 + ch), (255, 255, 255), 2)
    if cur_orig:
        cv2.drawMarker(depth, cur_orig, (255, 255, 255), cv2.MARKER_CROSS, 14, 1)
    dthumb = cv2.resize(depth, (rw, rh))
    cv2.rectangle(dthumb, (0, 0), (rw - 1, 16), (30, 30, 30), -1)
    cv2.putText(dthumb, "DA depth (full frame) - click to pan", (4, 12), FONT,
                0.38, (255, 255, 255), 1, cv2.LINE_AA)
    cthumb = cv2.cvtColor(cv2.resize(red, (rw, H - rh)), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(cthumb, (0, 0), (rw - 1, 16), (30, 30, 30), -1)
    cv2.putText(cthumb, "cable mask (v2 config)", (4, 12), FONT, 0.4,
                (255, 255, 255), 1, cv2.LINE_AA)
    body = np.hstack([main, np.vstack([dthumb, cthumb])])
    header = build_header(rec, idx, zoom, box, bar, pitches, cur_orig, markers,
                          body.shape[1], tracks=tracks, tracking=tracking)
    comp = np.vstack([header, body])
    # crop carries the main-view offset (0, HEADER_H) for the mouse mapping
    return comp, (x0, y0, cw, ch, sx, sy, 0, HEADER_H), (W, HEADER_H, rw, rh)


ZOOM_LEVELS = [1, 2, 4, 8]


def _open_file_dialog():
    """Browse the filesystem and pick a video (select from source)."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        p = filedialog.askopenfilename(
            title="Select a video",
            initialdir=REC_ROOT,
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
        root.destroy()
        return p or None
    except Exception as e:
        print("  file dialog unavailable:", e)
        return None


# ------------------------------------------------------------- interactive
def run_interactive(rec, recs=None, builder=None):
    """`recs` = list of recording names you can switch between (video
    selector); `builder(name) -> Recording` rebuilds when you pick one."""
    win = "live_analyzer"
    cv2.namedWindow(win)
    z0 = float(rec.cfg.get("zoom_default", 1))
    recs = list(recs) if recs else []             # pool of rgb.mp4 PATHS
    vid0 = recs.index(rec.rgb_path) if rec.rgb_path in recs else 0
    st = {"idx": 0, "play": False, "cursor": None, "markers": [], "tracks": [],
          "tracking": bool(rec.cfg.get("track_default", True)),
          "guard": False, "guard_z": False, "zoom": z0, "pan": None,
          "crop": None, "dpanel": None, "vid": vid0, "want_vid": vid0}
    Z_MIN, Z_MAX = 1.0, 8.0                       # zoom slider: pos = (zoom-1)*10
    multi = bool(builder and recs)

    def _set_zoom(z):
        st["zoom"] = float(min(Z_MAX, max(Z_MIN, z)))
        st["guard_z"] = True
        cv2.setTrackbarPos("zoom", win, int(round((st["zoom"] - 1) * 10)))
        st["guard_z"] = False

    def on_track(pos):
        if not st["guard"]:
            st["idx"] = pos

    def on_vid(pos):                              # the VIDEO selector
        st["want_vid"] = pos

    def on_zoom(pos):                              # the zoom SLIDER (pick it yourself)
        if not st["guard_z"]:
            st["zoom"] = float(min(Z_MAX, max(Z_MIN, 1.0 + pos / 10.0)))

    def on_mouse(ev, x, y, flags, _):
        crop = st["crop"]
        if not crop:
            return
        x0, y0, cw, ch, sx, sy, offx, offy = crop
        in_main = (offx <= x < offx + rec.W) and (offy <= y < offy + rec.H)
        mx, my = x - offx, y - offy                    # main-local (header offset)
        if ev == cv2.EVENT_MOUSEWHEEL:            # wheel = zoom toward the cursor
            if in_main:
                st["pan"] = (int(x0 + mx / sx), int(y0 + my / sy))
            _set_zoom(st["zoom"] * (1.25 if cv2.getMouseWheelDelta(flags) > 0
                                    else 0.8))
            return
        if in_main:                                    # main (zoomed) view
            st["cursor"] = (mx, my)
            if ev == cv2.EVENT_LBUTTONDOWN:
                if len(st["markers"]) >= 2:            # a 3rd click = new pair
                    st["markers"].clear(); st["tracks"].clear()
                u = int(round(x0 + mx / sx)); v = int(round(y0 + my / sy))
                st["markers"].append((u, v))           # a point that FOLLOWS its
                st["tracks"].append(PointTracker(      # feature across frames
                    rec, st["idx"], u, v, rec.cfg.get("tracker")))
            elif ev == cv2.EVENT_RBUTTONDOWN and st["markers"]:
                st["markers"].pop(); st["tracks"].pop()
        else:                                          # header / right panels
            st["cursor"] = None
            if ev == cv2.EVENT_LBUTTONDOWN and st["dpanel"]:
                px, py, rw, rh = st["dpanel"]
                if x >= px and py <= y < py + rh:      # depth thumb -> pan there
                    st["pan"] = (int((x - px) * rec.W / rw),
                                 int((y - py) * rec.H / rh))

    if multi:
        cv2.createTrackbar("video", win, vid0, max(1, len(recs) - 1), on_vid)
    cv2.createTrackbar("frame", win, 0, max(1, rec.n - 1), on_track)
    cv2.createTrackbar("zoom", win, int(round((z0 - 1) * 10)),
                       int((Z_MAX - 1) * 10), on_zoom)
    cv2.setMouseCallback(win, on_mouse)
    if multi:
        print("  videos: " + " | ".join(f"{i+1}={_vlabel(r)}"
                                         for i, r in enumerate(recs))
              + "\n  select: number keys 1-9 | the VIDEO slider | o=open a "
                "file from anywhere")
    print(f"  interactive: {rec.n} frames | anchor: {rec.anchor_kind} | "
          f"zoom {st['zoom']:.1f}x | point tracking "
          f"{'ON' if st['tracking'] else 'OFF'}\n  zoom: drag the ZOOM slider, "
          "scroll the wheel (toward cursor), or +/- / z keys\n  keys: "
          "click=drop a point of interest (FOLLOWS its feature; 3rd=new pair) | "
          "right-click=undo | f=follow on/off | c=clear all | 0=reset pan | "
          "t=stabilise (stop drift) | h=bar follow/held | l=low-pass (anti-shake) | "
          "m=bar finder (hybrid/depth/v2line) | b=re-measure bar | "
          "click depth panel=pan | space/slider/arrows | s=save | q=quit")
    while True:
        if multi and st["want_vid"] != st["vid"]:        # switch recording
            tgt = st["want_vid"]
            print(f"  loading {_vlabel(recs[tgt])} ...")
            try:
                rec = builder(recs[tgt])
                st["vid"] = tgt
                st["idx"] = 0; st["markers"].clear(); st["tracks"].clear()
                st["pan"] = None; st["cursor"] = None
                try:
                    cv2.setTrackbarMax("frame", win, max(1, rec.n - 1))
                except Exception:
                    pass
                st["guard"] = True; cv2.setTrackbarPos("frame", win, 0)
                st["guard"] = False
            except Exception as e:                        # e.g. fusion needs a still
                print(f"  cannot open {_vlabel(recs[tgt])}: {e}")
                st["want_vid"] = st["vid"]
                cv2.setTrackbarPos("video", win, st["vid"])
        if st["play"]:
            st["idx"] = (st["idx"] + 1) % rec.n
            st["guard"] = True; cv2.setTrackbarPos("frame", win, st["idx"])
            st["guard"] = False
        if st["tracking"]:                            # follow each point of interest
            for i, t in enumerate(st["tracks"]):
                if t is not None:
                    st["markers"][i] = t.update(st["idx"])
        comp, crop, dpanel = build_composite(rec, st["idx"], st["zoom"],
                                             st["pan"], st["cursor"], st["markers"],
                                             st["tracks"], st["tracking"])
        st["crop"] = crop; st["dpanel"] = dpanel
        cv2.imshow(win, comp)
        k = cv2.waitKey(30 if st["play"] else 16) & 0xFF
        if k == ord("q"):
            break
        elif k == ord(" "):
            st["play"] = not st["play"]
        elif k == ord("c"):
            st["markers"].clear(); st["tracks"].clear()
        elif k == ord("f"):                       # toggle: point follows its feature
            st["tracking"] = not st["tracking"]
            print(f"  point tracking: {'ON' if st['tracking'] else 'OFF'}")
        elif k in (ord("+"), ord("=")):
            _set_zoom(st["zoom"] * 1.25)
        elif k in (ord("-"), ord("_")):
            _set_zoom(st["zoom"] * 0.8)
        elif k == ord("z"):                       # quick cycle to next preset
            nxt = next((zl for zl in ZOOM_LEVELS if zl > st["zoom"] + 1e-6),
                       ZOOM_LEVELS[0])
            _set_zoom(nxt)
        elif k == ord("0"):
            st["pan"] = None
        elif multi and ord("1") <= k <= ord("9") and (k - ord("1")) < len(recs):
            st["want_vid"] = k - ord("1")         # number key = pick that video
            cv2.setTrackbarPos("video", win, st["want_vid"])
        elif multi and k == ord("o"):             # open a video from anywhere
            picked = _open_file_dialog()
            if picked:
                if picked not in recs:
                    recs.append(picked)
                    try:
                        cv2.setTrackbarMax("video", win, len(recs) - 1)
                    except Exception:
                        pass
                st["want_vid"] = recs.index(picked)
                cv2.setTrackbarPos("video", win, st["want_vid"])
        elif k == ord("t"):                       # toggle temporal stabilise
            rec.stab = not rec.stab
            rec.ref_disp0 = None                  # re-lock to the current frame
            print(f"  stabilise: {'ON' if rec.stab else 'OFF'}")
        elif k == ord("h"):                       # toggle bar: follow vs held
            rec.bar_follow = not rec.bar_follow
            print(f"  bar: {'FOLLOW (smoothed, tracks movement)' if rec.bar_follow else 'HELD (static)'}")
        elif k == ord("m"):                       # cycle bar finder: hybrid->depth->v2line
            order = ["hybrid", "depth", "v2line"]
            rec.bar_method = order[(order.index(rec.bar_method) + 1) % 3] \
                if rec.bar_method in order else "hybrid"
            rec._held = None; rec._bc.clear()     # re-detect with the new method
            rec.bar_lp.reset()
            names = {"hybrid": "HYBRID (v2 angle + depth-trim)",
                     "depth": "DA-depth T-shape", "v2line": "V2 Hough line"}
            print(f"  bar finder: {names[rec.bar_method]}")
        elif k == ord("l"):                       # toggle the anti-shake low-pass
            rec.lp_on = not rec.lp_on
            rec.bar_lp.reset()
            print(f"  bar low-pass (anti-shake): {'ON' if rec.lp_on else 'OFF'}")
        elif k == ord("b"):                       # re-measure the held bar
            rec._held = None
            hb = rec.held_bar()
            print(f"  bar re-measured: {hb['length_mm'] and round(hb['length_mm'])}"
                  f" mm (n={hb['n_len']})" if hb else "  bar not found")
        elif k in (81, ord(",")):
            st["idx"] = max(0, st["idx"] - (10 if k == ord(",") else 1))
            cv2.setTrackbarPos("frame", win, st["idx"])
        elif k in (83, ord(".")):
            st["idx"] = min(rec.n - 1, st["idx"] + (10 if k == ord(".") else 1))
            cv2.setTrackbarPos("frame", win, st["idx"])
        elif k == ord("s"):
            os.makedirs(OUT_DIR, exist_ok=True)
            p = os.path.join(OUT_DIR, f"{rec.name}_f{st['idx']:05d}.png")
            cv2.imwrite(p, comp); print("  saved", p)
    cv2.destroyAllWindows()


def run_render(rec):
    os.makedirs(OUT_DIR, exist_ok=True)
    vc = rec.cfg["video"]; total = vc["max_frames"] or rec.n
    probe, _, _ = build_composite(rec, 0, 1, None, None, [])
    out = os.path.join(OUT_DIR, f"{rec.name}_live.mp4")
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), vc["fps"],
                         (probe.shape[1], probe.shape[0]))
    for idx in range(0, total, vc["every"]):
        comp, _, _ = build_composite(rec, idx, 1, None, None, [])
        vw.write(comp)
        if idx % 200 == 0:
            print(f"    {idx}/{total}", end="\r")
    vw.release()
    print(f"  full video -> {os.path.basename(out)}  ({total} frames)")


# ------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?", default="20260427_152214",
                    help="video path, recording dir, or recording name "
                         "(default: 20260427_152214)")
    ap.add_argument("--render", action="store_true",
                    help="export the full annotated video instead of running live")
    ap.add_argument("--relative", action="store_true",
                    help="raw relative DA depth (no metric anchor)")
    ap.add_argument("--stabilize", action="store_true",
                    help="lock the depth scale to the static T-hook each frame "
                         "so measurements stop drifting over time (toggle with t)")
    ap.add_argument("--source", default=None,
                    help="folder of recordings to select from (default: all "
                         "recordings). In-app: number keys / video slider / o=open")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    cfg = load_cfg()
    if args.max_frames is not None:
        cfg["video"]["max_frames"] = args.max_frames
    rgb_path, rec_dir, name = resolve_input(args.input)
    if rgb_path is None:
        sys.exit("could not find an rgb.mp4 for: " + args.input)
    print(f"[ {name} ]  {rgb_path}")
    rec = Recording(rgb_path, rec_dir, name, cfg, relative=args.relative)
    if args.stabilize:
        rec.stab = True
    print(f"  {rec.n} frames | depth anchor: {rec.anchor_kind}"
          + (f" (R2={rec.fit_r2:.3f})" if rec.fit_r2 else "")
          + (" | STABILISE on" if rec.stab else ""))
    print(f"  bar {rec.cfg['bar']['length_mm']:.0f}mm "
          f"+/-{rec.cfg['bar'].get('length_tol_pct', 0):.0f}% (sets the pitch scale)")
    if args.render:
        run_render(rec)
    elif not (os.environ.get("DISPLAY") or sys.platform in ("darwin", "win32")):
        print("  No display ($DISPLAY unset): the interactive window can't "
              "open on this machine.\n  Run this on a machine with a display "
              "to drive it with the mouse, or use --render to export the "
              "annotated video.")
    else:
        if args.source:
            recs = list_videos(args.source)
        else:                                     # default pool: all recordings
            recs = list_videos(REC_ROOT) + list_videos(MAY20_ROOT)
        if rgb_path not in recs:
            recs = [rgb_path] + recs

        def _build(path):
            rp, rd, n2 = resolve_input(path)
            return Recording(rp, rd, n2, cfg, relative=args.relative)
        run_interactive(rec, recs, _build)


if __name__ == "__main__":
    main()
