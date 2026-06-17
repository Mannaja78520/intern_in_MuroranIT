"""Red cable wrap counter on the T-hook (single image OR video).

Pipeline:

    YOLO drone_t_hook.pt -> T-hook box   (drone box optional; we keep
                                          counting if YOLO drops either)
        |
        v
    EMA-stabilised box  ->  crop + 4x upscale
        |
        v
    Vision Analyzer export-lib Pipeline      <-- JSON-driven, GUI-tunable
        |   (HSV/LAB + GaussBlur pre-step + Close/Dilate as configured)
        v
    binary cable mask
        |
        v
    side-strand counter (LEFT / RIGHT of hook center)
        |   The cable is occluded at the TOP of the hook bar, but the
        |   two segments running off the sides toward the drone ARE
        |   visible; one wrap = one strand left AND one strand right,
        |   two wraps = two strands on each side.
        |       wraps_raw = min(left_strands, right_strands)
        v
    + cross-checks: M2 topological holes
        v
    temporal median (7) + EMA (alpha=0.4) low-pass = wraps_smoothed

The export-lib is auto-generated from the analyzer's `_EXPORT_LIB`
template on first run; subsequent runs just import the cached file.

Usage:
    # single image  (prints wrap count, writes annotated PNG)
    python cable_wrap_counter.py photo.png

    # video  (writes <input_dir>/rgb_cable_wrap_counted.mp4 + .csv)
    python cable_wrap_counter.py rgb.mp4 --zoom 4

    # batch every videos/realsense/recordings/*/rgb.mp4
    python cable_wrap_counter.py
"""
import argparse
import csv
import glob
import importlib.util
import json
import os
import sys
import time
from collections import Counter, deque

import cv2
import numpy as np

# ---------------------------------------------------------------- paths
_HERE       = os.path.dirname(os.path.abspath(__file__))
_INTERN     = os.path.dirname(os.path.dirname(_HERE))
ANALYZER    = os.path.join(_INTERN, "vision_analyzer", "2026_05_26")
LIB_FILE    = os.path.join(_HERE, "analyzer_pipeline_lib.py")
DEFAULT_CFG = os.path.join(_HERE, "analyzer_config.json")
DEFAULT_VID = os.path.join(_INTERN, "videos", "realsense", "recordings")
YOLO_PATH   = os.path.join(_INTERN, "models", "drone_t_hook.pt")

THOOK_NAME  = "muroranIT_t-hook"
DRONE_NAME  = "crazyfile-drone"

IMG_EXTS    = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


# ============================================================= export lib
def _ensure_export_lib():
    """Write analyzer_pipeline_lib.py next to this file by composing
    the Vision Analyzer's `_EXPORT_LIB` template. Cache + import."""
    if not os.path.exists(LIB_FILE):
        if ANALYZER not in sys.path:
            sys.path.insert(0, ANALYZER)
        from export_mixin import _EXPORT_LIB
        header = (
            '"""Auto-generated from vision_analyzer/2026_05_26/'
            'export_mixin._EXPORT_LIB.\n\n'
            'This is the analyzer\'s reusable detection pipeline. It\n'
            'reads an analyzer-saved JSON config and reproduces the\n'
            'exact pipeline tuned in the GUI:\n\n'
            '    from analyzer_pipeline_lib import load_pipeline\n'
            '    pipe = load_pipeline("analyzer_config.json")\n'
            '    mask = pipe.final_mask(bgr_image)\n'
            '"""\n'
            'import os\nimport json\nimport cv2\nimport numpy as np\n')
        with open(LIB_FILE, "w") as f:
            f.write(header + _EXPORT_LIB.replace(
                "THIS_LIB.py", os.path.basename(LIB_FILE)))
        print("auto-generated:", LIB_FILE)
    spec = importlib.util.spec_from_file_location(
        "analyzer_pipeline_lib", LIB_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================= mask helpers
def lab_aug_mask(bgr, cfg):
    """LAB-augmented red mask: union the analyzer's HSV result with a
    LAB-a*/b* rule (settings under `cable_lab_aug` in the JSON). The
    union gives v2's broader recall — the analyzer's `hsv_lab` mode
    would AND them, which is too strict for the thin cable."""
    aug = cfg.get("cable_lab_aug", {}) or {}
    if not aug.get("enabled"):
        return None
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    return cv2.inRange(
        lab,
        (aug.get("L_min",   0), aug.get("A_min", 150), aug.get("B_min", 0)),
        (aug.get("L_max", 255), aug.get("A_max", 255), aug.get("B_max", 255)))


def drop_small(mask, min_area):
    if min_area <= 0 or mask is None:
        return mask
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lbl == i] = 255
    return keep


def cable_mask_for(crop, pipe, cfg):
    """Final cable mask: analyzer Pipeline result UNION LAB-aug, then
    drop sub-Min_area specks."""
    m1 = pipe.final_mask(crop, key="rgb_mask")
    if m1 is None or m1.ndim != 2:
        m1 = np.zeros(crop.shape[:2], np.uint8)
    m2 = lab_aug_mask(crop, cfg)
    m  = m1 if m2 is None else cv2.bitwise_or(m1, m2)
    return drop_small(m, int(cfg.get("params", {}).get("Min_area", 0)))


# ============================================================= YOLO + EMA box
class HookFinder:
    """YOLO drone_t_hook.pt with last-good-box fallback AND an EMA on
    the box coords so the crop does not jitter frame-to-frame."""
    def __init__(self, model_path, conf, ema_alpha=0.4):
        self.model = None
        self.names = {}
        self.conf  = conf
        self.alpha = ema_alpha
        self.last_thook = None
        self.last_drone = None
        self.ema_thook  = None        # float (x1,y1,x2,y2)
        try:
            from ultralytics import YOLO
            if os.path.exists(model_path):
                self.model = YOLO(model_path)
                self.names = self.model.names
                print("YOLO loaded:", model_path, self.names)
            else:
                print("YOLO model missing:", model_path)
        except Exception as e:
            print("ultralytics unavailable:", e)

    def _update_ema(self, box):
        if box is None:
            return self.ema_thook
        b = np.array(box, dtype=np.float32)
        if self.ema_thook is None:
            self.ema_thook = b
        else:
            a = self.alpha
            self.ema_thook = a * b + (1.0 - a) * self.ema_thook
        return self.ema_thook

    def boxes(self, bgr):
        """Returns (stabilised_thook_box, drone_box). Drone is optional
        (None when YOLO misses it AND no prior hit)."""
        if self.model is None:
            return None, None
        try:
            res = self.model(bgr, verbose=False, conf=self.conf)[0]
        except Exception as e:
            print("yolo err:", e)
            return self._box_out(), self.last_drone
        th, dr = None, None
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            nm = self.names.get(int(b.cls[0]), "")
            if nm == THOOK_NAME and th is None: th = (x1, y1, x2, y2)
            if nm == DRONE_NAME and dr is None: dr = (x1, y1, x2, y2)
        if th is not None: self.last_thook = th
        if dr is not None: self.last_drone = dr
        self._update_ema(th or self.last_thook)
        return self._box_out(), dr or self.last_drone

    def _box_out(self):
        if self.ema_thook is None:
            return self.last_thook
        return tuple(int(round(v)) for v in self.ema_thook)


def expand_box(box, scale, pad, frame_shape):
    x1, y1, x2, y2 = box
    h, w = frame_shape[:2]
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
    return (int(max(0, cx - bw * 0.5 - pad)),
            int(max(0, cy - bh * 0.5 - pad)),
            int(min(w, cx + bw * 0.5 + pad)),
            int(min(h, cy + bh * 0.5 + pad)))


# ============================================================= wrap counter
def _hook_center(shape):
    """Centre of the T-hook crop: (cx, cy) in mask coords. Most rigs
    here show the hook bar horizontal, so cy ~= horizontal bar line
    and cx is the vertical post that splits left/right."""
    h, w = shape[:2]
    return w // 2, h // 2


def m_side_strands(mask, band_half=10):
    """Count distinct cable strands on the LEFT and RIGHT of the hook
    vertical-post line, looking in a horizontal band centred on the
    bar. Returns (left, right, left_xs, right_xs)."""
    cx, cy = _hook_center(mask.shape)
    h, w = mask.shape
    y0, y1 = max(0, cy - band_half), min(h, cy + band_half + 1)
    left_counts, right_counts = [], []
    left_xs, right_xs = [], []
    for y in range(y0, y1):
        row = (mask[y] > 0).astype(np.int8)
        diffs = np.diff(row)
        starts = np.where(diffs ==  1)[0] + 1
        ends   = np.where(diffs == -1)[0] + 1
        if row[0]:  starts = np.r_[0, starts]
        if row[-1]: ends   = np.r_[ends, w]
        n = min(len(starts), len(ends))
        l, r = 0, 0
        for s, e in zip(starts[:n], ends[:n]):
            mid = (s + e) * 0.5
            if mid < cx:
                l += 1
                if y == cy: left_xs.append(int(mid))
            else:
                r += 1
                if y == cy: right_xs.append(int(mid))
        left_counts.append(l); right_counts.append(r)
    return (int(np.median(left_counts))  if left_counts  else 0,
            int(np.median(right_counts)) if right_counts else 0,
            left_xs, right_xs)


def _skeletonize(mask):
    img  = (mask > 0).astype(np.uint8)
    skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, elem)
        skel   = cv2.bitwise_or(skel, cv2.subtract(img, opened))
        img    = cv2.erode(img, elem)
        if cv2.countNonZero(img) == 0:
            break
    return skel


def m_topo_holes(mask):
    """Count enclosed background components in the cable mask. Each
    closed loop the cable forms around the hook adds one hole.

    Two tightening rules to suppress false positives:
      * the hole's area must be >= 0.2% of the crop area (kills the
        pinholes left when morph almost-but-not-quite closes a gap)
      * the hole's centroid must be inside the centre 70% of the crop
        (kills holes formed by the cable wrapping around BACKGROUND
        bars / rim tape, which sit near the edges)."""
    inv = (mask == 0).astype(np.uint8) * 255
    n, lbl, st, cen = cv2.connectedComponentsWithStats(inv, 8)
    H, W = inv.shape
    border = set()
    border.update(lbl[0, :].tolist())
    border.update(lbl[-1, :].tolist())
    border.update(lbl[:, 0].tolist())
    border.update(lbl[:, -1].tolist())
    min_area = max(20, int(0.0006 * H * W))
    cx_lo, cx_hi = 0.10 * W, 0.90 * W
    cy_lo, cy_hi = 0.10 * H, 0.90 * H
    holes = 0
    for i in range(1, n):
        if i in border: continue
        if int(st[i, cv2.CC_STAT_AREA]) < min_area: continue
        cxi, cyi = cen[i]
        if not (cx_lo <= cxi <= cx_hi and cy_lo <= cyi <= cy_hi):
            continue
        holes += 1
    return holes


def count_wraps(mask):
    """Side-strand + topology, fused.
        wraps_side = min(left_strands, right_strands)
        wraps_topo = enclosed-loop count
        consensus  = max(wraps_side, wraps_topo)

    Why max, not min: at this zoom + after morph two adjacent wraps
    fuse into one thick strand at the L/R margins (so side-counting
    caps at 1 even on a true double wrap), but the loops the cable
    forms above + below the hook bar stay topologically separate, so
    topology catches the second wrap that side-counting misses. Side
    is still needed for partial wraps where the cable has not yet
    fully closed a loop (topo = 0 but side >= 1)."""
    left, right, lxs, rxs = m_side_strands(mask)
    holes = m_topo_holes(mask)
    wraps_side  = min(left, right)
    wraps_topo  = holes
    # Plausibility cap: in this experiment the rig only ever winds the
    # cable up to 2 times. Cap each method at 2 before fusion so a
    # noisy topology read (e.g. fake holes from background tape) can
    # not push the count higher.
    PLAUS_MAX  = 2
    wraps_side = min(wraps_side, PLAUS_MAX)
    wraps_topo = min(wraps_topo, PLAUS_MAX)
    consensus  = max(wraps_side, wraps_topo)

    return {
        "consensus":     int(consensus),
        "wraps_side":    int(wraps_side),
        "wraps_topo":    int(wraps_topo),
        "left_strands":  int(left),
        "right_strands": int(right),
        "left_xs":       lxs,
        "right_xs":      rxs,
    }


# ============================================================= low-pass
class LowPass:
    """Median window followed by EMA. Median kills single-frame spikes
    (motion blur, YOLO miss); EMA softens the remaining steps."""
    def __init__(self, median_n=7, ema_alpha=0.4):
        self.q = deque(maxlen=median_n)
        self.alpha = ema_alpha
        self.ema = None
    def push(self, v):
        self.q.append(v)
        med = float(np.median(list(self.q)))
        if self.ema is None: self.ema = med
        else: self.ema = self.alpha * med + (1.0 - self.alpha) * self.ema
        return int(round(self.ema))


# ============================================================= drawing
def _letterbox(img, w, h, bg=(0, 0, 0)):
    ih, iw = img.shape[:2]
    if iw == 0 or ih == 0:
        return np.full((h, w, 3), bg, np.uint8)
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    inter = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=inter)
    canvas = np.full((h, w, 3), bg, np.uint8)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def annotate(bgr, thook_box, drone_box, zoom_crop, mask, stats, smoothed):
    H, W = bgr.shape[:2]
    left = bgr.copy()
    if thook_box is not None:
        x1, y1, x2, y2 = thook_box
        cv2.rectangle(left, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(left, "T-hook", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)
    if drone_box is not None:
        x1, y1, x2, y2 = drone_box
        cv2.rectangle(left, (x1, y1), (x2, y2), (255, 160, 0), 1)

    zp = zoom_crop.copy()
    if mask.shape == zp.shape[:2] and mask.any():
        zp[mask > 0] = (0.25 * zp[mask > 0]
                        + 0.75 * np.array([0, 255, 255])).astype(np.uint8)
        cx, cy = _hook_center(zp.shape)
        cv2.line(zp, (cx, 0), (cx, zp.shape[0]), (200, 200, 0), 1)
        cv2.line(zp, (0, cy), (zp.shape[1], cy), (180, 180, 255), 1)
        for x in stats.get("left_xs", []):
            cv2.circle(zp, (x, cy), 6, (0, 255, 0), 2)
        for x in stats.get("right_xs", []):
            cv2.circle(zp, (x, cy), 6, (0, 0, 255), 2)
    zp_fixed = _letterbox(zp, H, H)
    combo = np.hstack([left, zp_fixed])

    strip = np.zeros((60, combo.shape[1], 3), np.uint8)
    t1 = ("WRAPS smoothed: %d   raw: %d   side(L %d  R %d)   topo holes: %d"
          % (smoothed, stats["consensus"],
             stats["left_strands"], stats["right_strands"],
             stats["wraps_topo"]))
    t2 = "green = LEFT crossings  |  red = RIGHT crossings  |  wraps = min(L,R)"
    cv2.putText(strip, t1, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1)
    cv2.putText(strip, t2, (8, 48), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (180, 220, 255), 1)
    return np.vstack([combo, strip])


# ============================================================= modes
def analyze_frame(frame, finder, pipe, cfg, zoom):
    """Run the full per-frame detection. Returns
    (panel_bgr, mask, zoom_crop, stats, thook_box, drone_box).
    `stats['consensus']` is the raw wrap count for this frame."""
    th_box, dr_box = finder.boxes(frame)
    if th_box is None:
        stats = {"consensus": 0, "wraps_side": 0, "wraps_topo": 0,
                 "left_strands": 0, "right_strands": 0,
                 "left_xs": [], "right_xs": []}
        crop = np.zeros((40, 40, 3), np.uint8)
        mask = np.zeros((40, 40), np.uint8)
    else:
        scale = float(cfg.get("params", {}).get("YOLO_Box_Scale", 100)) / 100.0
        pad   = int(cfg.get("params", {}).get("YOLO_Box_Pad", 0))
        x1, y1, x2, y2 = expand_box(th_box, scale, pad, frame.shape)
        raw = frame[y1:y2, x1:x2]
        if raw.size == 0:
            stats = {"consensus": 0, "wraps_side": 0, "wraps_topo": 0,
                     "left_strands": 0, "right_strands": 0,
                     "left_xs": [], "right_xs": []}
            crop = np.zeros((40, 40, 3), np.uint8)
            mask = np.zeros((40, 40), np.uint8)
        else:
            ch, cw = raw.shape[:2]
            crop = cv2.resize(raw, (int(cw * zoom), int(ch * zoom)),
                              interpolation=cv2.INTER_CUBIC)
            mask = cable_mask_for(crop, pipe, cfg)
            stats = count_wraps(mask)
    return mask, crop, stats, th_box, dr_box


def process_image(in_path, pipe, finder, cfg, zoom, out_path):
    img = cv2.imread(in_path)
    if img is None:
        print("cannot read image:", in_path); return
    mask, crop, stats, th_box, dr_box = analyze_frame(
        img, finder, pipe, cfg, zoom)
    panel = annotate(img, th_box, dr_box, crop, mask, stats,
                     stats["consensus"])
    cv2.imwrite(out_path, panel)
    print("\n=== single-image analysis: %s" % os.path.basename(in_path))
    if th_box is None:
        print("  ! YOLO did not find a T-hook in this image; result is 0.")
    print("  wraps         : %d" % stats["consensus"])
    print("  side strands  : L=%d  R=%d   ->  min = %d wraps"
          % (stats["left_strands"], stats["right_strands"],
             stats["wraps_side"]))
    print("  topology holes: %d" % stats["wraps_topo"])
    print("  annotated png : %s" % out_path)


def process_video(in_path, pipe, finder, cfg, zoom, out_path, csv_path):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        print("  ! cannot open", in_path); return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    csv_f, csv_w = None, None
    if csv_path:
        csv_f = open(csv_path, "w", newline="")
        csv_w = csv.writer(csv_f)
        csv_w.writerow(["frame", "wraps_smoothed", "consensus",
                        "wraps_side", "wraps_topo",
                        "left_strands", "right_strands", "thook_box"])
    lp = LowPass(median_n=7, ema_alpha=0.4)
    fi, t0 = 0, time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        mask, crop, stats, th_box, dr_box = analyze_frame(
            fr, finder, pipe, cfg, zoom)
        smoothed = lp.push(stats["consensus"])
        panel = annotate(fr, th_box, dr_box, crop, mask, stats, smoothed)
        if writer is None:
            ph, pw = panel.shape[:2]
            writer = cv2.VideoWriter(
                out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                fps, (pw, ph), True)
        writer.write(panel)
        if csv_w:
            csv_w.writerow([
                fi, smoothed, stats["consensus"],
                stats["wraps_side"], stats["wraps_topo"],
                stats["left_strands"], stats["right_strands"],
                ("%d,%d,%d,%d" % th_box) if th_box else "",
            ])
        fi += 1
    cap.release()
    if writer: writer.release()
    if csv_f:  csv_f.close()
    dt = time.time() - t0
    print("  %s -> %s (%d frames, %.1fs, %.1f fps)"
          % (os.path.basename(in_path), out_path, fi, dt,
             fi / max(1e-3, dt)))


# ============================================================= CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?",
                    help="rgb video OR a still image (.png/.jpg/...)")
    ap.add_argument("--config", default=DEFAULT_CFG)
    ap.add_argument("--zoom",   type=float, default=4.0)
    ap.add_argument("--out",    default=None)
    ap.add_argument("--csv",    default=None)
    args = ap.parse_args()

    lib = _ensure_export_lib()
    pipe = lib.load_pipeline(args.config)
    with open(args.config) as f:
        cfg = json.load(f)
    print("export-lib loaded; config:", args.config)
    print("  mode:", cfg.get("strings", {}).get("rgb_detect_mode"),
          " | pre:", len(cfg.get("rgb_pre_pipeline", [])),
          " morph:", len(cfg.get("rgb_pipeline", [])),
          " | LAB-aug:", bool(cfg.get("cable_lab_aug", {}).get("enabled")),
          " | YOLO conf:", cfg.get("params", {}).get("YOLO_Conf"))

    finder = HookFinder(
        YOLO_PATH,
        max(0.01, cfg.get("params", {}).get("YOLO_Conf", 30) / 100.0),
        ema_alpha=0.4)

    # Dispatch: still image / single video / batch
    if args.input is None:
        vids = sorted(glob.glob(os.path.join(DEFAULT_VID, "*", "rgb.mp4")))
        if not vids: print("no videos found"); return
        print("processing %d video(s)" % len(vids))
        for v in vids:
            out = args.out or os.path.join(
                os.path.dirname(v), "rgb_cable_wrap_counted.mp4")
            csv_path = args.csv or os.path.join(
                os.path.dirname(v), "rgb_cable_wrap_counted.csv")
            process_video(v, pipe, finder, cfg, args.zoom, out, csv_path)
        return

    ext = os.path.splitext(args.input)[1].lower()
    if ext in IMG_EXTS:
        out = args.out or (os.path.splitext(args.input)[0]
                           + "_wrap_counted.png")
        process_image(args.input, pipe, finder, cfg, args.zoom, out)
    else:
        out = args.out or os.path.join(
            os.path.dirname(args.input), "rgb_cable_wrap_counted.mp4")
        csv_path = args.csv or os.path.join(
            os.path.dirname(args.input), "rgb_cable_wrap_counted.csv")
        process_video(args.input, pipe, finder, cfg, args.zoom,
                      out, csv_path)


if __name__ == "__main__":
    main()
