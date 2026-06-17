"""Red cable wrap counter v3 — auto-anchored ROI on the cable cluster.

What changed from v2:

  v2 placed the analysis ROI at a FIXED fraction of the YOLO crop
  (y in [0.15h, 0.35h]). The cross-bar of the T-hook can sit higher
  or lower depending on YOLO box padding + camera angle, so the ROI
  sometimes sat BELOW the actual cross-bar (see the screenshot the
  user shared: cable was on top of the bar, ROI box was below it,
  lines = 0).

  v3 finds the wrap cluster automatically:
    1. Compute the cable mask on the whole YOLO crop.
    2. Project the mask vertically -> row_red profile.
    3. Find the row Y_max with the largest cable cluster
       (peak of a smoothed row_red).
    4. Anchor the ROI to [Y_max - half_h, Y_max + half_h].
    5. Run the row-cluster line counter inside that ROI.

  v3 also loosens HSV/LAB so cable that overlaps the green / metallic
  T-hook frame stays visible:
       S_min 100 -> 60
       V_min  60 -> 40
       LAB B  115-180 -> 100-200
  Cable overlapping the frame loses saturation and shifts toward
  blue in LAB; the loosened ranges keep those pixels in the mask.

Usage:
    python cable_wrap_counter_v3.py photo.png
    python cable_wrap_counter_v3.py rgb.mp4 --zoom 4
    python cable_wrap_counter_v3.py                  # batch all recordings
"""
import argparse
import csv
import glob
import importlib.util
import json
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

# ---------------------------------------------------------------- paths
_HERE       = os.path.dirname(os.path.abspath(__file__))
_INTERN     = os.path.dirname(os.path.dirname(_HERE))
ANALYZER    = os.path.join(_INTERN, "vision_analyzer", "2026_05_26")
LIB_FILE    = os.path.join(_HERE, "analyzer_pipeline_lib.py")
DEFAULT_CFG = os.path.join(_HERE, "analyzer_config_v3.json")
DEFAULT_VID = os.path.join(_INTERN, "videos", "realsense", "recordings")
YOLO_PATH   = os.path.join(_INTERN, "models", "drone_t_hook.pt")
THOOK_NAME  = "muroranIT_t-hook"
DRONE_NAME  = "crazyfile-drone"
IMG_EXTS    = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# Plausibility cap (rig design max).
PLAUS_MAX = 2

# Half-height of the auto-anchored ROI (in zoom-crop pixels).
ROI_HALF_H = 30

# The T-hook cross-bar sits at the VERY TOP of the YOLO crop (user
# confirmed). Search from y=0 down through the upper third so a wrap
# that lands a few pixels below the bar still gets caught.
SEARCH_FROM_FRAC, SEARCH_TO_FRAC = 0.00, 0.35


# ============================================================= export lib
def _ensure_export_lib():
    if not os.path.exists(LIB_FILE):
        if ANALYZER not in sys.path:
            sys.path.insert(0, ANALYZER)
        from export_mixin import _EXPORT_LIB
        header = ('"""Auto-generated from analyzer export_mixin._EXPORT_LIB."""\n'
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


# ============================================================= mask
def lab_aug_mask(bgr, cfg):
    aug = cfg.get("cable_lab_aug", {}) or {}
    if not aug.get("enabled"): return None
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    return cv2.inRange(
        lab,
        (aug.get("L_min", 0),   aug.get("A_min", 150), aug.get("B_min", 0)),
        (aug.get("L_max", 255), aug.get("A_max", 255), aug.get("B_max", 255)))


def drop_small(mask, min_area):
    if min_area <= 0 or mask is None: return mask
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lbl == i] = 255
    return keep


def cable_mask_for(crop, pipe, cfg):
    m1 = pipe.final_mask(crop, key="rgb_mask")
    if m1 is None or m1.ndim != 2:
        m1 = np.zeros(crop.shape[:2], np.uint8)
    m2 = lab_aug_mask(crop, cfg)
    m  = m1 if m2 is None else cv2.bitwise_or(m1, m2)
    return drop_small(m, int(cfg.get("params", {}).get("Min_area", 0)))


# ============================================================= YOLO + EMA box
class HookFinder:
    def __init__(self, model_path, conf, ema_alpha=0.4):
        self.model = None
        self.names = {}
        self.conf  = conf
        self.alpha = ema_alpha
        self.last_thook = None
        self.last_drone = None
        self.ema_thook  = None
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
        if box is None: return self.ema_thook
        b = np.array(box, dtype=np.float32)
        if self.ema_thook is None: self.ema_thook = b
        else:
            a = self.alpha
            self.ema_thook = a * b + (1.0 - a) * self.ema_thook
        return self.ema_thook

    def boxes(self, bgr):
        if self.model is None: return None, None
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
        if self.ema_thook is None: return self.last_thook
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


# ============================================================= ROI + counter
def find_wrap_cluster_y(mask, margin_frac=0.10,
                        from_frac=SEARCH_FROM_FRAC,
                        to_frac=SEARCH_TO_FRAC):
    """Find the row Y* where the cable cluster sits (most likely the
    cross-bar). Walks a smoothed row_red profile in the upper portion
    of the crop and picks the peak. Returns None if no significant
    cable is present."""
    h, w = mask.shape
    x_lo = int(w * margin_frac)
    x_hi = int(w * (1 - margin_frac))
    bar_w = max(1, x_hi - x_lo)
    y_lo = int(h * from_frac)
    y_hi = int(h * to_frac)
    if y_hi - y_lo < 10:
        return None
    seg = mask[y_lo:y_hi, x_lo:x_hi]
    row_red = (seg > 0).sum(axis=1).astype(np.float32)
    # smooth window 11
    if len(row_red) >= 11:
        k = np.ones(11, dtype=np.float32) / 11.0
        row_red = np.convolve(row_red, k, mode="same")
    if row_red.max() < max(8, 0.05 * bar_w):
        return None
    y_star = y_lo + int(np.argmax(row_red))
    return y_star


def m_top_lines_in_band(mask, by, half_h=ROI_HALF_H, margin_frac=0.10,
                        row_red_frac=0.08, gap_merge=3, min_run=2):
    """Count cable lines stacked in an ROI centred on `by`. Same
    row-cluster idea as v2, but the band centre is auto-anchored to
    the wrap cluster Y instead of a fixed fraction of crop height."""
    h, w = mask.shape
    y_lo = max(0, by - half_h)
    y_hi = min(h, by + half_h)
    x_lo = int(w * margin_frac)
    x_hi = int(w * (1.0 - margin_frac))
    bar_w = max(1, x_hi - x_lo)
    thr   = max(4, int(row_red_frac * bar_w))

    bar = mask[y_lo:y_hi, x_lo:x_hi]
    bh = bar.shape[0]
    row_red = (bar > 0).sum(axis=1)
    active  = row_red >= thr

    runs = []
    start = None
    last_end = None
    blanks = 0
    for y in range(bh):
        if active[y]:
            if start is None: start = y
            last_end = y
            blanks = 0
        else:
            if start is not None:
                blanks += 1
                if blanks > gap_merge:
                    runs.append((start, last_end))
                    start = None
    if start is not None:
        runs.append((start, last_end))
    runs = [r for r in runs if (r[1] - r[0] + 1) >= min_run]

    centres = [int((s + e) / 2) for (s, e) in runs]
    pitch = 0.0
    if len(centres) >= 2:
        gaps = [centres[k] - centres[k - 1]
                for k in range(1, len(centres))]
        pitch = float(np.median(gaps))

    return {
        "lines":      int(len(centres)),
        "max_lines":  int(len(centres)),
        "pitch_px":   pitch,
        "column_xs":  centres,            # in band coords
        "band_y0_y1": (y_lo, y_hi),
    }


def m_topo_holes_centred(mask):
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


def count_wraps_v3(mask):
    """v3 wrap counter.
       1. auto-find the wrap cluster Y in the upper half of the crop
       2. count cable lines in the band around it
       3. cross-check with topology holes
       4. fuse with max(), cap at PLAUS_MAX."""
    by = find_wrap_cluster_y(mask)
    if by is None:
        return {"consensus": 0, "wraps_lines": 0, "wraps_topo": 0,
                "median_lines": 0, "max_lines": 0, "pitch_px": 0.0,
                "band_y0": 0, "band_y1": 0, "peak_columns": [],
                "bar_y": 0}
    lines_info = m_top_lines_in_band(mask, by)
    holes = m_topo_holes_centred(mask)
    wraps_lines = min(lines_info["max_lines"], PLAUS_MAX)
    wraps_topo  = min(holes,                    PLAUS_MAX)
    consensus   = max(wraps_lines, wraps_topo)
    return {
        "consensus":     int(consensus),
        "wraps_lines":   int(wraps_lines),
        "wraps_topo":    int(wraps_topo),
        "median_lines":  int(lines_info["lines"]),
        "max_lines":     int(lines_info["max_lines"]),
        "pitch_px":      float(lines_info["pitch_px"]),
        "band_y0":       int(lines_info["band_y0_y1"][0]),
        "band_y1":       int(lines_info["band_y0_y1"][1]),
        "peak_columns":  lines_info["column_xs"],
        "bar_y":         int(by),
    }


# ============================================================= low-pass
class LowPass:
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
    canvas = np.full((h, w, 3), bg, np.uint8)
    resized = cv2.resize(img, (nw, nh), interpolation=inter)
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
        # auto-anchored ROI box
        y0, y1 = stats["band_y0"], stats["band_y1"]
        cv2.rectangle(zp, (0, y0), (zp.shape[1] - 1, y1),
                      (200, 200, 0), 2)
        # detected cross-bar centre
        if stats.get("bar_y"):
            cv2.line(zp, (0, stats["bar_y"]),
                     (zp.shape[1] - 1, stats["bar_y"]),
                     (0, 0, 255), 1)
        # each detected line in the band
        for cy in stats.get("peak_columns", []):
            yy = y0 + int(cy)
            cv2.line(zp, (0, yy), (zp.shape[1] - 1, yy),
                     (0, 165, 255), 1)
        cv2.putText(zp, f"lines={stats['max_lines']}", (4, y0 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
        cv2.putText(zp, f"bar_y={stats['bar_y']}",
                    (4, max(stats['bar_y'] - 4, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    zp_fixed = _letterbox(zp, H, H)
    combo = np.hstack([left, zp_fixed])

    strip = np.zeros((60, combo.shape[1], 3), np.uint8)
    t1 = ("WRAPS smoothed: %d   raw: %d   lines: %d/%d   topo: %d   "
          "pitch %.1f px"
          % (smoothed, stats["consensus"],
             stats["median_lines"], stats["max_lines"],
             stats["wraps_topo"], stats["pitch_px"]))
    t2 = ("v3 auto-anchored ROI on cable cluster  |  red line = "
          "detected cross-bar Y  |  orange = wrap lines")
    cv2.putText(strip, t1, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1)
    cv2.putText(strip, t2, (8, 48), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (180, 220, 255), 1)
    return np.vstack([combo, strip])


# ============================================================= per frame
def analyze_frame(frame, finder, pipe, cfg, zoom):
    th_box, dr_box = finder.boxes(frame)
    blank_stats = {"consensus": 0, "wraps_lines": 0, "wraps_topo": 0,
                   "median_lines": 0, "max_lines": 0, "pitch_px": 0.0,
                   "band_y0": 0, "band_y1": 0, "peak_columns": [],
                   "bar_y": 0}
    if th_box is None:
        return (np.zeros((40, 40), np.uint8),
                np.zeros((40, 40, 3), np.uint8),
                blank_stats, None, dr_box)
    scale = float(cfg.get("params", {}).get("YOLO_Box_Scale", 100)) / 100.0
    pad   = int(cfg.get("params", {}).get("YOLO_Box_Pad", 0))
    x1, y1, x2, y2 = expand_box(th_box, scale, pad, frame.shape)
    raw = frame[y1:y2, x1:x2]
    if raw.size == 0:
        return (np.zeros((40, 40), np.uint8),
                np.zeros((40, 40, 3), np.uint8),
                blank_stats, th_box, dr_box)
    ch, cw = raw.shape[:2]
    crop = cv2.resize(raw, (int(cw * zoom), int(ch * zoom)),
                      interpolation=cv2.INTER_CUBIC)
    mask = cable_mask_for(crop, pipe, cfg)
    stats = count_wraps_v3(mask)
    return mask, crop, stats, th_box, dr_box


def process_image(in_path, pipe, finder, cfg, zoom, out_path):
    img = cv2.imread(in_path)
    if img is None: print("cannot read:", in_path); return
    mask, crop, stats, th_box, dr_box = analyze_frame(
        img, finder, pipe, cfg, zoom)
    panel = annotate(img, th_box, dr_box, crop, mask, stats,
                     stats["consensus"])
    cv2.imwrite(out_path, panel)
    print("\n=== v3 single-image: %s" % os.path.basename(in_path))
    if th_box is None:
        print("  ! YOLO did not find a T-hook; result is 0.")
    print("  wraps           : %d" % stats["consensus"])
    print("  lines (med/max) : %d / %d" % (
        stats["median_lines"], stats["max_lines"]))
    print("  bar_y (auto)    : %d" % stats["bar_y"])
    print("  topology holes  : %d" % stats["wraps_topo"])
    print("  pitch_px        : %.1f" % stats["pitch_px"])
    print("  annotated png   : %s" % out_path)


def process_video(in_path, pipe, finder, cfg, zoom, out_path, csv_path):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        print("  ! cannot open", in_path); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    csv_f, csv_w = None, None
    if csv_path:
        csv_f = open(csv_path, "w", newline="")
        csv_w = csv.writer(csv_f)
        csv_w.writerow(["frame", "wraps_smoothed", "consensus",
                        "max_lines", "median_lines", "wraps_topo",
                        "pitch_px", "bar_y", "thook_box"])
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
                stats["max_lines"], stats["median_lines"],
                stats["wraps_topo"], round(stats["pitch_px"], 2),
                stats["bar_y"],
                ("%d,%d,%d,%d" % th_box) if th_box else "",
            ])
        fi += 1
    cap.release()
    if writer: writer.release()
    if csv_f:  csv_f.close()
    dt = time.time() - t0
    print("  %s -> %s (%d frames, %.1fs, %.1f fps)" % (
        os.path.basename(in_path), out_path, fi, dt,
        fi / max(1e-3, dt)))


# ============================================================= CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?")
    ap.add_argument("--config", default=DEFAULT_CFG)
    ap.add_argument("--zoom",   type=float, default=4.0)
    ap.add_argument("--out",    default=None)
    ap.add_argument("--csv",    default=None)
    args = ap.parse_args()

    if not os.path.exists(args.config):
        # fallback to v2 then v1
        for alt in ("analyzer_config_v2.json", "analyzer_config.json"):
            p = os.path.join(_HERE, alt)
            if os.path.exists(p):
                args.config = p
                print("note: v3 config not found, using:", p)
                break

    lib = _ensure_export_lib()
    pipe = lib.load_pipeline(args.config)
    with open(args.config) as f:
        cfg = json.load(f)
    print("v3 loaded; config:", args.config)
    print("  mode:", cfg.get("strings", {}).get("rgb_detect_mode"),
          " | pre:", len(cfg.get("rgb_pre_pipeline", [])),
          " morph:", len(cfg.get("rgb_pipeline", [])),
          " | LAB-aug:", bool(cfg.get("cable_lab_aug", {}).get("enabled")),
          " | YOLO conf:", cfg.get("params", {}).get("YOLO_Conf"))

    finder = HookFinder(
        YOLO_PATH,
        max(0.01, cfg.get("params", {}).get("YOLO_Conf", 30) / 100.0),
        ema_alpha=0.4)

    if args.input is None:
        vids = sorted(glob.glob(os.path.join(DEFAULT_VID, "*", "rgb.mp4"))) + sorted(
            glob.glob(os.path.join(_INTERN, "realsense", "2026_05_20",
                                   "recordings", "*", "rgb.mp4")))
        if not vids: print("no videos"); return
        out_dir = os.path.join(_HERE, "outputs_v3")
        os.makedirs(out_dir, exist_ok=True)
        print("processing %d video(s) -> %s" % (len(vids), out_dir))
        for v in vids:
            nm = os.path.basename(os.path.dirname(v))
            out = args.out or os.path.join(out_dir, f"{nm}_wrap_v3.mp4")
            csv_path = args.csv or os.path.join(out_dir, f"{nm}_wrap_v3.csv")
            process_video(v, pipe, finder, cfg, args.zoom, out, csv_path)
        return

    ext = os.path.splitext(args.input)[1].lower()
    if ext in IMG_EXTS:
        out = args.out or (os.path.splitext(args.input)[0]
                           + "_wrap_v3.png")
        process_image(args.input, pipe, finder, cfg, args.zoom, out)
    else:
        out = args.out or os.path.join(
            os.path.dirname(args.input), "rgb_cable_wrap_v3.mp4")
        csv_path = args.csv or os.path.join(
            os.path.dirname(args.input), "rgb_cable_wrap_v3.csv")
        process_video(args.input, pipe, finder, cfg, args.zoom,
                      out, csv_path)


if __name__ == "__main__":
    main()
