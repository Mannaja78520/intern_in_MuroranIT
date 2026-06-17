"""Red cable wrap counter v2 — TOP-band line counting.

What changed from v1:

  v1: analysed a horizontal band at the MIDDLE of the YOLO T-hook crop
      (y = 0.5 h). That spot is the empty space inside the green
      wireframe — almost no cable there. v1 also tried side-strand
      counting (L vs R) which fuses adjacent wraps into one strand
      after morph, so it capped at 1 wrap.

  v2: the wraps actually sit on the horizontal CROSS-BAR of the
      T-hook, which lives near the TOP of the YOLO crop (y in roughly
      [0.15 h, 0.40 h]). v2 looks there directly.

      Counting rule: for every column x inside the hook width, project
      the cable mask vertically and count distinct red segments at
      that column. That count is the number of cable strands stacked
      on top of each other at that x — i.e. how many times the cable
      has wound around the bar there. Median across columns =
      'wraps_lines'. 1 line on the bar = 1 wrap pass, 2 lines = 2
      wrap passes, etc.

      We ALSO keep topology (closed-loop count) as a sanity check;
      the consensus is the max of (lines, topo) capped at the rig's
      stated maximum (2).

Pitch: pitch_px = median vertical gap between adjacent cable lines
across the columns. 0 means a single line (one wrap or laid).
~20-30 px (at 4x zoom) means two wraps spaced by ~5-7 px in the
source — visually overlapping but topologically distinct.

Detection chain (tuned by the 3-step sweep over 16 wrap candidates
including the 152214 top-of-hook frames):

  HSV  H1 0-12  H2 160-180  S 100-255  V 60-255
  LAB  A 150-255  B 115-180     (UNION with HSV)
  Blur none                     (any blur erased thin cable signal)
  Morph Close 5x5 + Dilate 3x3  (smallest chain that held the bar
                                 wraps together without flooding)

Usage:
    python cable_wrap_counter_v2.py photo.png
    python cable_wrap_counter_v2.py rgb.mp4 --zoom 4
    python cable_wrap_counter_v2.py                  # batch every recording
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
DEFAULT_CFG = os.path.join(_HERE, "analyzer_config_v2.json")
DEFAULT_VID = os.path.join(_INTERN, "videos", "realsense", "recordings")
YOLO_PATH   = os.path.join(_INTERN, "models", "drone_t_hook.pt")

THOOK_NAME = "muroranIT_t-hook"
DRONE_NAME = "crazyfile-drone"
IMG_EXTS   = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# Top-band region (fraction of crop height) where the hook cross-bar
# and the wraps sit. Kept narrow so the cable extension going up to
# the drone (often visible above the bar) does not get counted as an
# extra 'line'.
TOP_BAND_LO, TOP_BAND_HI = 0.15, 0.35

# Plausibility cap (user-confirmed: the rig only winds up to 2 times).
PLAUS_MAX = 2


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


# ============================================================= YOLO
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


# ============================================================= v2 wrap counter
def _top_band(mask):
    """Slice the top-band (where the hook cross-bar lives)."""
    h = mask.shape[0]
    y0, y1 = int(TOP_BAND_LO * h), int(TOP_BAND_HI * h)
    return mask[y0:y1], y0, y1


def m_top_lines(mask, margin_frac=0.10, row_red_frac=0.10,
                gap_merge=3, min_run=2):
    """Row-cluster line counter (low-threshold version).

    Inside the top band and trimmed to the hook width:
      1. row_red[y] = red pixel count on row y
      2. row is "red-active" if row_red[y] >= row_red_frac * bar_width
      3. group consecutive red-active rows, merging runs separated by
         <= `gap_merge` blank rows (closes 1-2 row dents in the mask)
      4. drop runs shorter than `min_run` rows (kills 1-row salt-pepper)
    Each remaining run = one cable line stacked on the bar = one wrap.

    `column_xs` returns the y-centres of each run (used to draw the
    horizontal markers on the annotation).
    """
    band, y0, y1 = _top_band(mask)
    bh, bw = band.shape
    x_lo = int(bw * margin_frac)
    x_hi = int(bw * (1.0 - margin_frac))
    bar_w = max(1, x_hi - x_lo)
    thr   = max(4, int(row_red_frac * bar_w))

    bar = band[:, x_lo:x_hi]
    row_red = (bar > 0).sum(axis=1)
    active  = row_red >= thr

    # find runs of active rows, joining runs across small gaps
    runs = []
    cur_start = None
    blanks = 0
    for y in range(bh):
        if active[y]:
            if cur_start is None: cur_start = y
            cur_end = y
            blanks = 0
        else:
            if cur_start is not None:
                blanks += 1
                if blanks > gap_merge:
                    runs.append((cur_start, cur_end))
                    cur_start = None
    if cur_start is not None:
        runs.append((cur_start, cur_end))

    # drop short runs (noise specks)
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
        "column_xs":  centres,
        "band_y0_y1": (y0, y1),
    }


def m_topo_holes_centred(mask):
    """Enclosed-loop count, filtered to loops near the centre and
    above the minimum area."""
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


def count_wraps_v2(mask):
    lines_info = m_top_lines(mask)
    holes      = m_topo_holes_centred(mask)
    wraps_lines = min(lines_info["max_lines"], PLAUS_MAX)
    wraps_topo  = min(holes,                   PLAUS_MAX)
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
        y0, y1 = stats["band_y0"], stats["band_y1"]
        cv2.rectangle(zp, (0, y0), (zp.shape[1] - 1, y1),
                      (200, 200, 0), 1)
        # draw a horizontal marker at every detected cluster centre
        for cy in stats.get("peak_columns", []):
            yy = y0 + int(cy)
            cv2.line(zp, (0, yy), (zp.shape[1] - 1, yy),
                     (0, 165, 255), 1)
        cv2.putText(zp, f"lines={stats['max_lines']}", (4, y0 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
    zp_fixed = _letterbox(zp, H, H)
    combo = np.hstack([left, zp_fixed])

    strip = np.zeros((60, combo.shape[1], 3), np.uint8)
    t1 = ("WRAPS smoothed: %d   raw: %d   lines: %d/%d (med/max)   topo: %d   pitch %.1f px"
          % (smoothed, stats["consensus"],
             stats["median_lines"], stats["max_lines"],
             stats["wraps_topo"], stats["pitch_px"]))
    t2 = ("v2 (top-band line counter)  |  yellow box = top-band ROI on "
          "the hook cross-bar")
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
                   "band_y0": 0, "band_y1": 0, "peak_columns": []}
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
    stats = count_wraps_v2(mask)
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
    print("\n=== v2 single-image: %s" % os.path.basename(in_path))
    if th_box is None:
        print("  ! YOLO did not find a T-hook; result is 0.")
    print("  wraps           : %d" % stats["consensus"])
    print("  lines (med/max) : %d / %d  (max wins)" % (
        stats["median_lines"], stats["max_lines"]))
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
                        "pitch_px", "thook_box"])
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
    ap.add_argument("input", nargs="?",
                    help="rgb video OR a still image (.png/.jpg/...)")
    ap.add_argument("--config", default=DEFAULT_CFG)
    ap.add_argument("--zoom",   type=float, default=4.0)
    ap.add_argument("--out",    default=None)
    ap.add_argument("--csv",    default=None)
    args = ap.parse_args()

    # fall back to v1 config if the v2 one is not on disk
    if not os.path.exists(args.config):
        v1 = os.path.join(_HERE, "analyzer_config.json")
        if os.path.exists(v1):
            args.config = v1
            print("note: v2 config not found, using v1:", v1)

    lib = _ensure_export_lib()
    pipe = lib.load_pipeline(args.config)
    with open(args.config) as f:
        cfg = json.load(f)
    print("v2 loaded; config:", args.config)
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
        if not vids: print("no videos found"); return
        out_dir = os.path.join(_HERE, "outputs_v2")
        os.makedirs(out_dir, exist_ok=True)
        print("processing %d video(s) -> %s" % (len(vids), out_dir))
        for v in vids:
            nm = os.path.basename(os.path.dirname(v))
            out = args.out or os.path.join(out_dir, f"{nm}_wrap_v2.mp4")
            csv_path = args.csv or os.path.join(out_dir, f"{nm}_wrap_v2.csv")
            process_video(v, pipe, finder, cfg, args.zoom, out, csv_path)
        return

    ext = os.path.splitext(args.input)[1].lower()
    if ext in IMG_EXTS:
        out = args.out or (os.path.splitext(args.input)[0]
                           + "_wrap_v2.png")
        process_image(args.input, pipe, finder, cfg, args.zoom, out)
    else:
        out = args.out or os.path.join(
            os.path.dirname(args.input), "rgb_cable_wrap_v2.mp4")
        csv_path = args.csv or os.path.join(
            os.path.dirname(args.input), "rgb_cable_wrap_v2.csv")
        process_video(args.input, pipe, finder, cfg, args.zoom,
                      out, csv_path)


if __name__ == "__main__":
    main()
