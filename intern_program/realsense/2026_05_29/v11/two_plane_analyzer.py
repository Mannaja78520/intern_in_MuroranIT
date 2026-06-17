"""Two-plane cable analyser, V11.

For every frame, produce TWO independent 2-D pictures:

  • **Front plane (XY)** — the cable as the camera sees it after we
    rotate the T-hook bar to horizontal. This is the V10 "front
    view": where the cable is in the image plane.
  • **Side plane (XZ)** — a synthetic side projection. Since the
    recordings have no depth stream, we synthesise the Z axis from
    where the cable is relative to the bar:
        - cable column ABOVE the bar → Z positive (toward drone)
        - cable column BELOW the bar → Z negative (toward floor)
        - cable column with cable both sides → wrap (Z crosses zero)
    The side plane therefore shows the cable's CROSS-SECTION along
    the bar's length. Wraps appear as vertical "S" or "loop" shapes
    crossing the bar axis.

V11 is the BEST a single RGB+IR camera can do for two-plane
analysis without depth. V12 (separate folder) replaces the Z-axis
synthesis with the recorded depth stream from May 20.

Outputs per video:
  outputs/<NAME>_v11.mp4              # side-by-side composite video
  outputs/<NAME>_v11_front_plane.mp4   # front plane only (XY)
  outputs/<NAME>_v11_side_plane.mp4    # side plane only (XZ synth)
  outputs/<NAME>_v11_planes/<frame>.png  # every-Nth frame, front + side
  outputs/<NAME>_v11.csv               # per-frame: pitch, wrap-cluster X, …

Usage (conda env: intern_muroranIT_py312):
  python two_plane_analyzer.py 20260427_152214
  python two_plane_analyzer.py /path/rgb.mp4 --every 30
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_V10  = os.path.join(os.path.dirname(_HERE), "v10")
sys.path.insert(0, _V10)

from wrap_analyzer_v10 import (  # noqa: E402
    _load_lib, pick_device, HookFinder, MotionStack, analyze_frame,
    YOLO_PATH)


_INTERN  = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
VID_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings")
OUT_DIR  = os.path.join(_HERE, "outputs")
CFG_PATH = os.path.join(_V10, "analyzer_config.json")


def make_front_plane(info):
    """Front plane (XY) = the V10 rotated front view, with the cable
    mask + wrap markers + skeleton overlaid."""
    if info.get("front_crop") is None:
        return None
    p = info["front_crop"].copy()
    red = info.get("front_mask_red"); recon = info.get("recon_mask")
    bar_y = info.get("bar_y_rot"); wraps = info.get("wraps")
    skel  = info.get("skeleton"); clusters = info.get("wrap_clusters") or []
    if red is not None and red.any():
        p[red > 0] = (0.45 * p[red > 0]
                       + 0.55 * np.array([0, 200, 200])).astype(np.uint8)
    if recon is not None:
        added = (recon > 0) & ((red is None) | (red == 0))
        if added.any():
            p[added] = (0.4 * p[added]
                         + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    if wraps is not None and wraps["filt_mask"].any():
        p[wraps["filt_mask"] > 0] = (
            0.20 * p[wraps["filt_mask"] > 0]
            + 0.80 * np.array([0, 255, 255])).astype(np.uint8)
    if bar_y is not None:
        cv2.line(p, (0, bar_y), (p.shape[1] - 1, bar_y), (0, 0, 255), 2)
    if skel is not None and skel.any():
        p[skel > 0] = (255, 0, 255)
    for cx in clusters:
        cv2.drawMarker(p, (int(cx), int(bar_y) if bar_y else 0),
                        (0, 255, 255), cv2.MARKER_TRIANGLE_DOWN, 18, 2)
    cv2.putText(p, "FRONT PLANE (XY)  -- camera view", (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(p, "FRONT PLANE (XY)  -- camera view", (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
    return p


def detect_vertical_post(rot_crop, bar_y, bar_h):
    """Find the vertical post of the T-hook in the rotated front view.

    The T-hook is a horizontal bar on top of a vertical post (green or
    aluminium stand). To draw the L-shape side view we need the post's
    X position. We look in the rows BELOW the bar (because the post
    descends below the bar) for the brightest vertical run of green
    / pale pixels."""
    H, W = rot_crop.shape[:2]
    bar_bot = min(H, bar_y + bar_h // 2)
    below = rot_crop[bar_bot:]
    if below.size == 0: return None
    hsv = cv2.cvtColor(below, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255))
    pale  = cv2.inRange(hsv, (0, 0, 110), (180, 60, 255))
    post  = cv2.bitwise_or(green, pale)
    post = cv2.morphologyEx(post, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9)))
    col_sum = (post > 0).sum(axis=0)
    if col_sum.max() < 30: return None
    # smooth column sum and pick the densest peak
    k = max(5, W // 40)
    col_smooth = np.convolve(col_sum.astype(np.float32),
                              np.ones(k) / k, mode="same")
    post_x = int(np.argmax(col_smooth))
    height_below = int(col_sum[max(0, post_x - 4):post_x + 5].max())
    return {"x": post_x,
            "h": height_below,
            "y_top": int(bar_bot),
            "y_bot": int(bar_bot + height_below)}


def make_side_plane(info, height=520):
    """L-shape side plane (V11.1).

    Per user request: front-view shows the T-shape; side-view should
    show the L-shape — i.e. the bar as the horizontal arm + the
    vertical post as the vertical arm of the L. Cable positions are
    overlaid so wraps are visible as red dots ON the bar's length.

    Layout:
      • Horizontal axis (X) = position along the bar.
      • Vertical axis (Y) = distance ABOVE the bar (drone side, top)
        / BELOW the bar (floor side, bottom).
      • The bar = thick horizontal white line at the centre row.
      • The post = thick vertical white line going DOWN from the bar
        at the detected post X. Bar + post = "L" (or "T" if the post
        sits inside the bar's length, depending on the recording).
      • Cable above the bar = red cloud.
      • Cable below the bar = orange cloud.
      • Wrap-cluster X positions = yellow diamond markers ON the bar.

    Output is a fixed-height image so it stacks nicely with the
    front plane.
    """
    bar = info.get("bar")
    if bar is None or info.get("recon_mask") is None:
        img = np.zeros((height, 800, 3), np.uint8)
        cv2.putText(img, "no bar — no side plane", (10, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)
        return img
    mask = info["recon_mask"]
    bar_y = info["bar_y_rot"]; bar_h = bar["bbox"][3]
    H, W = mask.shape
    bar_top = max(0, bar_y - bar_h // 2)
    bar_bot = min(H, bar_y + bar_h // 2)

    # per-X above/below distance to bar centre (we want raw distances,
    # capped, so the L-view fits a fixed canvas).
    above = mask[:bar_top]
    below = mask[bar_bot:]
    Z_above = np.zeros(W, np.float32); Z_below = np.zeros(W, np.float32)
    for x in range(W):
        ys = np.flatnonzero(above[:, x])
        if len(ys): Z_above[x] = float(bar_top - ys.min())  # MAX above
        ys2 = np.flatnonzero(below[:, x])
        if len(ys2): Z_below[x] = float(ys2.max())          # MAX below
    z_max = float(max(Z_above.max(), Z_below.max(), 50.0))
    mid = height // 2
    z_scale = (mid - 30) / z_max

    img = np.zeros((height, W, 3), np.uint8)
    # Build the L-shape itself:
    #   horizontal arm = bar — a thick white line at mid row
    bar_thickness = max(4, int(bar_h * z_scale * 0.6))
    cv2.rectangle(img, (0, mid - bar_thickness // 2),
                   (W - 1, mid + bar_thickness // 2),
                   (200, 200, 200), -1)
    cv2.rectangle(img, (0, mid - bar_thickness // 2),
                   (W - 1, mid + bar_thickness // 2),
                   (255, 255, 255), 1)

    # vertical arm = post — detect its X in the rotated front view
    post = detect_vertical_post(info.get("front_crop"), bar_y, bar_h) \
            if info.get("front_crop") is not None else None
    if post is not None:
        px = post["x"]
        post_h_scaled = min(mid - bar_thickness // 2,
                              int(post["h"] * z_scale))
        post_width = max(6, bar_thickness // 2)
        cv2.rectangle(img,
            (px - post_width // 2, mid + bar_thickness // 2),
            (px + post_width // 2,
              mid + bar_thickness // 2 + post_h_scaled),
            (200, 200, 200), -1)
        cv2.rectangle(img,
            (px - post_width // 2, mid + bar_thickness // 2),
            (px + post_width // 2,
              mid + bar_thickness // 2 + post_h_scaled),
            (255, 255, 255), 1)
        cv2.putText(img, "post", (px + post_width + 4,
                                     mid + bar_thickness),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    # Cable cloud above-bar (red toward drone)
    for x in range(W):
        za = int(round(Z_above[x] * z_scale))
        if za > 0:
            cv2.line(img, (x, mid - bar_thickness // 2 - 1),
                          (x, max(0, mid - bar_thickness // 2 - za)),
                     (0, 80, 255), 1)
    # Cable cloud below-bar (orange toward floor)
    for x in range(W):
        zb = int(round(Z_below[x] * z_scale))
        if zb > 0:
            cv2.line(img, (x, mid + bar_thickness // 2 + 1),
                          (x, min(height - 1,
                                  mid + bar_thickness // 2 + zb)),
                     (0, 200, 255), 1)
    # wrap cluster markers ON the bar
    for cx in info.get("wrap_clusters") or []:
        cv2.drawMarker(img, (int(cx), mid), (0, 255, 255),
                        cv2.MARKER_DIAMOND, 14, 2)

    cv2.putText(img,
        "SIDE PLANE (L-shape): horizontal=bar, vertical=post; "
        "cable above=red, below=orange, wraps=yellow diamonds",
        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4,
        cv2.LINE_AA)
    cv2.putText(img,
        "SIDE PLANE (L-shape): horizontal=bar, vertical=post; "
        "cable above=red, below=orange, wraps=yellow diamonds",
        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
        cv2.LINE_AA)
    return img


def compose_side_by_side(front, side):
    if front is None and side is None:
        return np.zeros((480, 800, 3), np.uint8)
    if front is None:
        return side
    if side is None:
        return front
    # Resize both to a common height
    h = max(front.shape[0], side.shape[0])
    def fit(img):
        s = h / img.shape[0]
        return cv2.resize(img, (max(1, int(img.shape[1] * s)), h),
                           interpolation=cv2.INTER_CUBIC)
    return np.hstack([fit(front), fit(side)])


def resolve_input(arg):
    if arg is None: return None
    if os.path.isfile(arg) and arg.endswith(".mp4"): return arg
    cand = os.path.join(VID_ROOT, arg, "rgb.mp4")
    if os.path.isfile(cand): return cand
    return arg


def process(in_path, finder, pipe, cfg, zoom, every):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened(): print("cannot open:", in_path); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    name = os.path.basename(os.path.dirname(in_path)) or \
            os.path.splitext(os.path.basename(in_path))[0]
    mp4 = os.path.join(OUT_DIR, f"{name}_v11.mp4")
    mp4_front = os.path.join(OUT_DIR, f"{name}_v11_front_plane.mp4")
    mp4_side  = os.path.join(OUT_DIR, f"{name}_v11_side_plane.mp4")
    png_dir = os.path.join(OUT_DIR, f"{name}_v11_planes")
    os.makedirs(png_dir, exist_ok=True)
    csv_f = open(os.path.join(OUT_DIR, f"{name}_v11.csv"), "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["frame", "time_s", "wraps_consensus", "n_wrap_clusters",
                     "cable_pitch_px", "wrap_cluster_x_list"])

    stack = MotionStack(); finder.reset()
    wr = wr_f = wr_s = None
    fi, t0 = 0, time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        info = analyze_frame(fr, None, finder, pipe, cfg, zoom, stack,
                              "horizontal")
        front = make_front_plane(info)
        side  = make_side_plane(info)
        combo = compose_side_by_side(front, side)
        # init writers on first valid frame
        def init(w, img):
            ph, pw = img.shape[:2]
            return cv2.VideoWriter(w, cv2.VideoWriter_fourcc(*"mp4v"),
                                    fps, (pw, ph), True)
        if wr is None:    wr    = init(mp4,       combo)
        if wr_f is None and front is not None: wr_f = init(mp4_front, front)
        if wr_s is None and side  is not None: wr_s = init(mp4_side,  side)
        if wr is not None:    wr.write(combo)
        if wr_f is not None and front is not None: wr_f.write(front)
        if wr_s is not None and side  is not None: wr_s.write(side)

        if every > 0 and fi % every == 0 and front is not None:
            cv2.imwrite(os.path.join(png_dir,
                f"front_{fi:05d}.png"), front)
            if side is not None:
                cv2.imwrite(os.path.join(png_dir,
                    f"side_{fi:05d}.png"), side)
            cv2.imwrite(os.path.join(png_dir,
                f"combo_{fi:05d}.png"), combo)

        wraps = info.get("wraps") or {}
        clusters = info.get("wrap_clusters") or []
        csv_w.writerow([fi, round(fi / fps, 3),
            wraps.get("consensus", 0),
            len(clusters),
            round(info.get("cable_pitch_px", 0.0), 2),
            ";".join(str(int(c)) for c in clusters)])
        fi += 1
        if fi % 200 == 0:
            print(f"  {fi}/{n}")
    cap.release()
    for w in (wr, wr_f, wr_s):
        if w is not None: w.release()
    csv_f.close()
    dt = time.time() - t0
    print(f"V11 done: {fi} fr / {dt:.1f}s = {fi/max(1e-3,dt):.1f} fps")
    print(f"  combo   -> {mp4}")
    print(f"  front   -> {mp4_front}")
    print(f"  side    -> {mp4_side}")
    print(f"  per-frame PNGs every {every} -> {png_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?", default="20260427_152214")
    ap.add_argument("--config", default=CFG_PATH)
    ap.add_argument("--zoom", type=float, default=4.0)
    ap.add_argument("--every", type=int, default=120,
                    help="save PNGs every N frames (0 = disable)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    lib = _load_lib(); pipe = lib.load_pipeline(args.config)
    with open(args.config) as f: cfg = json.load(f)
    device = pick_device(args.device or cfg.get("compute", {}).get(
        "yolo_device", "auto"))
    finder = HookFinder(YOLO_PATH,
        max(0.01, cfg.get("params", {}).get("YOLO_Conf", 30) / 100.0),
        device=device)
    path = resolve_input(args.input)
    if not os.path.isfile(path): sys.exit("cannot find: " + args.input)
    process(path, finder, pipe, cfg, args.zoom, args.every)


if __name__ == "__main__":
    main()
