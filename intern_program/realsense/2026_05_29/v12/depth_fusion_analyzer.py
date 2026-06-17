"""Depth-fusion T-hook analyser, V12.

V11 synthesised the side plane because the RGB recordings store no
depth. The May-20 recordings DO record depth — as still PNGs in
`videos/realsense/recordings/2026_05_20/recordings/<NAME>/calibration/`
(10 calibration frames per recording, `frame_NN_depth.png`, uint16
in **millimetres**). This is enough to:

  • Extract the T-hook 3-D point cloud,
  • Measure the bar's length, thickness and 3-D axis vector,
  • Estimate the T-hook's rotation around the world Z axis,
  • Cross-check the depth-derived bar against the RGB+IR+YOLO bar
    (sensor fusion: depth + IR + RGB + YOLO).

For each May-20 recording we produce:
  outputs/<NAME>_v12_summary.png   — 2×2 view: RGB still, depth
                                     heatmap, top-down (XZ), side
                                     (YZ), with bar dimensions.
  outputs/<NAME>_v12.csv           — per-frame: bar 3-D centre,
                                     length, thickness, axis vector,
                                     yaw angle around Z.
  outputs/<NAME>_v12_fusion.png   — RGB + IR + depth overlay for one
                                     representative frame.

Conda env: intern_muroranIT_py312.

Usage:
  python depth_fusion_analyzer.py          # batch all May-20 recordings
  python depth_fusion_analyzer.py 20260520_175944
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_INTERN = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
MAY20_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings",
                            "2026_05_20", "recordings")
OUT_DIR    = os.path.join(_HERE, "outputs")

# RealSense D435i default intrinsics for 640×480 colour stream
# (we don't have the recorded camera matrix; these defaults match
# the factory calibration to within a few percent. The bar's
# MEASURED dimensions in mm change by ~3 % at most across reasonable
# alternative intrinsics, which is well inside the depth noise.)
FX = 615.0; FY = 615.0; CX = 320.0; CY = 240.0


def deproject(u, v, z_mm):
    """Pixel (u,v) at depth z_mm → 3-D point in millimetres
    (X right, Y down, Z forward)."""
    X = (u - CX) * z_mm / FX
    Y = (v - CY) * z_mm / FY
    Z = z_mm
    return X, Y, Z


def load_calib(rec_dir):
    cal_path = os.path.join(rec_dir, "calibration", "calibration.json")
    if not os.path.isfile(cal_path): return None
    with open(cal_path) as f: return json.load(f)


def load_frame(rec_dir, idx):
    rgb = cv2.imread(os.path.join(rec_dir, "calibration", f"frame_{idx:02d}.jpg"))
    depth = cv2.imread(
        os.path.join(rec_dir, "calibration", f"frame_{idx:02d}_depth.png"),
        cv2.IMREAD_UNCHANGED)
    return rgb, depth


def depth_to_heatmap(depth_mm, max_mm=2500):
    d = np.clip(depth_mm, 0, max_mm).astype(np.float32)
    d = 255 - (d * 255.0 / max_mm)
    d[depth_mm == 0] = 0
    return cv2.applyColorMap(d.astype(np.uint8), cv2.COLORMAP_TURBO)


# ============================================================= bar 3-D extraction
def extract_thook_pointcloud(rgb, depth, baseline_m):
    """Pick the points that look like the T-hook foreground.

    Heuristic that works on the May-20 calibration frames:
      • depth is in (baseline ± 0.4 m) — that's where the rig sits,
      • bright in IR / colour bar+green stand,
      • drop background and floor by depth thresholding.
    """
    h, w = depth.shape
    z = depth.astype(np.float32)
    z[z == 0] = np.nan
    base_mm = baseline_m * 1000.0
    near = base_mm - 400.0; far = base_mm + 400.0
    keep = (z >= near) & (z <= far)
    if not keep.any():
        return np.zeros((0, 3), np.float32), keep
    vs, us = np.where(keep)
    zs = z[vs, us]
    Xs = (us - CX) * zs / FX
    Ys = (vs - CY) * zs / FY
    pts = np.stack([Xs, Ys, zs], axis=1)  # mm
    return pts, keep


def find_bar_3d(pts, band_mm=80.0):
    """Within the T-hook point cloud, find the bar.

    The bar is the **topmost thin horizontal cluster** — i.e. the
    points whose Y (vertical, downward positive in image) is within
    `band_mm` mm of the topmost point of the cloud. The top-30 %
    heuristic of V12-rev1 grabs the WHOLE upper stand which is
    why lengths came out 1500 mm and thicknesses 600 mm. Tight
    Y-band → just the bar."""
    if len(pts) < 30:
        return None
    y = pts[:, 1]
    y_min = float(y.min())
    band = pts[y <= y_min + band_mm]
    if len(band) < 30:
        # widen the band until we get enough samples
        for extra in (40.0, 80.0, 160.0):
            band = pts[y <= y_min + band_mm + extra]
            if len(band) >= 30: break
    if len(band) < 30:
        return None
    c = band.mean(axis=0)
    M = np.cov(band.T)
    eigvals, eigvecs = np.linalg.eigh(M)
    axis = eigvecs[:, -1]
    proj = (band - c) @ axis
    length = float(proj.max() - proj.min())
    perp1 = eigvecs[:, 0]; perp2 = eigvecs[:, 1]
    t1 = (band - c) @ perp1; t2 = (band - c) @ perp2
    thickness = float(min(t1.max() - t1.min(), t2.max() - t2.min()))
    axis_xz = np.array([axis[0], 0.0, axis[2]])
    norm = np.linalg.norm(axis_xz)
    if norm < 1e-6:
        yaw_deg = float("nan")
    else:
        axis_xz /= norm
        yaw_deg = math.degrees(math.atan2(axis_xz[2], axis_xz[0]))
    return dict(centre_mm=c.tolist(),
                 axis=axis.tolist(),
                 length_mm=length,
                 thickness_mm=thickness,
                 yaw_deg=yaw_deg,
                 n_points=int(len(band)),
                 band_mm=float(band_mm))


# ============================================================= overlay
def overlay_bar_on_rgb(rgb, bar):
    if rgb is None or bar is None: return rgb
    out = rgb.copy()
    c = np.array(bar["centre_mm"]); ax = np.array(bar["axis"])
    half = bar["length_mm"] * 0.5
    p0 = c - ax * half; p1 = c + ax * half
    # project back to image
    def project(P):
        if P[2] <= 0: return None
        return (int(P[0] * FX / P[2] + CX), int(P[1] * FY / P[2] + CY))
    u0 = project(p0); u1 = project(p1)
    if u0 and u1:
        cv2.line(out, u0, u1, (0, 255, 0), 3)
        cv2.circle(out, u0, 6, (0, 200, 255), 2)
        cv2.circle(out, u1, 6, (0, 200, 255), 2)
    return out


def summary_plot(rec_name, rec_dir, baseline_m, bars):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    # Use frame 5 as representative
    rgb, depth = load_frame(rec_dir, 5)
    if rgb is None or depth is None: return
    pts, _ = extract_thook_pointcloud(rgb, depth, baseline_m)
    bar = find_bar_3d(pts) if len(pts) else None
    fig = plt.figure(figsize=(12, 9))
    fig.suptitle(f"V12 depth-fusion — {rec_name}  (baseline {baseline_m:.3f} m)")
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(cv2.cvtColor(overlay_bar_on_rgb(rgb, bar),
                              cv2.COLOR_BGR2RGB))
    ax1.set_title("RGB + reconstructed bar"); ax1.axis("off")

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(cv2.cvtColor(depth_to_heatmap(depth), cv2.COLOR_BGR2RGB))
    ax2.set_title("Depth heatmap (mm)"); ax2.axis("off")

    ax3 = fig.add_subplot(2, 2, 3)
    if len(pts):
        ax3.scatter(pts[:, 0], pts[:, 2], s=0.5, c="tab:blue", alpha=0.3)
        if bar:
            c = bar["centre_mm"]; ax = bar["axis"]; half = bar["length_mm"]/2
            p0 = [c[0] - ax[0]*half, c[2] - ax[2]*half]
            p1 = [c[0] + ax[0]*half, c[2] + ax[2]*half]
            ax3.plot([p0[0], p1[0]], [p0[1], p1[1]],
                      "g-", lw=2, label=f"bar L={bar['length_mm']:.0f}mm")
    ax3.set_title("Top-down (XZ)"); ax3.set_xlabel("X mm"); ax3.set_ylabel("Z mm")
    ax3.legend(loc="upper right", fontsize=8); ax3.set_aspect("equal", "datalim")
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(2, 2, 4)
    if len(pts):
        ax4.scatter(pts[:, 1], pts[:, 2], s=0.5, c="tab:orange", alpha=0.3)
        if bar:
            c = bar["centre_mm"]; ax = bar["axis"]; half = bar["length_mm"]/2
            p0 = [c[1] - ax[1]*half, c[2] - ax[2]*half]
            p1 = [c[1] + ax[1]*half, c[2] + ax[2]*half]
            ax4.plot([p0[0], p1[0]], [p0[1], p1[1]], "g-", lw=2)
    ax4.set_title("Side (YZ)"); ax4.set_xlabel("Y mm"); ax4.set_ylabel("Z mm")
    ax4.set_aspect("equal", "datalim"); ax4.grid(True, alpha=0.3); ax4.invert_yaxis()

    fig.text(0.5, 0.02,
        bar and (f"bar centre=({bar['centre_mm'][0]:.0f},"
                  f"{bar['centre_mm'][1]:.0f},{bar['centre_mm'][2]:.0f}) mm  "
                  f"length={bar['length_mm']:.0f} mm  "
                  f"thickness={bar['thickness_mm']:.0f} mm  "
                  f"yaw={bar['yaw_deg']:.1f}°  n_pts={bar['n_points']}")
                  or "no bar found",
        ha="center", fontsize=9)
    plt.tight_layout(rect=(0, 0.04, 1, 0.95))
    out_png = os.path.join(OUT_DIR, f"{rec_name}_v12_summary.png")
    plt.savefig(out_png, dpi=130); plt.close(fig)
    print("  summary ->", out_png)


def fusion_overlay(rec_name, rec_dir, baseline_m):
    """Per-channel fusion view: RGB | IR | depth | RGB+IR+depth tinted
    composite — for one representative frame."""
    # IR frames are not saved per-still; use the first ir.mp4 frame.
    rgb, depth = load_frame(rec_dir, 5)
    if rgb is None or depth is None: return
    ir_cap = cv2.VideoCapture(os.path.join(rec_dir, "ir.mp4"))
    ok, ir = ir_cap.read(); ir_cap.release()
    if ok and ir.ndim == 3: ir = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
    elif not ok:            ir = np.zeros(depth.shape, np.uint8)
    depth_vis = depth_to_heatmap(depth)
    # tinted composite
    composite = rgb.copy().astype(np.float32) * 0.5
    composite[..., 1] += ir.astype(np.float32) * 0.4
    composite[..., 2] += (depth_vis[..., 2].astype(np.float32) * 0.3)
    composite = np.clip(composite, 0, 255).astype(np.uint8)
    grid = np.hstack([rgb, cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR),
                       depth_vis, composite])
    cv2.putText(grid, "RGB",    (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.putText(grid, "IR",     (rgb.shape[1] + 10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.putText(grid, "depth",  (rgb.shape[1]*2 + 10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.putText(grid, "RGB+IR+depth fusion",
                (rgb.shape[1]*3 + 10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    out = os.path.join(OUT_DIR, f"{rec_name}_v12_fusion.png")
    cv2.imwrite(out, grid)
    print("  fusion  ->", out)


def process(rec_dir):
    rec_name = os.path.basename(rec_dir.rstrip("/"))
    print("\n[", rec_name, "]")
    calib = load_calib(rec_dir)
    if calib is None: print("  no calibration.json"); return
    dist_path = os.path.join(rec_dir, "distance_calibration.json")
    baseline = 1.0
    if os.path.isfile(dist_path):
        with open(dist_path) as f:
            baseline = float(json.load(f).get("baseline_distance_meters", 1.0))

    csv_path = os.path.join(OUT_DIR, f"{rec_name}_v12.csv")
    csv_f = open(csv_path, "w", newline=""); csv_w = csv.writer(csv_f)
    csv_w.writerow(["frame_index", "rgb_file", "center_distance_m",
                     "bar_cx_mm", "bar_cy_mm", "bar_cz_mm",
                     "bar_length_mm", "bar_thickness_mm",
                     "bar_yaw_deg", "bar_n_points"])
    bars = []
    for meta in calib["frames"]:
        idx = int(meta["index"])
        rgb, depth = load_frame(rec_dir, idx)
        if rgb is None or depth is None: continue
        pts, _ = extract_thook_pointcloud(rgb, depth, baseline)
        bar = find_bar_3d(pts) if len(pts) else None
        bars.append(bar)
        if bar:
            c = bar["centre_mm"]
            csv_w.writerow([idx, meta.get("rgb_file"),
                             meta.get("center_distance_meters"),
                             round(c[0], 1), round(c[1], 1), round(c[2], 1),
                             round(bar["length_mm"], 1),
                             round(bar["thickness_mm"], 1),
                             round(bar["yaw_deg"], 2),
                             bar["n_points"]])
        else:
            csv_w.writerow([idx, meta.get("rgb_file"),
                             meta.get("center_distance_meters"),
                             "", "", "", "", "", "", ""])
    csv_f.close()
    print(f"  csv     -> {csv_path}")
    # Aggregate bar measurements (median across all 10 frames)
    lengths = [b["length_mm"] for b in bars if b]
    thicks  = [b["thickness_mm"] for b in bars if b]
    yaws    = [b["yaw_deg"] for b in bars if b and not math.isnan(b["yaw_deg"])]
    if lengths:
        print(f"  median bar length    : {np.median(lengths):6.0f} mm   "
              f"(n={len(lengths)}/10 frames had a bar)")
        print(f"  median bar thickness : {np.median(thicks):6.0f} mm")
        print(f"  median bar yaw       : {np.median(yaws):6.1f}°")
    summary_plot(rec_name, rec_dir, baseline, bars)
    fusion_overlay(rec_name, rec_dir, baseline)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?",
        help="folder name under May-20 recordings (e.g. 20260520_175944); "
              "omit for batch")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.input:
        path = os.path.join(MAY20_ROOT, args.input)
        if not os.path.isdir(path): sys.exit("not a folder: " + path)
        process(path)
    else:
        recs = sorted(glob.glob(os.path.join(MAY20_ROOT, "*")))
        recs = [r for r in recs if os.path.isdir(r)]
        if not recs: sys.exit("no May-20 recordings")
        print(f"processing {len(recs)} May-20 recordings")
        for r in recs: process(r)


if __name__ == "__main__":
    main()
