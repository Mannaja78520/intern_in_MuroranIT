"""Depth-fusion T-hook analyser, V12.1 — single seamless image.

Rewrite of `depth_fusion_analyzer.py` to address the user's three
clear complaints (29 May night):

  1. **"Make it ONE seamless image, not 4 panels."**
     The new fusion image overlays RGB + IR + depth into a single
     coherent picture: RGB pixels are tinted by depth-class colour
     and brightness-modulated by IR (the IR adds the cable contrast
     that RGB misses in shadow). One image. Same size as the inputs.

  2. **"Use depth to detect the T-hook frame, not the workshop frame."**
     V12-rev1 picked the topmost thin Y-band of the point cloud,
     which on the May-20 rig is the long workshop bar (1.5–2 m).
     The actual T-hook target is shorter and at a specific
     depth ~baseline. V12.1 isolates the T-hook frame by:
       • thresholding depth to a tight slab around the
         distance_calibration.json baseline (±200 mm by default),
       • masking out the floor (large Y points) and ceiling,
       • clustering the remaining points by connected components on
         the depth mask,
       • picking the cluster whose centroid is closest to the image
         centre (the rig is centred in the calibration shots).
     Then PCA on that cluster's topmost Y-band → the T-hook bar
     (length, thickness, axis, yaw).

  3. **"Analyse as 2D of 2 planes using depth — front + side."**
     With real depth we don't need V11's synth. For the T-hook
     point cloud we project to:
       • Front plane (XY) at the median Z — what the camera sees
         after we've removed background.
       • Side plane (XZ) — a true top-down view of the rig.
       • Bonus: side plane (YZ) — a true side view of the rig
         showing the L-shape silhouette directly.

Output per May-20 recording (10 calibration stills):
  outputs/<NAME>_v12_fused.png        ← single seamless image
  outputs/<NAME>_v12_2plane.png        ← front (XY) + side (XZ)
                                         + L-side (YZ) projections
  outputs/<NAME>_v12.csv               ← per-frame bar measurements
  outputs/<NAME>_v12_summary.png       ← overview (kept from rev1)

Sensor-alignment note (live D435i, NOT these recordings):
  The recordings are already 640×480 RGB / 640×480 IR / 640×480
  depth (verified by probe). For LIVE D435i where defaults are
  RGB 640×480 / IR 848×480 / depth 848×480, the realtime path
  must call `rs.align(rs.stream.color)` to bring IR and depth
  into the RGB frame. `realtime_camera.py` in v10 streams at
  640×480 for all sensors, sidestepping the issue.

Usage (conda env: intern_muroranIT_py312):
  python depth_fusion_v2.py
  python depth_fusion_v2.py 20260520_175944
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

_HERE   = os.path.dirname(os.path.abspath(__file__))
_INTERN = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
MAY20_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings",
                            "2026_05_20", "recordings")
OUT_DIR    = os.path.join(_HERE, "outputs")

FX = 615.0; FY = 615.0; CX = 320.0; CY = 240.0


def load_calib(rec_dir):
    p = os.path.join(rec_dir, "calibration", "calibration.json")
    if not os.path.isfile(p): return None
    return json.load(open(p))


def baseline_m_of(rec_dir):
    p = os.path.join(rec_dir, "distance_calibration.json")
    if not os.path.isfile(p): return 1.0
    return float(json.load(open(p)).get("baseline_distance_meters", 1.0))


def load_frame(rec_dir, idx):
    rgb = cv2.imread(os.path.join(rec_dir, "calibration",
                                   f"frame_{idx:02d}.jpg"))
    depth = cv2.imread(os.path.join(rec_dir, "calibration",
                                     f"frame_{idx:02d}_depth.png"),
                        cv2.IMREAD_UNCHANGED)
    return rgb, depth


def first_ir_frame(rec_dir):
    cap = cv2.VideoCapture(os.path.join(rec_dir, "ir.mp4"))
    ok, ir = cap.read(); cap.release()
    if not ok: return None
    return cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY) if ir.ndim == 3 else ir


# ============================================================= seamless fusion
def fuse_rgb_ir_depth(rgb, ir, depth, baseline_mm):
    """Build ONE coherent picture from RGB + IR + depth.

    Recipe:
      • Start from RGB.
      • Brightness-modulate by IR: pixels that are bright in IR get
        a small brightness boost. IR sees the cable + bar
        reflectance more strongly than RGB in shadow.
      • Colour-tint by depth: pixels closer than the baseline are
        tinted slightly warmer; pixels farther are tinted slightly
        cooler. Tint is gentle so the underlying RGB stays readable.
      • Draw a fine depth-isoline grid (every 100 mm) so the user
        can see the 3-D structure superimposed.

    Result: a single seamless image, RGB-sized, that conveys all
    three modalities at once.
    """
    H, W = rgb.shape[:2]
    if ir is not None and ir.shape != (H, W):
        ir = cv2.resize(ir, (W, H), interpolation=cv2.INTER_LINEAR)
    if depth.shape != (H, W):
        depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
    out = rgb.astype(np.float32)
    # IR brightness boost: ir 0..255 → multiplier 1.0 .. 1.25
    if ir is not None:
        boost = 1.0 + 0.25 * (ir.astype(np.float32) / 255.0)
        out *= boost[..., None]
    # depth-tint: ±150mm around baseline → ±0 colour shift,
    # closer = +red, farther = +blue, smoothly
    d = depth.astype(np.float32)
    valid = d > 0
    rel = np.zeros_like(d); rel[valid] = (d[valid] - baseline_mm) / 500.0
    rel = np.clip(rel, -1.0, 1.0)
    # tint towards blue (B) when farther, red (R) when closer
    out[..., 0] += np.clip( rel * 35, -35, 35)        # B
    out[..., 2] += np.clip(-rel * 35, -35, 35)        # R
    out = np.clip(out, 0, 255).astype(np.uint8)
    # depth isolines every 100 mm
    iso = (depth // 100).astype(np.int32)
    iso_edges = (cv2.Laplacian(iso.astype(np.uint8), cv2.CV_8U) > 0)
    out[iso_edges] = (0.5 * out[iso_edges]
                       + 0.5 * np.array([255, 255, 255])).astype(np.uint8)
    return out


# ============================================================= T-hook frame isolation
def isolate_thook_frame(depth, baseline_mm, slab_mm=200,
                         min_blob_area=1500):
    """Pick the connected blob in a tight depth slab around the
    baseline distance that is closest to the image centre.

    Returns:
        mask    — 1/0 image of the T-hook frame
        bbox    — (x, y, w, h)
        meta    — dict with the depth-stats of the chosen blob
    """
    H, W = depth.shape
    near = (depth >= baseline_mm - slab_mm) & \
            (depth <= baseline_mm + slab_mm)
    # also drop tiny floor / ceiling rows
    floor_keep = np.zeros_like(near)
    floor_keep[int(H * 0.10):int(H * 0.95), :] = True
    near = near & floor_keep
    near_u = near.astype(np.uint8) * 255
    near_u = cv2.morphologyEx(near_u, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    near_u = cv2.morphologyEx(near_u, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lbl, st, cen = cv2.connectedComponentsWithStats(near_u, 8)
    if n <= 1: return None, None, None
    img_cx, img_cy = W * 0.5, H * 0.5
    best = None
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < min_blob_area: continue
        cx, cy = cen[i]
        # prefer blobs near image centre, with substantial coverage
        score = area - 2.0 * math.hypot(cx - img_cx, cy - img_cy)
        if best is None or score > best[0]:
            best = (score, i, area,
                     (int(st[i, cv2.CC_STAT_LEFT]),
                      int(st[i, cv2.CC_STAT_TOP]),
                      int(st[i, cv2.CC_STAT_WIDTH]),
                      int(st[i, cv2.CC_STAT_HEIGHT])))
    if best is None: return None, None, None
    idx = best[1]; bbox = best[3]
    mask = (lbl == idx).astype(np.uint8) * 255
    d_in = depth[mask > 0]
    meta = {"n_px": int(best[2]),
            "depth_mm_mean": float(d_in.mean()),
            "depth_mm_median": float(np.median(d_in)),
            "depth_mm_min": int(d_in.min()),
            "depth_mm_max": int(d_in.max())}
    return mask, bbox, meta


def pointcloud_from_mask(depth, mask):
    vs, us = np.where(mask > 0)
    zs = depth[vs, us].astype(np.float32)
    keep = zs > 0
    us = us[keep]; vs = vs[keep]; zs = zs[keep]
    Xs = (us - CX) * zs / FX
    Ys = (vs - CY) * zs / FY
    return np.stack([Xs, Ys, zs], axis=1), us, vs


def fit_bar_from_pointcloud(pts, band_mm=80.0):
    if len(pts) < 30: return None
    y = pts[:, 1]
    band = pts[y <= y.min() + band_mm]
    if len(band) < 30:
        for extra in (40.0, 80.0, 160.0):
            band = pts[y <= y.min() + band_mm + extra]
            if len(band) >= 30: break
    if len(band) < 30: return None
    c = band.mean(axis=0)
    M = np.cov(band.T)
    _, vecs = np.linalg.eigh(M)
    axis = vecs[:, -1]
    proj = (band - c) @ axis
    length = float(proj.max() - proj.min())
    t1 = (band - c) @ vecs[:, 0]; t2 = (band - c) @ vecs[:, 1]
    thickness = float(min(t1.max() - t1.min(), t2.max() - t2.min()))
    axis_xz = np.array([axis[0], 0.0, axis[2]])
    n = np.linalg.norm(axis_xz)
    yaw = math.degrees(math.atan2(axis_xz[2], axis_xz[0])) \
            if n > 1e-6 else float("nan")
    return dict(centre_mm=c.tolist(), axis=axis.tolist(),
                 length_mm=length, thickness_mm=thickness,
                 yaw_deg=yaw, n_points=int(len(band)))


# ============================================================= two-plane plot
def make_2plane_picture(rgb, pts, bar, save_to):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
    ax[0].set_title("Front view (RGB)  — T-shape")
    ax[0].axis("off")
    if len(pts):
        # XY projection (front plane from point cloud)
        ax[1].scatter(pts[:, 0], pts[:, 1], s=0.4, c="tab:blue", alpha=0.4)
        ax[1].invert_yaxis()  # image-style
        ax[1].set_title("Front plane (XY) — T-shape from depth")
        ax[1].set_xlabel("X mm"); ax[1].set_ylabel("Y mm")
        ax[1].set_aspect("equal", "datalim"); ax[1].grid(True, alpha=0.3)

        # YZ projection (side plane — L-shape, looking from the right)
        ax[2].scatter(pts[:, 2], pts[:, 1], s=0.4, c="tab:orange",
                       alpha=0.4)
        ax[2].invert_yaxis()
        ax[2].set_title("Side plane (YZ from depth) — L-shape silhouette")
        ax[2].set_xlabel("Z mm (depth)"); ax[2].set_ylabel("Y mm")
        ax[2].set_aspect("equal", "datalim"); ax[2].grid(True, alpha=0.3)
        if bar:
            c = bar["centre_mm"]; a = bar["axis"]; L = bar["length_mm"]/2
            # bar drawn on XY
            ax[1].plot([c[0] - a[0]*L, c[0] + a[0]*L],
                        [c[1] - a[1]*L, c[1] + a[1]*L],
                        "g-", lw=3, label=f"bar L={bar['length_mm']:.0f}mm")
            ax[1].legend(loc="upper right", fontsize=8)
            # bar on YZ
            ax[2].plot([c[2] - a[2]*L, c[2] + a[2]*L],
                        [c[1] - a[1]*L, c[1] + a[1]*L], "g-", lw=3)
    plt.tight_layout()
    plt.savefig(save_to, dpi=120); plt.close(fig)


# ============================================================= per-recording
def process(rec_dir):
    name = os.path.basename(rec_dir.rstrip("/"))
    print(f"\n[ {name} ]")
    calib = load_calib(rec_dir)
    if calib is None: print("  no calibration.json"); return
    baseline_m = baseline_m_of(rec_dir)
    baseline_mm = baseline_m * 1000.0
    print(f"  baseline {baseline_m:.3f} m  ({baseline_mm:.0f} mm)")

    csv_f = open(os.path.join(OUT_DIR, f"{name}_v12.csv"), "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["idx", "rgb_file", "frame_distance_m",
                     "blob_n_px", "blob_depth_median_mm",
                     "bbox_x", "bbox_y", "bbox_w", "bbox_h",
                     "bar_cx_mm", "bar_cy_mm", "bar_cz_mm",
                     "bar_length_mm", "bar_thickness_mm",
                     "bar_yaw_deg"])
    bars = []
    rep_idx = 5  # representative frame for the seamless fusion + 2-plane
    rep_rgb = rep_depth = rep_ir = rep_mask = rep_bbox = rep_pts = None
    rep_bar = None
    for meta in calib["frames"]:
        idx = int(meta["index"])
        rgb, depth = load_frame(rec_dir, idx)
        if rgb is None or depth is None: continue
        mask, bbox, blob = isolate_thook_frame(depth, baseline_mm)
        if mask is None:
            csv_w.writerow([idx, meta.get("rgb_file"),
                             meta.get("center_distance_meters")]
                            + [""] * 12)
            continue
        pts, _, _ = pointcloud_from_mask(depth, mask)
        bar = fit_bar_from_pointcloud(pts)
        bars.append(bar)
        if bar:
            c = bar["centre_mm"]
            csv_w.writerow([idx, meta.get("rgb_file"),
                             meta.get("center_distance_meters"),
                             blob["n_px"], blob["depth_mm_median"],
                             bbox[0], bbox[1], bbox[2], bbox[3],
                             round(c[0], 1), round(c[1], 1), round(c[2], 1),
                             round(bar["length_mm"], 1),
                             round(bar["thickness_mm"], 1),
                             round(bar["yaw_deg"], 2)])
        else:
            csv_w.writerow([idx, meta.get("rgb_file"),
                             meta.get("center_distance_meters"),
                             blob["n_px"], blob["depth_mm_median"],
                             bbox[0], bbox[1], bbox[2], bbox[3],
                             "", "", "", "", "", ""])
        if idx == rep_idx:
            rep_rgb = rgb; rep_depth = depth
            rep_mask = mask; rep_bbox = bbox; rep_pts = pts
            rep_bar = bar
    csv_f.close()

    # representative seamless fusion image
    if rep_rgb is not None:
        rep_ir = first_ir_frame(rec_dir)
        fused = fuse_rgb_ir_depth(rep_rgb, rep_ir, rep_depth, baseline_mm)
        # outline the isolated T-hook frame on the fused image
        cnt, _ = cv2.findContours(rep_mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(fused, cnt, -1, (0, 255, 0), 2)
        # draw the reconstructed bar
        if rep_bar:
            c = np.array(rep_bar["centre_mm"]); a = np.array(rep_bar["axis"])
            L = rep_bar["length_mm"] * 0.5
            p0 = c - a * L; p1 = c + a * L
            def proj(P):
                if P[2] <= 0: return None
                return (int(P[0] * FX / P[2] + CX),
                        int(P[1] * FY / P[2] + CY))
            u0 = proj(p0); u1 = proj(p1)
            if u0 and u1:
                cv2.line(fused, u0, u1, (0, 255, 255), 3)
                cv2.circle(fused, u0, 5, (255, 255, 0), 2)
                cv2.circle(fused, u1, 5, (255, 255, 0), 2)
        cv2.putText(fused,
            f"V12  fused RGB+IR+depth   baseline={baseline_m:.2f}m  "
            f"isolated frame=green   reconstructed bar=yellow",
            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3,
            cv2.LINE_AA)
        cv2.putText(fused,
            f"V12  fused RGB+IR+depth   baseline={baseline_m:.2f}m  "
            f"isolated frame=green   reconstructed bar=yellow",
            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            cv2.LINE_AA)
        out_fused = os.path.join(OUT_DIR, f"{name}_v12_fused.png")
        cv2.imwrite(out_fused, fused)
        print(f"  fused  -> {out_fused}")

        # 2-plane projection from depth
        out_2plane = os.path.join(OUT_DIR, f"{name}_v12_2plane.png")
        make_2plane_picture(rep_rgb, rep_pts, rep_bar, out_2plane)
        print(f"  2plane -> {out_2plane}")

    lens   = [b["length_mm"]    for b in bars if b]
    thicks = [b["thickness_mm"] for b in bars if b]
    yaws   = [b["yaw_deg"]      for b in bars if b and not math.isnan(b["yaw_deg"])]
    if lens:
        print(f"  bar length    : median {np.median(lens):.0f} mm  n={len(lens)}/10")
        print(f"  bar thickness : median {np.median(thicks):.0f} mm")
        print(f"  bar yaw       : median {np.median(yaws):.1f}°")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.input:
        path = os.path.join(MAY20_ROOT, args.input)
        if not os.path.isdir(path): sys.exit("not a folder: " + path)
        process(path); return
    recs = sorted(glob.glob(os.path.join(MAY20_ROOT, "*")))
    recs = [r for r in recs if os.path.isdir(r)]
    if not recs: sys.exit("no May-20 recordings")
    print(f"processing {len(recs)} May-20 recordings")
    for r in recs: process(r)


if __name__ == "__main__":
    main()
