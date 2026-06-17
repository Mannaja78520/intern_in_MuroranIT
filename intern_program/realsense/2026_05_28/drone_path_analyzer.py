"""Drone-path → expected wrap-count predictor.

The 19 May fly-code (`drone_team_fly_code/19May/*`) lays out the
helical wrap trajectory of both drones around the T-hook (centred at
the world origin (0, 0) in mm). For each recorded `Drone*_position`
file we:

  1. Parse positions  (x, y, z, dt) in metres.
  2. Subtract the T-hook origin (0, 0) — already the local frame.
  3. Inside the wrap segment (z below an estimated ceiling and a
     non-trivial xy radius) we unwrap the angle θ = atan2(y, x).
  4. Number of wraps expected = (θ_max − θ_min) / (2π).
  5. Plot (XY, XZ, θ-vs-step, wraps-vs-step) → PNG.

This gives an *independent* prediction of how many wraps the cable
should be making, separate from the vision analyzer. Comparing the
two surfaces the videos where the actual wrap differs from plan
(failed warp = vision says < 2, even though the path says 2).

Usage (conda env: intern_muroranIT_py312):
  python drone_path_analyzer.py                     # all 19May *.txt
  python drone_path_analyzer.py Drone1_position_2026_05_19_Test8.txt
"""
import argparse
import glob
import math
import os
import re

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
DRONE_DIR = "/home/mannaja/intern_in_MuroranIT/intern_program/drone_team_fly_code/19May"
OUT_DIR = os.path.join(_HERE, "outputs")

ROW_RX = re.compile(r"\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)")


def parse_positions(path):
    rows = []
    with open(path) as f:
        for line in f:
            m = ROW_RX.search(line)
            if not m: continue
            rows.append([float(m.group(i)) for i in (1, 2, 3, 4)])
    return np.array(rows, dtype=float) if rows else np.zeros((0, 4))


def estimate_wraps(traj_m, smooth_n=5):
    """Estimate the wrap segment + wrap count from the (x,y,z) path.

    The wrap helix in the May-19 fly-code is centred near (vx, 0, H+d_h)
    with axis along world X. During the wrap segment the drone moves
    slowly along X while (y, z) trace a tight circle. So:

      1. Smooth the path.
      2. Compute the YZ direction angle of the velocity vector.
      3. Cumulative |Δangle| gives the total turning of the path
         direction. The wrap segment is the contiguous region where
         turning accumulates fastest. wrap_count ≈ total turning / 2π.

    This is geometry-only (no thresholds tied to absolute coordinates)
    so it works whether the wrap is at z=0.165 m or anywhere else.
    """
    if len(traj_m) < 5:
        return dict(wraps_count=0.0, segment_start=0, segment_end=0,
                    theta=np.zeros(0), unwrapped=np.zeros(0))
    x, y, z = traj_m[:, 0], traj_m[:, 1], traj_m[:, 2]

    def smooth(a, n):
        if n <= 1: return a
        k = np.ones(n) / n
        return np.convolve(a, k, mode="same")

    xs = smooth(x, smooth_n); ys = smooth(y, smooth_n); zs = smooth(z, smooth_n)
    vy = np.diff(ys);  vz = np.diff(zs)
    psi = np.arctan2(vz, vy)              # heading in YZ plane (rad)
    # Unwrap heading then take cumulative |Δ| as the wrap accumulator.
    psi_u = np.unwrap(psi)
    dpsi = np.diff(psi_u)                  # per-step turning
    # locate the contiguous slice with the largest |sum of dpsi|
    csum = np.cumsum(dpsi)
    # find the indices producing max range — i.e. the segment with the
    # biggest net rotation (positive or negative).
    if len(csum) == 0:
        return dict(wraps_count=0.0, segment_start=0, segment_end=0,
                    theta=np.zeros(0), unwrapped=np.zeros(0))
    pad_csum = np.insert(csum, 0, 0.0)
    seg_a = int(np.argmin(pad_csum)); seg_b = int(np.argmax(pad_csum))
    if seg_a > seg_b: seg_a, seg_b = seg_b, seg_a
    net = abs(pad_csum[seg_b] - pad_csum[seg_a])
    wraps = float(net / (2 * math.pi))
    return dict(wraps_count=wraps, segment_start=seg_a, segment_end=seg_b,
                theta=psi, unwrapped=psi_u)


def plot_one(path, out_png, info):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("  matplotlib unavailable -> no plot:", e); return
    traj = parse_positions(path)
    name = os.path.basename(path)
    if len(traj) == 0:
        print("  empty traj:", name); return
    x, y, z = traj[:, 0], traj[:, 1], traj[:, 2]
    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    fig.suptitle("Drone path → wraps  %s  (T-hook @ 0,0)" % name)
    ax[0, 0].plot(x, y, lw=0.9)
    ax[0, 0].scatter([0], [0], c="red", marker="x", s=70, label="T-hook (0,0)")
    ax[0, 0].set_aspect("equal"); ax[0, 0].grid(True, alpha=0.3)
    ax[0, 0].set_xlabel("X [m]"); ax[0, 0].set_ylabel("Y [m]"); ax[0, 0].set_title("XY plane")
    ax[0, 0].legend(loc="upper right")

    ax[0, 1].plot(x, z, lw=0.9)
    ax[0, 1].grid(True, alpha=0.3)
    ax[0, 1].set_xlabel("X [m]"); ax[0, 1].set_ylabel("Z [m]"); ax[0, 1].set_title("XZ plane")

    ax[1, 0].plot(z, lw=0.9, label="Z [m]")
    ax[1, 0].axhspan(0.10, 0.30, alpha=0.15, color="orange",
                      label="assumed wrap band")
    ax[1, 0].grid(True, alpha=0.3); ax[1, 0].legend()
    ax[1, 0].set_xlabel("step"); ax[1, 0].set_ylabel("z [m]")
    ax[1, 0].set_title("Z over steps")

    if len(info["unwrapped"]):
        wraps_progress = (info["unwrapped"] - info["unwrapped"][0]) / (2 * math.pi)
        ax[1, 1].plot(wraps_progress, lw=1.0, color="tab:orange",
                       label="cumulative YZ heading / 2π")
        sa, sb = info["segment_start"], info["segment_end"]
        ax[1, 1].axvspan(sa, sb, color="green", alpha=0.15,
                          label="detected wrap segment [%d..%d]" % (sa, sb))
        ax[1, 1].axhline(info["wraps_count"], color="red", ls="--",
                          label="net wraps = %.2f" % info["wraps_count"])
        ax[1, 1].grid(True, alpha=0.3); ax[1, 1].legend(fontsize=8)
    ax[1, 1].set_title("Path direction cumulative turning (wraps proxy)")
    ax[1, 1].set_xlabel("step"); ax[1, 1].set_ylabel("wraps")

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(out_png, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?",
        help=".txt filename inside the 19May dir, or omit for all")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.input:
        candidates = [os.path.join(DRONE_DIR, args.input)
                       if not os.path.isabs(args.input) else args.input]
    else:
        candidates = sorted(glob.glob(os.path.join(DRONE_DIR,
            "Drone*_position_2026_05_19_*.txt")))

    summary = []
    for p in candidates:
        if not os.path.isfile(p):
            print("missing:", p); continue
        traj = parse_positions(p)
        info = estimate_wraps(traj)
        name = os.path.splitext(os.path.basename(p))[0]
        png = os.path.join(OUT_DIR, f"drone_path_{name}.png")
        plot_one(p, png, info)
        summary.append((name, info["wraps_count"], len(traj),
                         info["segment_start"], info["segment_end"]))
        print("%-50s  steps=%4d  wraps=%5.2f  band=[%d..%d]  ->  %s"
              % (name, len(traj), info["wraps_count"],
                 info["segment_start"], info["segment_end"],
                 os.path.basename(png)))

    if summary:
        sum_csv = os.path.join(OUT_DIR, "drone_path_summary.csv")
        with open(sum_csv, "w") as f:
            f.write("name,wraps_predicted,n_steps,band_start,band_end\n")
            for r in summary:
                f.write("%s,%.3f,%d,%d,%d\n" % r)
        print("summary ->", sum_csv)


if __name__ == "__main__":
    main()
