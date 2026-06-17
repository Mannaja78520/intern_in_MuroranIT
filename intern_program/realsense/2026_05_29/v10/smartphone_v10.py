"""Smartphone-clip analyser, V10 — now with the realsense YOLO model.

V9's smartphone analyser used a green-blob T-hook ROI because I
assumed the realsense `drone_t_hook.pt` model wouldn't generalise.
**That was wrong.** A 5-frame probe on `VID20260519170002.mp4` had
the T-hook detected in 5/5 frames (the drone class was 0/5, which
matches — drones in the smartphone view are tiny and not in the
training set perspective). So V10 uses the SAME pipeline as the
RealSense run, just adapted for a clip that has no `ir.mp4`.

What this gives the user:

  • A proper rotated front view per frame (YOLO → bar → rotate),
  • the V10 cable reconnect + skeleton + pitch,
  • the COLOUR yaw-90 side view,
  • the state machine with `success` and `failed_attempts`,
  • state-transition PNG snapshots.

…all on the wide-angle mission clip — no green-blob hack.

Usage (conda env: intern_muroranIT_py312):
    python smartphone_v10.py
    python smartphone_v10.py --video /path/to/some.mp4
    python smartphone_v10.py --device cpu
"""
import argparse
import json
import os
import sys
import time

import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from wrap_analyzer_v10 import (  # noqa: E402
    _load_lib, pick_device, HookFinder, MotionStack, WrapState, LowPass,
    analyze_frame, render_composite, YOLO_PATH, CFG_PATH, OUT_DIR)

DEFAULT_VIDEO = "/home/mannaja/intern_in_MuroranIT/intern_program/drone_team_fly_code/19May/VID20260519170002.mp4"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", default=DEFAULT_VIDEO)
    ap.add_argument("--config", default=CFG_PATH)
    ap.add_argument("--zoom", type=float, default=2.0,
                    help="smartphone frame is 1920×1080 — 2× zoom is enough")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if not os.path.isfile(args.video):
        sys.exit("no video: " + args.video)

    lib = _load_lib(); pipe = lib.load_pipeline(args.config)
    with open(args.config) as f: cfg = json.load(f)
    device = pick_device(args.device or cfg.get("compute", {}).get(
        "yolo_device", "auto"))
    print(f"smartphone V10  video={args.video}  device={device}  zoom={args.zoom}")

    finder = HookFinder(YOLO_PATH,
        max(0.01, cfg.get("params", {}).get("YOLO_Conf", 30) / 100.0),
        device=device)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_mp4 = os.path.join(OUT_DIR, "smartphone_v10.mp4")
    out_csv = os.path.join(OUT_DIR, "smartphone_v10.csv")
    states_dir = os.path.join(OUT_DIR, "smartphone_v10_states")
    os.makedirs(states_dir, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    import csv as _csv
    csv_f = open(out_csv, "w", newline=""); csv_w = _csv.writer(csv_f)
    csv_w.writerow(["frame", "time_s", "state", "wraps_smoothed",
                     "wraps_consensus", "success", "failed_attempts",
                     "red_area", "red_frac", "motion_area", "motion_frac",
                     "flow_mag", "cable_pitch_px", "n_wrap_clusters",
                     "bar_orientation", "thook_box"])
    lp = LowPass(); stack = MotionStack(); sm = WrapState(cfg)
    finder.reset()
    prev_state = None; transition_count = 0
    writer = None; fi = 0; t0 = time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        info = analyze_frame(fr, None, finder, pipe, cfg, args.zoom, stack,
                              "horizontal")
        smoothed = lp.push(info["metrics"]["wraps_consensus"])
        state, success, fails = sm.update(
            smoothed, info["metrics"]["motion_frac"],
            info["metrics"]["red_area"], info["th_box"] is not None)
        bar_or = (info.get("bar") or {}).get("orientation", "horizontal")
        panel = render_composite(fr, info, smoothed, state, success, fails,
                                  fi, fps, bar_or)
        if writer is None:
            ph, pw = panel.shape[:2]
            writer = cv2.VideoWriter(out_mp4,
                cv2.VideoWriter_fourcc(*"mp4v"), fps, (pw, ph), True)
        writer.write(panel)
        if state != prev_state:
            transition_count += 1
            png = f"{transition_count:03d}_t{fi/fps:07.2f}s_{prev_state or 'START'}__to__{state}.png"
            cv2.imwrite(os.path.join(states_dir, png), panel)
            prev_state = state
        m = info["metrics"]
        csv_w.writerow([fi, round(fi/fps, 3), state, smoothed,
            m["wraps_consensus"], int(success), fails,
            m["red_area"], round(m["red_frac"], 5),
            m["motion_area"], round(m["motion_frac"], 5),
            round(m["flow_mag"], 4),
            round(info.get("cable_pitch_px", 0.0), 2),
            len(info.get("wrap_clusters") or []), bar_or,
            ("%d,%d,%d,%d" % info["th_box"]) if info["th_box"] else ""])
        fi += 1
        if fi % 200 == 0:
            print(f"  {fi}/{n_total}  state={state}  succ={success} fails={fails}")
    cap.release()
    if writer: writer.release()
    csv_f.close()
    dt = time.time() - t0
    print(f"\nsmartphone_v10 done: {fi} fr / {dt:.1f}s = {fi/max(1e-3,dt):.1f} fps")
    print(f"  -> {out_mp4}")
    print(f"  -> {out_csv}")
    print(f"  -> {transition_count} state PNGs in {states_dir}")
    print(f"  success={sm.success}  failed_attempts={sm.failed_attempts}")


if __name__ == "__main__":
    main()
