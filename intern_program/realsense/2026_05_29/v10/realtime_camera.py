"""Realtime wrap-analyzer over a live camera.

V10 was designed so the per-frame pipeline can run live. This script
opens one of:

    --source realsense        # pyrealsense2 D435i / D455 (RGB + IR + depth)
    --source webcam            # any cv2.VideoCapture(0) — RGB only
    --source <int>             # cv2.VideoCapture(<int>) — pick a device
    --source <path/rgb.mp4>    # a recorded file (sanity test)

…and runs `wrap_analyzer_v10.analyze_frame` over the live frames,
showing the V10 composite in a window. Press 'q' / ESC to quit, 's'
to save the current composite, 'i' to print the per-frame metrics.

Use this to verify that the analyzer can keep up with real-time
*before* wiring it into the drone control loop. On CPU you'll see
~10-15 fps for the 640×480 RealSense feed; on GPU (cuda for YOLO)
~25-30 fps is achievable.

Conda env: intern_muroranIT_py312.
"""
import argparse
import json
import os
import sys
import time

import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# Reuse everything from the file analyzer
from wrap_analyzer_v10 import (  # noqa: E402
    _load_lib, pick_device, HookFinder, MotionStack, WrapState, LowPass,
    analyze_frame, render_composite, ir_to_gray, YOLO_PATH, CFG_PATH)


class RealsenseSource:
    """Live pyrealsense2 capture — RGB + IR + (optional) depth."""
    def __init__(self):
        try:
            import pyrealsense2 as rs
        except Exception as e:
            raise SystemExit("pyrealsense2 missing: " + str(e))
        self.rs = rs
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)
        self.profile = self.pipeline.start(cfg)
        print("RealSense started (color + ir1)")

    def read(self):
        frames = self.pipeline.wait_for_frames(timeout_ms=2000)
        c = frames.get_color_frame()
        i = frames.get_infrared_frame(1)
        if not c: return False, None, None
        import numpy as np
        rgb = np.asanyarray(c.get_data())
        ir  = np.asanyarray(i.get_data()) if i else None
        return True, rgb, ir

    def release(self):
        self.pipeline.stop()


class WebcamSource:
    def __init__(self, idx=0):
        self.cap = cv2.VideoCapture(int(idx))
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open webcam {idx}")
        print(f"webcam {idx} opened "
              f"{int(self.cap.get(3))}x{int(self.cap.get(4))}")

    def read(self):
        ok, fr = self.cap.read()
        return ok, fr, None

    def release(self): self.cap.release()


class FileSource:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit("cannot open: " + path)
        ir_path = os.path.join(os.path.dirname(path), "ir.mp4")
        self.ir = cv2.VideoCapture(ir_path) if os.path.isfile(ir_path) else None
        print(f"file {path}  ir={'YES' if self.ir else 'NO'}")

    def read(self):
        ok, fr = self.cap.read()
        if not ok: return False, None, None
        ir = None
        if self.ir is not None:
            ok2, fi = self.ir.read()
            if ok2 and fi is not None: ir = ir_to_gray(fi)
        return True, fr, ir

    def release(self):
        self.cap.release()
        if self.ir is not None: self.ir.release()


def open_source(name):
    if name == "realsense": return RealsenseSource()
    if name == "webcam":    return WebcamSource(0)
    if name.isdigit():      return WebcamSource(int(name))
    if os.path.isfile(name): return FileSource(name)
    raise SystemExit(f"unknown source: {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", default="realsense",
        help="realsense | webcam | <device int> | <path/rgb.mp4>")
    ap.add_argument("--config", default=CFG_PATH)
    ap.add_argument("--zoom", type=float, default=4.0)
    ap.add_argument("--orientation",
                    choices=["auto", "horizontal", "vertical"],
                    default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-display", action="store_true",
                    help="run headless, just print state/fps")
    args = ap.parse_args()

    lib = _load_lib(); pipe = lib.load_pipeline(args.config)
    with open(args.config) as f: cfg = json.load(f)
    orient = args.orientation or cfg.get("camera_orientation", {}).get(
        "bar_orientation", "auto")
    device = pick_device(args.device or cfg.get("compute", {}).get(
        "yolo_device", "auto"))
    print(f"realtime  source={args.source}  device={device}  orient={orient}")

    finder = HookFinder(YOLO_PATH,
        max(0.01, cfg.get("params", {}).get("YOLO_Conf", 30) / 100.0),
        device=device)
    src = open_source(args.source)
    stack = MotionStack()
    sm = WrapState(cfg)
    lp = LowPass()
    fi = 0; t0 = time.time(); last_print = time.time()
    last_fps_n = 0; last_fps_t = t0
    if not args.no_display:
        cv2.namedWindow("V10 realtime", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("V10 realtime", 1600, 900)
    try:
        while True:
            ok, rgb, ir = src.read()
            if not ok: break
            info = analyze_frame(rgb, ir, finder, pipe, cfg, args.zoom,
                                  stack, orient)
            smoothed = lp.push(info["metrics"]["wraps_consensus"])
            state, success, fails = sm.update(
                smoothed, info["metrics"]["motion_frac"],
                info["metrics"]["red_area"], info["th_box"] is not None)
            bar_or = (info.get("bar") or {}).get("orientation", orient)
            panel = render_composite(rgb, info, smoothed, state, success,
                                      fails, fi, 30.0, bar_or)
            now = time.time()
            if now - last_fps_t > 0.5:
                fps_now = (fi - last_fps_n) / (now - last_fps_t)
                last_fps_t = now; last_fps_n = fi
                if now - last_print > 1.0:
                    print(f" fr={fi} state={state} succ={success} "
                          f"fails={fails} wraps={smoothed} {fps_now:.1f} fps")
                    last_print = now
            if not args.no_display:
                cv2.imshow("V10 realtime", panel)
                k = cv2.waitKey(1) & 0xFF
                if k in (27, ord('q')): break
                elif k == ord('s'):
                    name = f"snap_fr{fi:05d}.png"; cv2.imwrite(name, panel)
                    print("saved:", name)
                elif k == ord('i'):
                    print("metrics:", info["metrics"])
            fi += 1
    finally:
        src.release()
        if not args.no_display: cv2.destroyAllWindows()
    dt = time.time() - t0
    print(f"\ntotal {fi} frames in {dt:.1f}s = {fi/max(1e-3,dt):.1f} fps")


if __name__ == "__main__":
    main()
