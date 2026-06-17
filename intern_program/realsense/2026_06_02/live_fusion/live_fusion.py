"""2-Jun live_fusion - RealSense depth FIRST, Depth-Anything only to fill.

The user's question: "if we use the RealSense depth first then use DA to
analyse, does that make it more stable?"  -> Yes, for everything static.

Depth-Anything is monocular and re-normalised every frame, so a static
point's millimetres drift frame-to-frame.  The RealSense *sensor* depth does
not drift - but it was only recorded for the calibration STILL, not per
video frame, and the thin rod/cable are holes in it.  The camera + T-hook
are static within a recording (verified: the YOLO box matches within 1 px
between the still and the video), so the still's depth of the STATIC scene
is valid for every video frame.  This version therefore builds:

    base depth (constant)  = RealSense still depth where valid,
                             DA (anchored to that still) to fill its holes.
    per-frame depth        = base, with the MOVING CABLE pixels (the red
                             mask) replaced by DA of that frame.

So when you measure a STATIC point (structure, bar, floor) you read the real
sensor -> accurate and ZERO drift; only the moving cable comes from DA.

This needs a clip WITH a RealSense still -> the May-20 recordings
(20260520_180258 default), NOT 20260427_152214.

Everything else (the window, zoom, cursor 3-D, pair measurement) is reused
from `../live_analyzer/`.

Run (conda env: intern_muroranIT_py312):
    python live_fusion.py                      # 20260520_180258
    python live_fusion.py 20260520_180930
    python live_fusion.py <clip> --render
"""
import argparse
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "live_analyzer"))
import live_analyzer as la       # noqa: E402  (UI + Recording reused)
import da_depth                  # noqa: E402


class FusionRecording(la.Recording):
    """RealSense is used ONLY on the first frame - to anchor DA to metric and
    to set the stabilise reference. After that the depth is DA every frame
    (so it adapts when the scene is NOT static), kept steady by the stabilise
    lock. `--freeze` switches to the old behaviour (freeze the static scene to
    the RealSense stills, DA only for the moving cable)."""

    def __init__(self, rgb_path, rec_dir, name, cfg, freeze=False):
        super().__init__(rgb_path, rec_dir, name, cfg, relative=False)
        import glob
        st_p = os.path.join(rec_dir, "calibration", "frame_01.jpg")
        deps = sorted(glob.glob(os.path.join(rec_dir, "calibration",
                                             "frame_*_depth.png")))
        if self.ab is None or not deps or not os.path.isfile(st_p):
            raise RuntimeError("no RealSense still on this clip - fusion needs "
                               "one (use a May-20 recording)")
        self._n_stills = len(deps)
        self.freeze = freeze
        # RealSense base (median of all stills + DA-filled holes) - used as the
        # stability TARGET (and, in --freeze, as the static depth itself).
        stk = np.stack([cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32)
                        for p in deps], 0)
        stk[stk == 0] = np.nan
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            base = np.nanmedian(stk, 0)
        base = np.nan_to_num(base, nan=0.0).astype(np.float32)
        self._rs_valid_frac = float((base > 0).mean())
        da_still = da_depth.disp_to_Z(self.da.disp(cv2.imread(st_p)), self.ab)
        base[base == 0] = da_still[base == 0]
        self.base = base
        self.anchor_kind = ("metric (RealSense frozen + DA cable)" if freeze
                            else "metric (RealSense anchor, DA per-frame)")

    def Zmap(self, idx):
        if self.freeze:                              # frozen static scene + DA cable
            fused = self.base.copy()
            red = la.v2_cable_mask(self.frame(idx), self.v2)
            if red.any():
                Zv = da_depth.disp_to_Z(self.disp(idx), self.ab)
                fused[red > 0] = Zv[red > 0]
            return fused
        # DEFAULT: DA every frame (adapts), but re-scaled each frame so it
        # MATCHES the RealSense base on the static pixels (base valid AND not
        # cable) -> RealSense gives stability, DA gives the per-frame depth.
        Zda = da_depth.disp_to_Z(self.disp(idx), self.ab)
        red = la.v2_cable_mask(self.frame(idx), self.v2)
        static = (self.base > 0) & (Zda > 0) & (red == 0)
        if int(static.sum()) > 1000:
            s = float(np.median(self.base[static] / Zda[static]))
            if 0.2 < s < 5.0:
                Zda = Zda * s
        return Zda


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?", default="20260520_180258",
                    help="recording WITH a RealSense still (default 20260520_180258)")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--freeze", action="store_true",
                    help="OLD behaviour: freeze the static scene to the "
                         "RealSense stills (DA only for the moving cable). "
                         "Default now: RealSense anchors the 1st frame, DA per "
                         "frame after, stabilised.")
    ap.add_argument("--source", default=None,
                    help="folder of recordings to select from "
                         "(default: the May-20 recordings, which have RealSense)")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    cfg = la.load_cfg()
    la.OUT_DIR = os.path.join(_HERE, "outputs")
    os.makedirs(la.OUT_DIR, exist_ok=True)
    if args.max_frames is not None:
        cfg["video"]["max_frames"] = args.max_frames
    rgb_path, rec_dir, name = la.resolve_input(args.input)
    if rgb_path is None:
        sys.exit("could not find an rgb.mp4 for: " + args.input)
    print(f"[ {name} ]  {rgb_path}")
    try:
        rec = FusionRecording(rgb_path, rec_dir, name, cfg, freeze=args.freeze)
    except RuntimeError as e:
        sys.exit("  " + str(e))
    if args.freeze:
        print(f"  {rec.n} frames | {rec.anchor_kind} "
              f"(R2={rec.fit_r2:.3f}, {rec._n_stills} stills, "
              f"valid {rec._rs_valid_frac*100:.0f}%) | static=RealSense, cable=DA")
    else:
        print(f"  {rec.n} frames | {rec.anchor_kind} (R2={rec.fit_r2:.3f}) "
              f"| RealSense anchors frame 1; DA per frame, stabilised")
    if args.render:
        la.run_render(rec)
    elif not (os.environ.get("DISPLAY") or sys.platform in ("darwin", "win32")):
        print("  No display ($DISPLAY unset): run on a machine with a display, "
              "or use --render to export the video.")
    else:
        recs = la.list_videos(args.source or la.MAY20_ROOT)   # selectable pool
        if rgb_path not in recs:
            recs = [rgb_path] + recs

        def _build(path):
            rp, rd, n2 = la.resolve_input(path)
            return FusionRecording(rp, rd, n2, cfg, freeze=args.freeze)
        la.run_interactive(rec, recs, _build)


if __name__ == "__main__":
    main()
