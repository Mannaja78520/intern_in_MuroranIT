"""Depth-Anything-V2 backend + metric anchoring (2-Jun DA tools).

WHY THIS EXISTS
---------------
The RealSense *emitter* only recorded depth for the ten calibration stills
of each recording, and the thin silver bar / red cable are mostly depth
HOLES in it.  Depth-Anything-V2 (monocular) instead gives a dense depth on
*every* frame - including the cable - with no holes.

The catch: DA-V2 (vits) outputs a per-pixel DISPARITY-like value
(larger = nearer), affine-invariant in inverse-depth, NOT millimetres.  We
make it metric with a 2-parameter fit against the RealSense depth of one
calibration still:

        disp  ~=  a * (1 / Z_mm)  +  b          (fit a, b)
        Z_mm  =   a / (disp - b)

Measured on 20260520_180258 frame_01 this fit has R^2 = 0.984 and a median
error of ~24 mm over 0.65-3.6 m (at the bar: DA 828 mm vs RealSense 816 mm).
So ONE RealSense still anchors DA to metric, and from then on every video
frame gets dense metric depth.  (If a recording has no RealSense still you
can still pass an explicit (a, b), or use DA's relative depth as-is.)
"""
import glob
import os
import sys

import numpy as np

_CFG = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}


def _find_da():
    """Locate the depth_anything_test repo + vits checkpoint (lives in the
    1-Jun folder; shared by the 2-Jun tools)."""
    here = os.path.dirname(os.path.abspath(__file__))
    p = here
    while os.path.basename(p) != "realsense" and os.path.dirname(p) != p:
        p = os.path.dirname(p)
    for d in [os.path.join(p, "2026_06_01", "depth_anything_test"),
              *glob.glob(os.path.join(p, "*", "depth_anything_test"))]:
        repo = os.path.join(d, "repo")
        ckpt = os.path.join(d, "checkpoints", "depth_anything_v2_vits.pth")
        if os.path.isdir(repo) and os.path.isfile(ckpt):
            return repo, ckpt
    raise FileNotFoundError("depth_anything_test repo/checkpoint not found "
                            "under the realsense tree")


class DA:
    """Lazy-loaded Depth-Anything-V2 (vits). `disp(bgr)` -> HxW float32,
    larger = nearer."""

    def __init__(self):
        repo, ckpt = _find_da()
        if repo not in sys.path:
            sys.path.insert(0, repo)
        import torch
        from depth_anything_v2.dpt import DepthAnythingV2
        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = DepthAnythingV2(**_CFG)
        self.model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.model = self.model.to(self.device).eval()

    def disp(self, bgr):
        with self._torch.no_grad():
            return self.model.infer_image(bgr).astype(np.float32)


def fit_metric(disp, rs_depth, zmax_mm=4000):
    """Least-squares fit disp = a/Z + b against the RealSense depth (mm).
    Returns (a, b) or None if there is too little valid depth."""
    m = (rs_depth > 0) & (rs_depth < zmax_mm)
    if int(m.sum()) < 500:
        return None
    Z = rs_depth[m].astype(np.float64)
    D = disp[m].astype(np.float64)
    A = np.vstack([1.0 / Z, np.ones_like(Z)]).T
    (a, b), *_ = np.linalg.lstsq(A, D, rcond=None)
    return float(a), float(b)


def fit_quality(disp, rs_depth, ab, zmax_mm=4000):
    """Median |Z_hat - Z| (mm) and R^2 of the fit, for reporting."""
    a, b = ab
    m = (rs_depth > 0) & (rs_depth < zmax_mm)
    Z = rs_depth[m].astype(np.float64)
    D = disp[m].astype(np.float64)
    pred = a / Z + b
    r2 = 1.0 - ((D - pred) ** 2).sum() / (((D - D.mean()) ** 2).sum() + 1e-9)
    Zhat = a / (D - b)
    return float(np.median(np.abs(Zhat - Z))), float(r2)


def disp_to_Z(disp, ab, zmin_mm=150, zmax_mm=8000):
    """Convert a DA disparity map to a metric depth map (mm)."""
    a, b = ab
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = a / (disp - b)
    Z[~np.isfinite(Z)] = 0.0
    Z[Z < zmin_mm] = 0.0
    Z[Z > zmax_mm] = zmax_mm
    return Z.astype(np.float32)
