"""Quick test: does Depth-Anything-V2 (https://github.com/DepthAnything/
Depth-Anything-V2) recover usable depth on our T-hook clip?

Runs the Small (ViT-S) checkpoint on a few frames of 20260427_152214/rgb.mp4
and saves, for each frame, an RGB | colourised-depth side-by-side, plus the
raw depth as .npy. Prints stats so we can judge whether the depth is
meaningful (varies with scene geometry) — and therefore whether it's worth
using as a point cloud instead of colour.

Run (conda env: intern_muroranIT_py312):
  cd .../2026_06_01/depth_anything_test
  python test_depth.py
"""
import os
import sys

import cv2
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "repo"))
from depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402

# intern_program root (walk up)
_INTERN = _HERE
while (os.path.basename(_INTERN) != "intern_program"
       and os.path.dirname(_INTERN) != _INTERN):
    _INTERN = os.path.dirname(_INTERN)
VID = os.path.join(_INTERN, "videos", "realsense", "recordings",
                   "20260427_152214", "rgb.mp4")
CKPT = os.path.join(_HERE, "checkpoints", "depth_anything_v2_vits.pth")
OUT = os.path.join(_HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

CFG = {"encoder": "vits", "features": 64,
       "out_channels": [48, 96, 192, 384]}


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "| ckpt:", os.path.basename(CKPT))
    model = DepthAnythingV2(**CFG)
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model = model.to(dev).eval()

    cap = cv2.VideoCapture(VID)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    for t in (5.0, 20.0, 31.0, 37.0, 50.0):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, fr = cap.read()
        if not ok:
            print("  no frame at", t); continue
        with torch.no_grad():
            depth = model.infer_image(fr)        # HxW float; larger = nearer
        d = depth.astype(np.float32)
        dn = (d - d.min()) / (d.max() - d.min() + 1e-6)
        dvis = cv2.applyColorMap((dn * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        combo = np.hstack([fr, dvis])
        cv2.imwrite(os.path.join(OUT, f"depth_t{t:05.1f}s.png"), combo)
        np.save(os.path.join(OUT, f"depth_t{t:05.1f}s.npy"), d)
        print(f"  t={t:5.1f}s  depth min/mean/max = "
              f"{d.min():.2f}/{d.mean():.2f}/{d.max():.2f}  "
              f"std={d.std():.2f}  shape={d.shape}")
    cap.release()
    print("saved RGB|depth pairs to", OUT)


if __name__ == "__main__":
    main()
