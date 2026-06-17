"""Example - RGB + IR input

One of the worked examples for the exported Vision Analyzer pipeline.
Run:  python example_both.py [photo.jpg] [ir.png]
"""
import os
import sys

import cv2
import numpy as np

# Find the exported library next to this file (or one folder up).
_HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (_HERE, os.path.dirname(_HERE)):
    if _d not in sys.path:
        sys.path.insert(0, _d)
from exported_pipeline_lib import load_pipeline

CFG = os.path.join(_HERE, "configs")     # exported pipeline configs


def demo_rgb():
    """A demo colour image (dark field + red / green / blue blocks),
    used when you do not pass an image / video / camera."""
    img = np.full((240, 360, 3), 15, np.uint8)
    cv2.rectangle(img, ( 30, 60), (110, 180), ( 45,  45, 205), -1)
    cv2.rectangle(img, (140, 60), (220, 180), ( 55, 190,  60), -1)
    cv2.rectangle(img, (250, 60), (330, 180), (205,  70,  45), -1)
    return img


def main():
    """BOTH inputs: a colour image AND an IR image together - the full
    dual pipeline, exactly as the analyzer runs it."""
    rgb_src = sys.argv[1] if len(sys.argv) > 1 else None
    ir_src  = sys.argv[2] if len(sys.argv) > 2 else None
    if rgb_src and os.path.exists(rgb_src):
        bgr = cv2.imread(rgb_src)
    else:
        bgr = demo_rgb()
    if ir_src and os.path.exists(ir_src):
        ir = cv2.imread(ir_src, cv2.IMREAD_GRAYSCALE)
    else:
        ir = np.full(bgr.shape[:2], 20, np.uint8)
        cv2.circle(ir, (ir.shape[1] // 2, ir.shape[0] // 2), 60, 235, -1)
    pipe  = load_pipeline(os.path.join(CFG, "pipeline_main.json"))
    masks = pipe.detect(bgr, ir)
    for k in ("rgb_mask", "ir_mask", "combined"):
        if k in masks:
            print("both: %-9s %d px" % (k, int((masks[k] > 0).sum())))
    cv2.imwrite("out_both.png", pipe.final_mask(bgr, ir))
    print("      saved out_both.png")


if __name__ == "__main__":
    main()
