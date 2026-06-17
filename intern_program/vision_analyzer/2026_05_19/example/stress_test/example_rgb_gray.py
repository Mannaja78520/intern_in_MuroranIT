"""Example - RGB + grayscale input

One of the worked examples for the exported Vision Analyzer pipeline.
Run:  python example_rgb_gray.py [photo.jpg]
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
    """RGB + GRAY: the colour image AND its grayscale (as the IR side)."""
    src  = sys.argv[1] if len(sys.argv) > 1 else None
    bgr  = cv2.imread(src) if src and os.path.exists(src) else demo_rgb()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    pipe = load_pipeline(os.path.join(CFG, "pipeline_main.json"))
    masks = pipe.detect(bgr, gray)
    for k in ("rgb_mask", "ir_mask", "combined"):
        if k in masks:
            print("rgb+gray: %-9s %d px" % (k, int((masks[k] > 0).sum())))
    cv2.imwrite("out_rgb_gray.png", pipe.final_mask(bgr, gray))
    print("          saved out_rgb_gray.png")


if __name__ == "__main__":
    main()
