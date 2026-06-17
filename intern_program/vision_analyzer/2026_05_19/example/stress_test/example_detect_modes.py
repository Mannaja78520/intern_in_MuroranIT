"""Example - the 5 RGB detection modes

One of the worked examples for the exported Vision Analyzer pipeline.
Run:  python example_detect_modes.py [photo.jpg]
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
    """The 5 RGB detection modes, run on one image. Each config differs
    only in its detection mode; reports how many pixels each one finds."""
    src = sys.argv[1] if len(sys.argv) > 1 else None
    img = cv2.imread(src) if src and os.path.exists(src) else demo_rgb()
    modes = [("HSV hue",       "pipeline_mode_hsv.json"),
             ("Brightness V",  "pipeline_mode_bright.json"),
             ("Achromatic",    "pipeline_mode_achroma.json"),
             ("LAB L/a*/b*",   "pipeline_mode_lab.json"),
             ("HSV hue + LAB", "pipeline_mode_hsvlab.json")]
    for label, name in modes:
        pipe = load_pipeline(os.path.join(CFG, name))
        mask = pipe.final_mask(img, key="rgb_mask")
        print("  %-15s %7d px" % (label, int((mask > 0).sum())))
        cv2.imwrite("out_mode_%s.png" % label.split()[0].lower(), mask)
    print("saved out_mode_*.png")


if __name__ == "__main__":
    main()
