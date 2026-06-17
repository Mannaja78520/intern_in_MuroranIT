"""Example - classify red / green / blue

One of the worked examples for the exported Vision Analyzer pipeline.
Run:  python example_color_classify.py [photo.jpg]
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
    """Classify RED / GREEN / BLUE. The analyzer is not limited to one
    colour - these three configs each pick a different hue. Reports
    WHICH pixels each one detects."""
    src = sys.argv[1] if len(sys.argv) > 1 else None
    img = cv2.imread(src) if src and os.path.exists(src) else demo_rgb()
    for colour in ("red", "green", "blue"):
        pipe = load_pipeline(os.path.join(CFG, "pipeline_%s.json" % colour))
        mask = pipe.final_mask(img, key="rgb_mask")
        ys, xs = np.where(mask > 0)
        if len(xs):
            print("  %-5s : %6d px  centre ~(%d,%d)"
                  % (colour, len(xs), int(xs.mean()), int(ys.mean())))
        else:
            print("  %-5s : nothing detected" % colour)
        cv2.imwrite("out_%s.png" % colour, mask)
    print("saved out_red.png / out_green.png / out_blue.png")


if __name__ == "__main__":
    main()
