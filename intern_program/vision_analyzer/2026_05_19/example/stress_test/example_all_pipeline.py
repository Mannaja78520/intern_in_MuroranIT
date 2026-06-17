"""Example - the full pipeline, all mask views

One of the worked examples for the exported Vision Analyzer pipeline.
Run:  python example_all_pipeline.py [photo.jpg]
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
    """Run the FULL exported pipeline and list every mask view it makes -
    rgb_mask, ir_mask, combined and every branch up_<name>. The whole
    pipeline, branches and Combine steps included."""
    src = sys.argv[1] if len(sys.argv) > 1 else None
    bgr = cv2.imread(src) if src and os.path.exists(src) else demo_rgb()
    ir  = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    pipe  = load_pipeline(os.path.join(CFG, "pipeline_main.json"))
    masks = pipe.detect(bgr, ir)
    print("the pipeline produced %d mask view(s):" % len(masks))
    for k in sorted(masks):
        m = masks[k]
        if hasattr(m, "ndim") and m.ndim == 2:
            print("  %-22s %dx%d  %d px"
                  % (k, m.shape[1], m.shape[0], int((m > 0).sum())))
    fm = pipe.final_mask(bgr, ir)
    cv2.imwrite("out_all_pipeline.png", fm)
    print("final mask: %d px -> out_all_pipeline.png" % int((fm > 0).sum()))


if __name__ == "__main__":
    main()
