"""Example - focus on a YOLO object

One of the worked examples for the exported Vision Analyzer pipeline.
Run:  python example_yolo_focus.py [photo.jpg]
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
    """Focus on a YOLO object: detect, box it, crop + zoom in.

    Uses the exported config's YOLO settings. Picks the highest-confidence
    object, draws all boxes, then crops the frame to that object and
    zooms in. Needs `pip install ultralytics` + the weights file."""
    src  = sys.argv[1] if len(sys.argv) > 1 else None
    img  = cv2.imread(src) if src and os.path.exists(src) else demo_rgb()
    pipe = load_pipeline(os.path.join(CFG, "pipeline_main.json"))
    yb   = pipe.config.get("export_yolo", {})
    if not yb.get("enabled"):
        print("yolo-focus: this export had YOLO OFF - tick 'Use YOLO' "
              "in the analyzer and re-export.")
        return
    try:
        pts = pipe.yolo_points(img)
    except Exception as e:
        print("yolo-focus: YOLO needs 'ultralytics' + weights -", e)
        return
    if not pts:
        print("yolo-focus: YOLO found nothing")
        return
    print("YOLO found %d object(s):" % len(pts))
    for p in pts:
        print("  %-18s conf %.2f  centre (%d,%d)"
              % (p["name"], p["conf"], p["x"], p["y"]))
    target = max(pts, key=lambda p: p["conf"])
    print("focusing on: %s (conf %.2f)" % (target["name"], target["conf"]))
    annotated = img.copy()
    for p in pts:
        hit = p is target
        col = (0, 255, 0) if hit else (150, 150, 150)
        x = p["x"] - p["w"] // 2
        y = p["y"] - p["h"] // 2
        cv2.rectangle(annotated, (x, y), (x + p["w"], y + p["h"]),
                      col, 3 if hit else 1)
    cv2.imwrite("out_yolo_focus_boxed.png", annotated)
    tx = max(0, target["x"] - target["w"] // 2)
    ty = max(0, target["y"] - target["h"] // 2)
    crop = img[ty:ty + target["h"], tx:tx + target["w"]]
    if crop.size:
        zoom = cv2.resize(crop, None, fx=4, fy=4,
                          interpolation=cv2.INTER_NEAREST)
        cv2.imwrite("out_yolo_focus_crop.png", zoom)
    print("saved out_yolo_focus_boxed.png + out_yolo_focus_crop.png")


if __name__ == "__main__":
    main()
