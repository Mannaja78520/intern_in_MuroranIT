"""Example - run on camera / video / image (OpenCV-style)

One of the worked examples for the exported Vision Analyzer pipeline.
Run:  python example_run_anything.py [0 | clip.mp4 | photo.jpg]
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


_VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def grab(src):
    """Open ANY source the OpenCV way and yield BGR frames:
      no argument       -> a generated demo image (one frame)
      a number  0 / 1   -> a live camera
      a video clip.mp4  -> every frame of the video
      an image          -> that one image
    """
    if src is None:
        yield demo_rgb()
        return
    if src.isdigit():                              # live camera
        cap = cv2.VideoCapture(int(src))
        for _ in range(200):                       # ~200 frames, then stop
            ok, fr = cap.read()
            if not ok:
                break
            yield fr
        cap.release()
        return
    if os.path.splitext(src)[1].lower() in _VIDEO_EXT:
        cap = cv2.VideoCapture(src)                # video file
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            yield fr
        cap.release()
        return
    img = cv2.imread(src)                          # still image
    if img is None:
        print("could not read:", src)
        return
    yield img


def main():
    """Run the EXACT exported pipeline on a camera / video / image.

    This is the same pipeline you tuned in the analyzer - every RGB and
    IR step, every branch, every Combine - all baked into the config.
    final_mask() returns the SAME result the program shows."""
    src  = sys.argv[1] if len(sys.argv) > 1 else None
    ext  = os.path.splitext(src)[1].lower() if src else ""
    is_stream = bool(src) and (src.isdigit() or ext in _VIDEO_EXT)
    pipe = load_pipeline(os.path.join(CFG, "pipeline_main.json"))
    writer = None
    n = 0
    for frame in grab(src):
        over = pipe.mask_overlay(frame)            # mask painted on image
        n += 1
        if is_stream:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter("run_overlay.mp4",
                                         cv2.VideoWriter_fourcc(*"mp4v"),
                                         25.0, (w, h))
            writer.write(over)
        else:
            cv2.imwrite("run_mask.png", pipe.final_mask(frame))
            cv2.imwrite("run_overlay.png", over)
    if writer is not None:
        writer.release()
        print("run: processed %d frame(s) -> run_overlay.mp4" % n)
    else:
        print("run: processed %d frame(s) -> run_mask.png + "
              "run_overlay.png" % n)


if __name__ == "__main__":
    main()
