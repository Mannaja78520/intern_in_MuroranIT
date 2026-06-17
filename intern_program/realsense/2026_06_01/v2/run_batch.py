"""Batch runner for the 1-Jun V9 front-view wrap-state analyzer.

Runs wrap_state_analyzer.py over every realsense rgb.mp4.
20260427_152214 is forced FIRST (reference warp clip).
(The smartphone analyzer was removed — we don't detect the phone clip
anymore.)

Usage (conda env: intern_muroranIT_py312):
  python run_batch.py
"""
import glob
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
# Walk up to the intern_program root (folder depth-independent).
_INTERN = _HERE
while (os.path.basename(_INTERN) != "intern_program"
       and os.path.dirname(_INTERN) != _INTERN):
    _INTERN = os.path.dirname(_INTERN)
VID_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings")
V9       = os.path.join(_HERE, "wrap_state_analyzer.py")

DEFAULT_FIRST = "20260427_152214"


def main():
    videos = []
    d = os.path.join(VID_ROOT, DEFAULT_FIRST, "rgb.mp4")
    if os.path.isfile(d): videos.append(d)
    for v in sorted(glob.glob(os.path.join(VID_ROOT, "*", "rgb.mp4"))):
        if v not in videos: videos.append(v)
    for v in sorted(glob.glob(os.path.join(_INTERN, "realsense",
                                            "2026_05_20", "recordings",
                                            "*", "rgb.mp4"))):
        if v not in videos: videos.append(v)
    print("=== wrap_state_analyzer (V9 front-view) over %d videos ==="
          % len(videos))
    for v in videos:
        name = os.path.basename(os.path.dirname(v))
        print("\n[%s]" % name)
        subprocess.run([sys.executable, V9, v], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
