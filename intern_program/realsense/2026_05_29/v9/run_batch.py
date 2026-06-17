"""Batch runner for 29-May V9 wrap-state analyzer + smartphone.

Runs:
  1. wrap_state_analyzer.py over every realsense rgb.mp4.
     20260427_152214 is forced FIRST (reference successful warp).
  2. smartphone_analyzer.py on
     drone_team_fly_code/19May/VID20260519170002.mp4 — the full
     mission view.

Usage (conda env: intern_muroranIT_py312):
  python run_batch.py
"""
import glob
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_INTERN = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
VID_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings")
V9       = os.path.join(_HERE, "wrap_state_analyzer.py")
PHONE    = os.path.join(_HERE, "smartphone_analyzer.py")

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
    print("=== wrap_state_analyzer V9 over %d videos ===" % len(videos))
    for v in videos:
        name = os.path.basename(os.path.dirname(v))
        print("\n[%s]" % name)
        subprocess.run([sys.executable, V9, v], check=False)

    print("\n=== smartphone full-mission analyzer ===")
    subprocess.run([sys.executable, PHONE], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
