"""Batch runner for 28-May wrap-process analyzer.

Runs `wrap_process_analyzer.py` on every `rgb.mp4` found in
  intern_program/videos/realsense/recordings/*/rgb.mp4
plus the May-20 recordings, with `20260427_152214` ALWAYS first
(it is the reference successful-warp clip).

Also runs `drone_path_analyzer.py` so the wraps-predicted summary is
written alongside the videos for cross-reference.

Usage (conda env: intern_muroranIT_py312):
  python run_batch.py
"""
import glob
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_INTERN = os.path.dirname(os.path.dirname(_HERE))
VID_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings")
ANALYZER = os.path.join(_HERE, "wrap_process_analyzer.py")
DRONE   = os.path.join(_HERE, "drone_path_analyzer.py")

DEFAULT_FIRST = "20260427_152214"


def main():
    videos = []
    default_path = os.path.join(VID_ROOT, DEFAULT_FIRST, "rgb.mp4")
    if os.path.isfile(default_path): videos.append(default_path)
    for v in sorted(glob.glob(os.path.join(VID_ROOT, "*", "rgb.mp4"))):
        if v not in videos: videos.append(v)
    for v in sorted(glob.glob(os.path.join(_INTERN, "realsense",
                                            "2026_05_20", "recordings",
                                            "*", "rgb.mp4"))):
        if v not in videos: videos.append(v)
    if not videos:
        print("no rgb.mp4 videos found"); return 1

    print("=== drone-path prediction (19 May) ===")
    subprocess.run([sys.executable, DRONE], check=False)

    print("\n=== vision analyzer over %d videos ===" % len(videos))
    for v in videos:
        name = os.path.basename(os.path.dirname(v))
        print("\n[%s]" % name)
        subprocess.run([sys.executable, ANALYZER, v], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
