"""Batch runner for the 12-Jun v2 AUTOMATIC bar-pitch analyzer.

Runs auto_bar_pitch.py over every realsense rgb.mp4 (whole clip -> annotated
mp4 + csv + panels). 20260427_152214 is forced FIRST (reference wrap clip).

Usage (conda env: intern_muroranIT_py312):
  python run_batch.py
"""
import glob
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_INTERN = _HERE
while (os.path.basename(_INTERN) != "intern_program"
       and os.path.dirname(_INTERN) != _INTERN):
    _INTERN = os.path.dirname(_INTERN)
VID_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings")
ANALYZER = os.path.join(_HERE, "auto_bar_pitch.py")
DEFAULT_FIRST = "20260427_152214"


def main():
    names = []
    if os.path.isfile(os.path.join(VID_ROOT, DEFAULT_FIRST, "rgb.mp4")):
        names.append(DEFAULT_FIRST)
    for v in sorted(glob.glob(os.path.join(VID_ROOT, "*", "rgb.mp4"))):
        n = os.path.basename(os.path.dirname(v))
        if n not in names:
            names.append(n)
    print("=== auto_bar_pitch (v2) over %d clips ===" % len(names))
    for n in names:
        print("\n[%s]" % n)
        subprocess.run([sys.executable, ANALYZER, n], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
