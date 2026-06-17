"""Headless demo runner for the 11-Jun v1 manual bar-pitch tool.

Runs bar_pitch_manual.py over a few RGB clips in HEADLESS mode (auto-places a
demo bar with YOLO so there is always a screenshot + JSON, even with no
display). 20260427_152214 is forced FIRST (v2's reference warp clip).

The real use is interactive (you mark the points yourself):
    python bar_pitch_manual.py 20260427_152214 --interactive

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
ANALYZER = os.path.join(_HERE, "bar_pitch_manual.py")
DEFAULT_FIRST = "20260427_152214"
DEMO_FRAME = "120"


def main():
    names = []
    if os.path.isfile(os.path.join(VID_ROOT, DEFAULT_FIRST, "rgb.mp4")):
        names.append(DEFAULT_FIRST)
    for v in sorted(glob.glob(os.path.join(VID_ROOT, "*", "rgb.mp4"))):
        n = os.path.basename(os.path.dirname(v))
        if n not in names:
            names.append(n)
    print("=== bar_pitch_manual (headless demo) over %d clips ===" % len(names))
    for n in names:
        print("\n[%s]" % n)
        subprocess.run([sys.executable, ANALYZER, n, "--frame", DEMO_FRAME],
                       check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
