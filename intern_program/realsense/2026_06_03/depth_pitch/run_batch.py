"""Batch runner for 2-Jun depth_pitch (Depth-Anything + V2 pitch).

Runs depth_pitch_analyzer.py over every May-20 recording. 20260520_180258
is forced first (clean front view + red cable over the bar).

Usage (conda env: intern_muroranIT_py312):
    python run_batch.py                # depth source from config (da)
    python run_batch.py --depth emitter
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
MAY20_ROOT = os.path.join(_INTERN, "videos", "realsense", "recordings",
                          "2026_05_20", "recordings")
ANALYZER = os.path.join(_HERE, "depth_pitch_analyzer.py")
DEFAULT_FIRST = "20260520_180258"


def main():
    extra = sys.argv[1:]
    names = []
    if os.path.isdir(os.path.join(MAY20_ROOT, DEFAULT_FIRST)):
        names.append(DEFAULT_FIRST)
    for d in sorted(glob.glob(os.path.join(MAY20_ROOT, "*"))):
        n = os.path.basename(d)
        if os.path.isdir(d) and n not in names:
            names.append(n)
    print("=== depth_pitch (DA+V2) over %d recordings ===" % len(names))
    for n in names:
        print("\n[%s]" % n)
        subprocess.run([sys.executable, ANALYZER, n, *extra], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
