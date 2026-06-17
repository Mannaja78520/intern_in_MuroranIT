"""Edge-case tests — Vision Analyzer (2026-05-19).

Dedicated tests for the awkward configs the stress test does not hit:
  - an EMPTY pipeline (no steps at all)
  - a SINGLE-step pipeline
  - EVERY processing op used exactly once
  - all steps DISABLED (en = False)
  - each of the 5 RGB detection modes
  - tiny / 1x1 / odd-sized images
  - a branch with zero steps
  - all ops on RGB + IR + pre-morph + a branch at once

Each case must run without crashing and return a valid binary mask.
Unlike the stress test this keeps going after a failure and reports
every result, so one run shows the whole picture.

Run:  conda activate intern_muroranIT_py312
      python edge_cases.py
"""
import os
import sys
import json
import copy
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
# locate the folder holding vision_analyzer.py (walk up a few levels)
_PROG = HERE
for _ in range(5):
    if os.path.exists(os.path.join(_PROG, "vision_analyzer.py")):
        break
    _PROG = os.path.dirname(_PROG)
sys.path.insert(0, _PROG)
os.environ.setdefault("DISPLAY", ":1")

import tkinter as tk
import numpy as np
import cv2
from vision_analyzer import VideoAnalyzer
from config import ALL_PROC_OPS, RGB_DETECT_MODES

OKN = 0
FAILN = 0


def chk(name, cond):
    """Soft check — records the result but does NOT abort, so a
    single run reports every edge case."""
    global OKN, FAILN
    print(("PASS" if cond else "FAIL"), "-", name)
    if cond:
        OKN += 1
    else:
        FAILN += 1


def morph(op, en=True):
    return {"en": en, "op": op, "n": 1, "dir": "Both",
            "kx": 3, "ky": 3, "t": 120}


print("=" * 62)
print(" EDGE-CASE TESTS — 2026_05_19 Vision Analyzer")
print("=" * 62)

# ---- build the analyzer + export the library once --------------------
root = tk.Tk()
root.withdraw()
app = VideoAnalyzer(root)
root.update_idletasks()
base = app._collect_config()
base["flags"]["use_yolo"]      = False
base["flags"]["use_bgsub_rgb"] = False
base["flags"]["use_bgsub_ir"]  = False
_yolo_block = app._export_yolo_block(base)

lib_path = os.path.join(HERE, "_edge_lib.py")
with open(lib_path, "w", encoding="utf-8") as f:
    f.write(app._export_build_lib("_edge_lib.py"))
root.destroy()

spec = importlib.util.spec_from_file_location("_edge_lib", lib_path)
lib = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lib)
chk("exported library loads", hasattr(lib, "load_pipeline"))


def make_cfg(rgb=None, ir=None, pre_rgb=None, pre_ir=None,
             branches=None, mode=None):
    c = copy.deepcopy(base)
    c["rgb_pipeline"]     = rgb or []
    c["ir_pipeline"]      = ir or []
    c["rgb_pre_pipeline"] = pre_rgb or []
    c["ir_pre_pipeline"]  = pre_ir or []
    c["user_pipelines"]   = branches or []
    c["export_yolo"]      = _yolo_block
    if mode:
        c["strings"]["rgb_detect_mode"] = mode
    return c


def run_cfg(tag, c, img):
    """Load `c` through the exported library and run detect(`img`).
    Returns (mask_is_valid, masks_dict). Never raises — an exception
    is reported as a failed case."""
    p = os.path.join(HERE, "_edge_%s.json" % tag)
    try:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(c, f)
        masks = lib.load_pipeline(p).detect(img)
        m = masks.get("combined")
        valid = (m is not None and m.dtype == np.uint8 and m.ndim == 2)
        return valid, masks
    except Exception as e:
        print("      ! %s raised: %s" % (tag, e))
        return False, {}
    finally:
        if os.path.exists(p):
            os.remove(p)


# a small colour test image (dark field + red block)
img = np.full((120, 160, 3), 30, np.uint8)
cv2.rectangle(img, (40, 30), (110, 90), (40, 40, 210), -1)

# 1) empty pipeline -----------------------------------------------------
v, _ = run_cfg("empty", make_cfg(), img)
chk("empty pipeline (no steps anywhere) -> valid mask", v)

# 2) single step --------------------------------------------------------
v, _ = run_cfg("single", make_cfg(rgb=[morph("Dilate")]), img)
chk("single-step pipeline -> valid mask", v)

# 3) every op used once -------------------------------------------------
all_steps = [morph(op) for op in ALL_PROC_OPS]
v, _ = run_cfg("allops", make_cfg(rgb=all_steps), img)
chk("every op used once (%d ops) -> valid mask" % len(ALL_PROC_OPS), v)

# 4) all steps disabled -------------------------------------------------
v, _ = run_cfg("disabled",
                make_cfg(rgb=[morph("Dilate", en=False),
                              morph("Erode",  en=False)]), img)
chk("all-disabled steps -> valid mask", v)

# 5) each of the 5 detection modes -------------------------------------
for label in RGB_DETECT_MODES:
    v, _ = run_cfg("mode", make_cfg(rgb=[morph("Close")], mode=label), img)
    chk("detection mode '%s' -> valid mask" % label, v)

# 6) tiny / extreme image sizes ----------------------------------------
v, _ = run_cfg("tiny", make_cfg(rgb=[morph("Close")]),
                np.full((8, 8, 3), 50, np.uint8))
chk("tiny 8x8 image -> valid mask", v)

v, _ = run_cfg("onepx", make_cfg(rgb=[morph("Dilate")]),
                np.full((1, 1, 3), 200, np.uint8))
chk("1x1 image -> valid mask", v)

v, _ = run_cfg("odd", make_cfg(rgb=all_steps),
                np.full((137, 91, 3), 30, np.uint8))
chk("odd-size 91x137 image, every op -> valid mask", v)

# 7) a branch with zero steps ------------------------------------------
empty_branch = {"name": "empty_branch", "type": "rgb",
                "steps": [], "pre_steps": []}
v, masks = run_cfg("ebranch",
                    make_cfg(rgb=[morph("Close")],
                             branches=[empty_branch]), img)
chk("branch with 0 steps -> valid mask + branch view",
    v and "up_empty_branch" in masks)

# 8) everything at once -------------------------------------------------
v, _ = run_cfg("combo",
                make_cfg(rgb=all_steps, ir=all_steps,
                         pre_rgb=[morph("GaussBlur")],
                         pre_ir=[morph("MedianBlur")],
                         branches=[empty_branch]), img)
chk("every op on RGB + IR + pre-morph + branch -> valid mask", v)

if os.path.exists(lib_path):
    os.remove(lib_path)

print()
print("=" * 62)
if FAILN == 0:
    print(" ALL %d EDGE-CASE CHECKS PASSED" % OKN)
else:
    print(" %d PASSED, %d FAILED" % (OKN, FAILN))
print("=" * 62)
sys.exit(1 if FAILN else 0)
