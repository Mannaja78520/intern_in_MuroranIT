"""build_examples.py — Vision Analyzer, 2026-05-19 example set.

Builds example/ ENTIRELY from the program's own export feature, then
runs every example plus the stress test and the edge-case test.

The whole example/ folder is produced by one call to the analyzer's
``_export_write_example_files`` — the same code path the GUI's
"Export -> Worked examples" option uses. So every example here is
something the user can export from the program itself.

  example/
    random_pipeline.py        standalone pipeline (full export)
    random_pipeline_lib.py    reusable library (load_pipeline)
    random_pipeline.png/.txt/_config.json/_README.md   other exports
    configs/                  pipeline_main.json + colour / mode variants
    example_1..7_*.py         stock examples (import the module)
    example_run_anything.py   camera / video / image, OpenCV-style
    example_rgb_only / rgb_gray / gray / ir / both   the 5 input modes
    example_color_classify.py     red / green / blue
    example_detect_modes.py       the 5 RGB detection modes
    example_yolo_focus.py         box a YOLO object + zoom in
    example_all_pipeline.py       every mask view (branches included)
    README.txt
    test_images/              test_rgb / gray / ir / yolo  (for the tests)
    outputs/                  where the examples write their results
    stress_test/              stress_test.py + edge_cases.py

Run:  conda activate intern_muroranIT_py312
      python build_examples.py
"""
import os
import sys
import json
import copy
import shutil
import random
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("DISPLAY", ":1")

import tkinter as tk
import numpy as np
import cv2
from vision_analyzer import VideoAnalyzer
import export_mixin

EX     = os.path.join(HERE, "example")
D_TEST = os.path.join(EX, "test_images")
D_OUT  = os.path.join(EX, "outputs")
D_STR  = os.path.join(EX, "stress_test")

shutil.rmtree(EX, ignore_errors=True)
for d in (EX, D_TEST, D_OUT, D_STR):
    os.makedirs(d)
# The test scripts live permanently next to this file so they survive
# deleting example/. Copy them into the freshly rebuilt stress_test/.
for _t in ("stress_test.py", "edge_cases.py"):
    shutil.copy(os.path.join(HERE, _t), os.path.join(D_STR, _t))
random.seed(19)

PASS = 0


def chk(name, cond):
    global PASS
    print(("PASS" if cond else "FAIL"), "-", name)
    if cond:
        PASS += 1
    else:
        raise SystemExit("FAILED: " + name)


# ----------------------------------------------------------------------
# 1) Synthetic test images — used by the stress / edge tests, and handy
#    to pass to the examples.
# ----------------------------------------------------------------------
def make_images():
    img = np.full((240, 360, 3), 15, np.uint8)                  # dark field
    cv2.rectangle(img, (30,  60), (110, 180), (45,  45, 205), -1)   # red
    cv2.rectangle(img, (140, 60), (220, 180), (55, 190,  60), -1)   # green
    cv2.rectangle(img, (250, 60), (330, 180), (205, 70,  45), -1)   # blue
    cv2.imwrite(os.path.join(D_TEST, "test_rgb.png"), img)
    cv2.imwrite(os.path.join(D_TEST, "test_gray.png"),
                cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    ir = np.full((240, 360), 20, np.uint8)
    cv2.circle(ir, (180, 120), 60, 235, -1)
    cv2.imwrite(os.path.join(D_TEST, "test_ir.png"), ir)
    # a real drone + T-hook frame so YOLO has something to detect
    shutil.copy(os.path.join(HERE, "test_yolo_image.png"),
                os.path.join(D_TEST, "test_yolo.png"))


make_images()
chk("test_images/ written (rgb / gray / ir / yolo)",
    len(os.listdir(D_TEST)) == 4)

# ----------------------------------------------------------------------
# 2) Headless analyzer + a random tuned pipeline to export.
# ----------------------------------------------------------------------
root = tk.Tk()
root.withdraw()
app = VideoAnalyzer(root)
root.update_idletasks()
base = app._collect_config()
chk("Vision Analyzer built headless", isinstance(base, dict))

MORPH = ["Close", "Open", "Dilate", "Erode", "Gradient",
         "GaussBlur", "MedianBlur"]


def morph(op):
    return {"en": True, "op": op, "n": 1, "dir": "Both",
            "kx": 3, "ky": 3, "t": 120}


# A random pipeline WITH a branch and YOLO on — so the export proves it
# carries branches + Combine + YOLO, not just the plain RGB/IR steps.
rcfg = copy.deepcopy(base)
rcfg["flags"]["use_yolo"]      = True
rcfg["flags"]["use_bgsub_rgb"] = False
rcfg["flags"]["use_bgsub_ir"]  = False
rcfg["rgb_pipeline"]     = [morph(random.choice(MORPH)) for _ in range(5)]
rcfg["ir_pipeline"]      = [morph(random.choice(MORPH)) for _ in range(4)]
rcfg["rgb_pre_pipeline"] = []
rcfg["ir_pre_pipeline"]  = []
rcfg["user_pipelines"]   = [{"name": "demo_branch", "type": "rgb",
                             "steps": [morph("Dilate"), morph("Close")],
                             "pre_steps": []}]
rcfg["export_yolo"]      = app._export_yolo_block(rcfg)
print("  random pipeline RGB ops:",
      [s["op"] for s in rcfg["rgb_pipeline"]],
      "+ 1 branch, YOLO on")

# ----------------------------------------------------------------------
# 3) EXPORT the whole example folder straight from the program.
# ----------------------------------------------------------------------
R = "random_pipeline"
n_ex = app._export_write_example_files(rcfg, R + ".py", EX)

# the remaining export artifacts (the GUI can write these too)
app._export_build_png(rcfg, os.path.join(EX, R + ".png"))
with open(os.path.join(EX, R + ".txt"), "w") as f:
    f.write("\n".join(app._settings_report(rcfg)) + "\n")
with open(os.path.join(EX, R + "_config.json"), "w") as f:
    json.dump(rcfg, f, indent=2)
sel = {k: True for k, _, _ in export_mixin._EXPORT_CHOICES}
with open(os.path.join(EX, R + "_README.md"), "w") as f:
    f.write(app._export_build_readme(rcfg, R, sel))
root.destroy()

chk("program exported 17 example scripts", n_ex == 17)
for fn in (R + ".py", R + "_lib.py", "README.txt",
           R + ".png", R + ".txt", R + "_config.json", R + "_README.md"):
    chk("export wrote %s" % fn, os.path.getsize(os.path.join(EX, fn)) > 0)
D_CFG = os.path.join(EX, "configs")
chk("configs/ written (main + 3 colours + 5 detect modes)",
    len(os.listdir(D_CFG)) == 9)

# ----------------------------------------------------------------------
# 4) Run every exported example.
# ----------------------------------------------------------------------
def run(path, args=None, cwd=None):
    r = subprocess.run([sys.executable, path] + (args or []),
                       cwd=cwd or D_OUT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr.strip()[-700:])
    return r


print("\n-- exported standalone pipeline --")
r = run(os.path.join(EX, R + ".py"), [os.path.join(D_TEST, "test_rgb.png")])
chk("random_pipeline.py runs  ->  %s"
    % (r.stdout.strip().splitlines() or ["(no output)"])[-1],
    r.returncode == 0)

print("\n-- the 17 exported examples --")
examples = sorted(f for f in os.listdir(EX)
                  if f.startswith("example_") and f.endswith(".py"))
# pass the real drone/T-hook frame to the examples that benefit from it
real = os.path.join(D_TEST, "test_yolo.png")
extra_args = {"example_yolo_focus.py": [real],
              "example_run_anything.py": [real]}
for fn in examples:
    r = run(os.path.join(EX, fn), extra_args.get(fn))
    chk("ran %s" % fn, r.returncode == 0)
    for line in r.stdout.strip().splitlines():
        print("     " + line)

# ----------------------------------------------------------------------
# 5) The stress test + the edge-case test.
# ----------------------------------------------------------------------
print("\n-- the full stress test: max config + 3 random pipelines --")
_runs = [([], "max 20-step config")]
_runs += [(["random"], "random pipeline #%d" % i) for i in (1, 2, 3)]
for _args, _label in _runs:
    r = run(os.path.join(D_STR, "stress_test.py"), _args, cwd=D_STR)
    _sum = [ln for ln in r.stdout.splitlines() if "CHECKS PASSED" in ln]
    _hdr = [ln for ln in r.stdout.splitlines() if "RANDOM pipeline" in ln]
    _note = ("(" + _hdr[0].split("—")[-1].strip(" ]") + ")") if _hdr else ""
    print("    stress (%-19s): %s  %s"
          % (_label, (_sum or ["(no summary)"])[-1].strip(), _note))
    chk("stress test passed — %s" % _label, r.returncode == 0)

print("\n-- the edge-case tests --")
r = run(os.path.join(D_STR, "edge_cases.py"), cwd=D_STR)
_e = [ln for ln in r.stdout.splitlines()
      if "EDGE-CASE CHECKS" in ln or "FAILED" in ln]
print("    edge cases:", (_e or ["(no summary)"])[-1].strip())
chk("edge_cases.py passed", r.returncode == 0)

print("\n" + "=" * 62)
print(" ALL %d CHECKS PASSED — every example in example/ was produced" % PASS)
print(" by the program's own export feature.")
print("=" * 62)
