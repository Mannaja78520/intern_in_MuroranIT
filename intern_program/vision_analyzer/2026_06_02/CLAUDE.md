# Project rules — Vision Analyzer

## ALWAYS activate this conda env before running anything

This project requires the `intern_muroranIT_py312` conda environment for
every Python command, every smoke test, every `pip install`, every
`python -m` invocation, and every script you run on the user's behalf.

**Activate it like this:**

```bash
source /home/mannaja/miniconda3/etc/profile.d/conda.sh && \
    conda activate intern_muroranIT_py312 && \
    <your command here>
```

Or chain it inside a single Bash tool call:

```bash
source /home/mannaja/miniconda3/etc/profile.d/conda.sh 2>/dev/null && \
    conda activate intern_muroranIT_py312 && \
    python <script.py>
```

Why: this env is the only place with the right versions of OpenCV
(4.13), ultralytics, torch, pyrealsense2, Pillow, and the tk bindings
this project relies on. Running `python` from the base / system env
silently picks up the wrong OpenCV (or no `ultralytics` at all) and the
analyzer either fails to import or produces subtly wrong YOLO results.

If you forget to activate, every subsequent command stays in the wrong
env until you `conda deactivate` and re-run — there is no warning.

## Folder layout (Vision Analyzer revisions)

The analyzer is versioned by date folder. Each folder is self-contained
and runnable independently. The latest folder is the one to edit unless
the user asks for an older one.

| Folder                                  | What it is                              |
|-----------------------------------------|-----------------------------------------|
| `vision_analyzer/2026_05_19/`           | Examples + test suite, baseline         |
| `vision_analyzer/2026_05_22/`           | YOLO crop two-stage feature             |
| `vision_analyzer/2026_05_23/`           | YOLO crop zoom + per-detection band     |
| `vision_analyzer/2026_05_25/`           | Black-thumbnail fix, per-crop zoom, 6-tile per-det rows, deferred-commit Entries, Settings shadow/Apply |
| `vision_analyzer/2026_05_26/`           | Scrollable + pinned-button Settings dialog (fullscreen-safe) |
| `vision_analyzer/2026_06_02/` (current) | Directional **GaussBlur (KX/KY)** — separate X/Y kernels (KY>=2 = directional, KY<=1 = square). Used by the 1-Jun wrap analyzer (`realsense/2026_06_01/v2`) as its GUI-driven cable-mask config. |

Newest folder always wins. The earlier folders stay frozen as
historical snapshots — do not modify them unless the user explicitly
asks.

## Entry point

```bash
source /home/mannaja/miniconda3/etc/profile.d/conda.sh && \
    conda activate intern_muroranIT_py312 && \
    cd /home/mannaja/intern_in_MuroranIT/intern_program/vision_analyzer/2026_06_02 && \
    python vision_analyzer.py
```

Title bar should read `Vision Analyzer (2 Jun)`. Prefs file is
`~/.vision_analyzer_2026_06_02_prefs.json`.

## Smoke-test the YC views (no GUI required)

```bash
source /home/mannaja/miniconda3/etc/profile.d/conda.sh && \
    conda activate intern_muroranIT_py312 && \
    cd /home/mannaja/intern_in_MuroranIT/intern_program/vision_analyzer/2026_06_02 && \
    python -c "
import sys, cv2, tkinter as tk
sys.path.insert(0, '.')
from vision_analyzer import VideoAnalyzer
root = tk.Tk(); root.withdraw()
app = VideoAnalyzer(root)
img = cv2.imread('test_yolo_image.png')
app._process(img, img)
print('OK')
"
```

## YOLO model

Loaded from `/home/mannaja/intern_in_MuroranIT/intern_program/models/drone_t_hook.pt`.
Classes: `0 = crazyfile-drone`, `1 = muroranIT_t-hook`.

## What NOT to do

- Do not run any project command without first activating the
  `intern_muroranIT_py312` conda env.
- Do not modify older date folders (`2026_05_19`, `2026_05_22`,
  `2026_05_23`, `2026_05_25`) unless the user explicitly asks — they
  are immutable snapshots.
- Do not change Tkinter widget classes (e.g. swap `tk.Spinbox` for
  `ttk.Spinbox`) without checking — the deferred-commit pattern and
  the Settings shadow/Apply workflow assume the existing widget
  surface.
