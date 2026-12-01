"""
Basic keypoint (pose) training on your PC, using the dataset you downloaded from
Roboflow with download_keypoint_dataset.py.

Splitting is done in Roboflow (train/valid/test), so this just trains on the
downloaded data.yaml directly.

Run:
    conda activate intern_muroranIT_py312
    python train_keypoint_basic.py                       # auto-find latest download, 100 epochs
    python train_keypoint_basic.py t-hook_keypoint-2      # a specific download folder
    python train_keypoint_basic.py t-hook_keypoint-2 3    # quick 3-epoch test

Output weights: runs/pose/thook_keypoint/weights/best.pt
"""

import sys
import glob
from pathlib import Path

from ultralytics import YOLO

# --- args -------------------------------------------------------------------
path_arg = next((a for a in sys.argv[1:] if not a.isdigit()), None)
epochs = next((int(a) for a in sys.argv[1:] if a.isdigit()), 150)

if path_arg:
    p = Path(path_arg)
    DATA = str(p if p.suffix == ".yaml" else p / "data.yaml")
else:
    found = glob.glob("t-hook_keypointttt-2-*/data.yaml")
    if not found:
        sys.exit("No download found. Run download_keypoint_dataset.py first.")
    # newest by version NUMBER (so -10 beats -2, unlike string sort)
    DATA = max(found, key=lambda p: int(Path(p).parent.name.split("-")[-1]))
# each version trains into its OWN run folder, so old & new runs stay separate
_ver = Path(DATA).resolve().parent.name.split("-")[-1]
RUN = f"thook_keypoint_v{_ver}" if _ver.isdigit() else "thook_keypoint"
print(f"Training on: {DATA} | epochs: {epochs} | -> runs/pose/{RUN}")
# ----------------------------------------------------------------------------

# REAL-TIME inference -> keep the model SMALL and imgsz LOW (fast to run).
# We get accuracy from long training + augmentation + more data, NOT a big model.
MODEL = "yolo26n-pose.pt"   # fastest; yolo26s-pose.pt = a little more accurate, still fast
model = YOLO(MODEL)
model.train(
    data=DATA,
    epochs=epochs,              # default 300 (train time doesn't matter)
    patience=100,               # higher: let cosine LR decay fully (best.pt always kept)
    imgsz=640,                  # matches your 640x480 source; fast at inference
    batch=-1,                   # auto-batch: max that fits your GPU
    # --- augmentation (free, local, keypoint-correct, every epoch) ----------
    fliplr=0.0,                 # OFF: flipping swaps left/right keypoints
    degrees=3, translate=0.1, scale=0.5,   # small rotation: some angle-robustness, ~+-3deg tilt (was 10)
    hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
    mosaic=1.0, close_mosaic=10,   # mosaic on; off for last 10 epochs (fine-tune)
    cos_lr=True,                # cosine LR schedule
    # strong MOTION blur: pre-expand first with `python augment_local.py 2`
    device=0,                   # GPU; "cpu" if no GPU
    project="runs/pose", name=RUN, exist_ok=False,   # own folder/version (keeps old runs)
)
print(f"Done -> runs/pose/{RUN}/weights/best.pt")
