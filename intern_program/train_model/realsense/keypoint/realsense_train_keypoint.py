"""
Step 3: train a YOLO-pose model (yolo26) on the 100 images you hand-labeled in
Roboflow (now 3 keypoints: bar_left, bar_middle, bar_right; class 't-hook').

Uses the exact IDs in label_100.txt (the 100 we prepared and you labeled).
Downloads each, converts the Roboflow keypoint annotation to YOLO-pose, builds a
local dataset, and trains yolo26n-pose with kpt_shape [3,3].

Run:
    conda activate intern_muroranIT_py312
    python realsense_train_keypoint.py             # build dataset + train
    python realsense_train_keypoint.py --no-train  # just build dataset

SECURITY: regenerate this API key in Roboflow when done (it is in git + chat).
"""

import os
import sys
import shutil
import random
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import yaml
from roboflow import Roboflow

# --- config -----------------------------------------------------------------
API_KEY = os.environ.get("ROBOFLOW_API_KEY", "RV66efGRV1dBEXPMeWFX")
WORKSPACE, PROJECT = "i-a", "t-hook_keypoint"
OWNER = "Aj1VP1jX1aMKUwLXUrxprL6Hzua2"
CLASS_NAME = "t-hook"
N_KPTS = 3
FLIP_IDX = [1, 0, 2]            # id0=left, id1=right, id2=middle -> swap 0<->1
VAL_FRACTION = 0.15
BASE_MODEL = "yolo26n-pose.pt"
EPOCHS, IMGSZ, WORKERS = 100, 640, 8

HERE = Path(__file__).resolve().parent
LIST = HERE / "label_100.txt"
DATASET = HERE / "keypoint_dataset"
# ----------------------------------------------------------------------------

rf = Roboflow(api_key=API_KEY)
project = rf.workspace(WORKSPACE).project(PROJECT)
lock = threading.Lock()
samples = []   # list of (id, yolo_label_lines)


def to_label(ann: dict):
    """Roboflow keypoint annotation -> YOLO-pose lines. Requires 3 placed kpts."""
    W, H = float(ann["width"]), float(ann["height"])
    lines = []
    for b in ann.get("boxes", []):
        kpts = sorted(b.get("keypoints", []), key=lambda k: k["id"])
        if len(kpts) != N_KPTS:
            continue
        if sum(0 if k.get("deleted") else 1 for k in kpts) < N_KPTS:
            continue  # skip if any keypoint wasn't placed
        cx, cy = float(b["x"]) / W, float(b["y"]) / H
        w, h = float(b["width"]) / W, float(b["height"]) / H
        parts = [f"{cx} {cy} {w} {h}"]
        for k in kpts:
            v = 0 if k.get("deleted") else 2
            parts.append(f"{float(k['x'])/W} {float(k['y'])/H} {v}")
        lines.append("0 " + " ".join(parts))
    return lines


def fetch(iid: str) -> None:
    try:
        ann = project.image(iid).get("annotation")
        if not ann:
            return
        lines = to_label(ann)
        if lines:
            with lock:
                samples.append((iid, lines))
    except Exception:
        pass


def build_dataset() -> int:
    ids = [l.split("\t")[1] for l in LIST.read_text().splitlines() if "\t" in l]
    print(f"Fetching annotations for {len(ids)} labeled images ...", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(as_completed([ex.submit(fetch, i) for i in ids]))
    print(f"Valid 3-keypoint labels: {len(samples)}", flush=True)

    if DATASET.exists():
        shutil.rmtree(DATASET)
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (DATASET / sub).mkdir(parents=True, exist_ok=True)

    random.seed(0)
    random.shuffle(samples)
    n_val = max(1, int(len(samples) * VAL_FRACTION))
    kept = 0
    for i, (iid, lines) in enumerate(samples):
        split = "val" if i < n_val else "train"
        img = requests.get(f"https://source.roboflow.com/{OWNER}/{iid}/original.jpg",
                           timeout=30).content
        (DATASET / f"images/{split}/{iid}.jpg").write_bytes(img)
        (DATASET / f"labels/{split}/{iid}.txt").write_text("\n".join(lines) + "\n")
        kept += 1

    (DATASET / "data.yaml").write_text(yaml.safe_dump({
        "path": str(DATASET), "train": "images/train", "val": "images/val",
        "kpt_shape": [N_KPTS, 3], "flip_idx": FLIP_IDX, "names": {0: CLASS_NAME},
    }, sort_keys=False))
    print(f"Dataset ready: {kept} images -> {DATASET}", flush=True)
    return kept


def main() -> None:
    kept = build_dataset()
    if kept == 0:
        print("No valid labels found in label_100.txt images.")
        return
    if "--no-train" in sys.argv:
        return
    from ultralytics import YOLO
    YOLO(BASE_MODEL).train(
        data=str(DATASET / "data.yaml"), epochs=EPOCHS, imgsz=IMGSZ,
        fliplr=0.0,                       # disable h-flip (keep left/right correct)
        project=str(HERE / "runs" / "pose"), name="thook_keypoint")
    print("Training done -> runs/pose/thook_keypoint/weights/best.pt")


if __name__ == "__main__":
    main()
