"""
All 8 post-processing methods with bounding boxes – v6-2 model – 2026-06-16.

Collects 50 T-hook images from the local keypoint dataset test/images splits
(t-hook_keypointttt-2 through -7), samples evenly across versions so the pool
comes from different folders.  Saves one annotated image per method (8 method
folders) + the unannotated original (original/).

Methods  (same as predict_compare_all.py):
  raw        model keypoints, no post-process
  collinear  snap all 3 onto their PCA best-fit line
  canny_lr   Canny near L & R -> snap each to bar edge; M = perp drop
  bright     same as canny_lr but detect bar by brightness instead of edges
  ransac     robust line fit (cv2.fitLine / Huber) to bar edge pixels
  centerline detect bar's two edges -> snap to the CENTER line between them
  bar_shape  fit a rotated rect to the bright bar -> short-edge midpoints = L/R
  axis       rotated-rect long axis; project every keypoint onto it

Drawing on every annotated image:
  blue rect   bounding box from the detector
  green line  L -> R bar line (through the corrected points)
  red dots    keypoints (L / R / M)
  cyan text   keypoint labels

Run (conda env intern_muroranIT_py312):
  python predict_v6_2_all_methods.py
"""

from pathlib import Path
import random
import shutil

import cv2
import numpy as np
from ultralytics import YOLO

# import all method helpers from the existing comparison script
from predict_compare_all import (
    snap_lr_mid, ransac_line, centerline, bar_shape, axis_project,
    NAMES,
)
from predict_keypoints import snap_collinear

HERE       = Path(__file__).resolve().parent
MODEL_PATH = HERE / "../../../models/thook_keypoint_v6-2.pt"
OUT_DATE   = "2026-06-16"
OUT_ROOT   = HERE / "predict" / OUT_DATE
OUT_RAW    = OUT_ROOT / "original"

# keypoint dataset versions to draw images from (test splits only)
DATASET_VERSIONS = [f"t-hook_keypointttt-{v}" for v in range(2, 8)]

N    = 50
SEED = 7
CONF = 0.25

BOX_COLOR  = (255,   0,   0)   # blue  – bounding box
LINE_COLOR = (  0, 255,   0)   # green – bar line
KPT_COLOR  = (  0,   0, 255)   # red   – keypoints
TXT_COLOR  = (  0, 255, 255)   # cyan  – labels

METHODS = {
    "raw":        lambda img, kp: np.asarray(kp, float),
    "collinear":  lambda img, kp: snap_collinear(kp),
    "canny_lr":   lambda img, kp: snap_lr_mid(img, kp, False),
    "bright":     lambda img, kp: snap_lr_mid(img, kp, True),
    "ransac":     lambda img, kp: ransac_line(img, kp),
    "centerline": lambda img, kp: centerline(img, kp),
    "bar_shape":  lambda img, kp: bar_shape(img, kp),
    "axis":       lambda img, kp: axis_project(img, kp),
}


def collect_images():
    """Gather image paths from all dataset test splits, deduplicate by stem,
    then pick N images spread evenly across versions."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}

    # per-version image lists
    version_images = {}
    for ver in DATASET_VERSIONS:
        test_dir = HERE / ver / "valid" / "images"
        imgs = sorted(p for p in test_dir.iterdir() if p.suffix.lower() in exts) \
               if test_dir.is_dir() else []
        if imgs:
            version_images[ver] = imgs
            print(f"  {ver}/valid/images : {len(imgs)} images")

    if not version_images:
        return []

    # round-robin across versions to spread the 50 picks evenly
    rng = random.Random(SEED)
    buckets = {v: rng.sample(imgs, len(imgs)) for v, imgs in version_images.items()}
    versions = list(buckets)
    seen_stems = set()
    picked = []
    while len(picked) < N:
        advanced = False
        for v in versions:
            if len(picked) >= N:
                break
            while buckets[v]:
                p = buckets[v].pop(0)
                if p.stem not in seen_stems:
                    seen_stems.add(p.stem)
                    picked.append(p)
                    advanced = True
                    break
        if not advanced:
            break   # all buckets exhausted

    return picked


def draw(img, box_xyxy, kpts):
    """Return a copy of img with bbox + keypoints drawn.
    Keypoints: 0=L, 1=R, 2=M.  Lines: L->M and M->R (two segments through M).
    Each green line has a thin black outline so it stays visible on a white bar."""
    out = img.copy()
    x1, y1, x2, y2 = box_xyxy.astype(int)
    cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, 2)

    k = np.asarray(kpts, float)
    # draw L->M and M->R as two separate segments (indices: L=0, R=1, M=2)
    if len(k) >= 3:
        segments = [(0, 2), (2, 1)]   # L->M, M->R
    elif len(k) == 2:
        segments = [(0, 1)]
    else:
        segments = []
    for a, b in segments:
        p0, p1 = tuple(k[a].astype(int)), tuple(k[b].astype(int))
        cv2.line(out, p0, p1, LINE_COLOR, 1, cv2.LINE_AA)

    for i, (x, y) in enumerate(k):
        cv2.circle(out, (int(x), int(y)), 2, KPT_COLOR, -1)
        label = NAMES[i] if i < len(NAMES) else str(i)
        cv2.putText(out, label, (int(x) + 4, int(y) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TXT_COLOR, 1, cv2.LINE_AA)
    return out


def main():
    OUT_RAW.mkdir(parents=True, exist_ok=True)
    for name in METHODS:
        (OUT_ROOT / name).mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))
    print(f"model  : {MODEL_PATH.resolve()}")
    print(f"output : {OUT_ROOT.resolve()}")
    print(f"methods: {', '.join(METHODS)}")
    print(f"\ncollecting {N} images from test splits:")
    images = collect_images()
    print(f"  -> {len(images)} images selected\n")

    if not images:
        print("no images found — check dataset paths"); return

    n_detected = 0
    for idx, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [{idx:03d} skip] cannot read {img_path.name}")
            continue

        fname = f"{idx:03d}.jpg"

        # always save the unannotated original
        cv2.imwrite(str(OUT_RAW / fname), img)

        results = model(img, conf=CONF, verbose=False)[0]
        if results.boxes is None or len(results.boxes) == 0 or results.keypoints is None:
            print(f"  [{idx:03d} no det] {img_path.parent.parent.parent.name}/{img_path.name}")
            continue

        confs    = results.boxes.conf.cpu().numpy()
        i        = int(np.argmax(confs))
        kp_data  = results.keypoints.data[i].cpu().numpy()   # (K, 3): x, y, conf
        kpts_xy  = kp_data[:, :2].astype(float)
        box_xyxy = results.boxes.xyxy[i].cpu().numpy()

        kpt_min = float(kp_data[:, 2].min()) if len(kp_data) else 0.0
        src_ver = img_path.parent.parent.parent.name   # e.g. t-hook_keypointttt-6

        for method_name, fn in METHODS.items():
            try:
                out_kp = fn(img, kpts_xy)
            except Exception:
                out_kp = snap_collinear(kpts_xy)
            annotated = draw(img, box_xyxy, out_kp)
            cv2.imwrite(str(OUT_ROOT / method_name / fname), annotated)

        n_detected += 1
        print(f"  [{idx:03d} conf={confs[i]:.2f} kpt={kpt_min:.2f}] [{src_ver}] {img_path.name}")

    print()
    print(f"total    : {len(images)}  |  detected: {n_detected}")
    for method_name in METHODS:
        n = len(list((OUT_ROOT / method_name).iterdir()))
        print(f"  {method_name:<12} {n} images  ->  predict/{OUT_DATE}/{method_name}/")
    print(f"  {'original':<12} {len(list(OUT_RAW.iterdir()))} images  ->  predict/{OUT_DATE}/original/")


if __name__ == "__main__":
    main()
