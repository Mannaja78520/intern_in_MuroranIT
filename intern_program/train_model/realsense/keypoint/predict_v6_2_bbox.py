"""
Predict with v6-2 keypoint model and save bounding-box annotated results.

Runs thook_keypoint_v6-2.pt on every image in couple_of_image/, draws the
detection bounding box (blue), L-R line (green), and L/R/M keypoints (red).

Output layout (under predict/2026-06-16/):
  predict/  -- annotated images (bbox + keypoints + line)
  raw/      -- original images with no overlay

Images with NO detection are still copied to raw/ so you can see what the model
missed.  They are NOT written to predict/ (nothing to draw).

Run (conda env intern_muroranIT_py312):
  python predict_v6_2_bbox.py
"""

from pathlib import Path
import shutil

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "../../../models/thook_keypoint_v6-2.pt"
IMG_DIR    = HERE / "../../couple_of_image"
OUT_DATE   = "2026-06-16"
OUT_ROOT   = HERE / "predict" / OUT_DATE
OUT_PRED   = OUT_ROOT / "predict"
OUT_RAW    = OUT_ROOT / "raw"

CONF       = 0.25
KPT_CONF   = 0.20
NAMES      = ["L", "R", "M"]

BOX_COLOR  = (255, 0,   0)    # blue  – bounding box
LINE_COLOR = (0,   255, 0)    # green – L-R bar line
KPT_COLOR  = (0,   0,   255)  # red   – keypoints
TXT_COLOR  = (0,   255, 255)  # cyan  – keypoint labels


def snap_collinear(pts):
    """Project keypoints onto their PCA best-fit line (3-in-a-row rule)."""
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return pts
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)
    d = vt[0]
    return c + np.outer((pts - c) @ d, d)


def draw_prediction(img, box_xyxy, kpts):
    """Draw bbox + keypoints on a copy of img and return the result.
    Keypoints: 0=L, 1=R, 2=M.  Lines: L->M and M->R (two segments through M).
    Black outline behind the green line keeps it visible on a white bar."""
    out = img.copy()
    x1, y1, x2, y2 = box_xyxy.astype(int)
    cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, 2)

    kp = snap_collinear(kpts)
    if len(kp) >= 3:
        segments = [(0, 2), (2, 1)]   # L->M, M->R
    elif len(kp) == 2:
        segments = [(0, 1)]
    else:
        segments = []
    for a, b in segments:
        p0, p1 = tuple(kp[a].astype(int)), tuple(kp[b].astype(int))
        cv2.line(out, p0, p1, LINE_COLOR, 1, cv2.LINE_AA)

    for i, (x, y) in enumerate(kp):
        cv2.circle(out, (int(x), int(y)), 2, KPT_COLOR, -1)
        label = NAMES[i] if i < len(NAMES) else str(i)
        cv2.putText(out, label, (int(x) + 4, int(y) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TXT_COLOR, 1, cv2.LINE_AA)
    return out


def main():
    OUT_PRED.mkdir(parents=True, exist_ok=True)
    OUT_RAW.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))
    print(f"model : {MODEL_PATH.resolve()}")

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = sorted(p for p in IMG_DIR.iterdir() if p.suffix.lower() in exts)
    if not images:
        print(f"no images found in {IMG_DIR}")
        return

    print(f"images: {IMG_DIR.resolve()}  ({len(images)} files)")
    print(f"output: {OUT_ROOT.resolve()}")
    print()

    n_detected = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [skip] cannot read {img_path.name}")
            continue

        # always save the raw original
        raw_out = OUT_RAW / img_path.name
        shutil.copy2(img_path, raw_out)

        # run model
        results = model(img, conf=CONF, verbose=False)[0]

        if results.boxes is None or len(results.boxes) == 0 or results.keypoints is None:
            print(f"  [no det] {img_path.name}")
            continue

        # pick the highest-confidence detection
        confs = results.boxes.conf.cpu().numpy()
        i = int(np.argmax(confs))

        kp_data = results.keypoints.data[i].cpu().numpy()   # (N, 3): x, y, conf
        kpt_confs = kp_data[:, 2]
        if len(kpt_confs) > 0 and float(kpt_confs.min()) < KPT_CONF:
            print(f"  [low kpt conf {kpt_confs.min():.2f}] {img_path.name}")

        kpts_xy  = kp_data[:, :2].astype(float)
        box_xyxy = results.boxes.xyxy[i].cpu().numpy()

        annotated = draw_prediction(img, box_xyxy, kpts_xy)
        pred_out  = OUT_PRED / img_path.name
        cv2.imwrite(str(pred_out), annotated)

        n_detected += 1
        print(f"  [ok conf={confs[i]:.2f}] {img_path.name}")

    print()
    print(f"detected : {n_detected} / {len(images)}")
    print(f"predict/ : {OUT_PRED}")
    print(f"raw/     : {OUT_RAW}")


if __name__ == "__main__":
    main()
