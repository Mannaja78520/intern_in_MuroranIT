"""
Single-model T-hook keypoint inference + the "3-in-a-row" rule.

Because the 3 keypoints lie on a straight bar, after the model predicts them we
SNAP all 3 onto their best-fit straight line (collinearity). This removes the
"scattered" / off-the-line middle point and makes the output cleaner & steadier
-- a free accuracy bump at inference, no retraining, ONE model.

Use snap_collinear() in your own deployment code, or run this as a demo:
    python predict_keypoints.py <image|folder|video|0(webcam)>  [weights.pt]
Annotated results -> runs/pose/predict/
"""

import sys
import os
import glob

import numpy as np
import cv2
from ultralytics import YOLO


def snap_collinear(pts):
    """Project keypoints onto their best-fit line so they're exactly in a row."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2:
        return pts
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)      # principal direction of the points
    d = vt[0]
    return c + np.outer((pts - c) @ d, d)  # project each point onto the line


def find_weights():
    if len(sys.argv) > 2:
        return sys.argv[2]
    cands = glob.glob("runs/**/weights/best.pt", recursive=True)  # any nesting
    if not cands:
        sys.exit("No model found — train first, or pass the path: "
                 "python predict_keypoints.py <source> <best.pt>")
    return max(cands, key=os.path.getmtime)   # most recently trained model


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "0"
    weights = find_weights()
    print("weights:", weights, "| source:", src)
    model = YOLO(weights)

    out_dir = "runs/pose/predict"
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for r in model.predict(src, conf=0.25, stream=True, verbose=False):
        img = r.orig_img.copy()
        if r.keypoints is not None and r.boxes is not None:
            for i in range(len(r.boxes)):
                kp = r.keypoints.xy[i].cpu().numpy()
                kp = snap_collinear(kp)                 # <-- 3-in-a-row rule
                if len(kp) >= 2:
                    cv2.line(img, tuple(kp[0].astype(int)),
                             tuple(kp[-1].astype(int)), (0, 255, 0), 2)
                for (x, y) in kp:
                    cv2.circle(img, (int(x), int(y)), 4, (0, 0, 255), -1)
                b = r.boxes.xyxy[i].cpu().numpy().astype(int)
                cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (255, 0, 0), 1)
        cv2.imwrite(f"{out_dir}/pred_{n:05d}.jpg", img)
        n += 1
    print(f"saved {n} annotated frames -> {out_dir}/")


if __name__ == "__main__":
    main()
