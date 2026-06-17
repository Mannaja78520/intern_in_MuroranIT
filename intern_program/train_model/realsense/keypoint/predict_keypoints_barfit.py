"""
Single-model T-hook keypoint inference + SNAP-TO-REAL-BAR post-process.

After the model predicts the 3 keypoints, we:
  1. fit their line (PCA)
  2. detect the ACTUAL bar edge in a strip around that line (Canny + Hough)
  3. pick the detected line most parallel to the predicted one
  4. PROJECT the keypoints onto that real bar line  (sub-pixel, real-time-cheap)
If no good bar line is found, falls back to snap_collinear (predicted-points line).

This is stronger than snap_collinear alone: it anchors keypoints to the real
metallic bar, not just to the model's (possibly shifted) predicted line.

Use snap_to_real_bar() in your deployment code, or run the demo:
    python predict_keypoints_barfit.py <image|folder|video>  [weights.pt]
Annotated results -> runs/pose/predict_barfit/
"""

import sys
import os
import glob

import numpy as np
import cv2
from ultralytics import YOLO
from predict_keypoints import snap_collinear, find_weights


def snap_to_real_bar(img, kpts, margin=18, max_ang_deg=20):
    """Project the 3 keypoints onto the real bar line detected near them."""
    pts = np.asarray(kpts, dtype=float)
    if len(pts) < 2:
        return pts
    # predicted line direction (PCA)
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)
    d = vt[0]
    pred_ang = np.arctan2(d[1], d[0])

    # ROI around the keypoints
    H, W = img.shape[:2]
    x0 = int(max(0, pts[:, 0].min() - margin)); y0 = int(max(0, pts[:, 1].min() - margin))
    x1 = int(min(W, pts[:, 0].max() + margin)); y1 = int(min(H, pts[:, 1].max() + margin))
    roi = img[y0:y1, x0:x1]
    if roi.size == 0 or min(roi.shape[:2]) < 5:
        return snap_collinear(pts)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    edges = cv2.Canny(gray, 50, 150)
    min_len = int(0.4 * np.hypot(x1 - x0, y1 - y0))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20,
                            minLineLength=max(10, min_len), maxLineGap=8)
    if lines is None:
        return snap_collinear(pts)

    # pick the detected line most parallel to the predicted bar direction
    best, best_diff = None, 1e9
    for lx0, ly0, lx1, ly1 in lines[:, 0, :]:
        ang = np.arctan2(ly1 - ly0, lx1 - lx0)
        diff = abs(((ang - pred_ang + np.pi / 2) % np.pi) - np.pi / 2)
        if diff < best_diff:
            best_diff, best = diff, (lx0, ly0, lx1, ly1)
    if best is None or best_diff > np.radians(max_ang_deg):
        return snap_collinear(pts)            # no parallel bar line -> safe fallback

    # detected bar line in full-image coordinates
    p0 = np.array([best[0] + x0, best[1] + y0], float)
    p1 = np.array([best[2] + x0, best[3] + y0], float)
    bd = p1 - p0
    n = np.linalg.norm(bd)
    if n < 1e-6:
        return snap_collinear(pts)
    bd /= n
    # project each keypoint perpendicular onto the real bar line (keeps along-bar order)
    return p0 + np.outer((pts - p0) @ bd, bd)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "0"
    weights = find_weights()
    print("weights:", weights, "| source:", src)
    model = YOLO(weights)

    out = "runs/pose/predict_barfit"
    os.makedirs(out, exist_ok=True)
    n = 0
    for r in model.predict(src, conf=0.25, stream=True, verbose=False):
        img = r.orig_img.copy()
        if r.keypoints is not None and r.boxes is not None:
            for i in range(len(r.boxes)):
                kp = r.keypoints.xy[i].cpu().numpy()
                kp = snap_to_real_bar(img, kp)          # <-- snap to the real bar
                if len(kp) >= 2:
                    cv2.line(img, tuple(kp[0].astype(int)),
                             tuple(kp[-1].astype(int)), (0, 255, 0), 2)
                for (x, y) in kp:
                    cv2.circle(img, (int(x), int(y)), 4, (0, 0, 255), -1)
                b = r.boxes.xyxy[i].cpu().numpy().astype(int)
                cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (255, 0, 0), 1)
        cv2.imwrite(f"{out}/pred_{n:05d}.jpg", img)
        n += 1
    print(f"saved {n} frames -> {out}/")


if __name__ == "__main__":
    main()
