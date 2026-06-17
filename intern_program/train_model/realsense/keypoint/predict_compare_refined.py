"""
Compare keypoint post-processing on 50 T-hook images using the latest NANO model.

3 output folders (same filename = same image):
  predict/raw/    model keypoints (drawn as points + line + names)
  predict/basic/  snap_collinear (all 3 onto their fitted line)
  predict/line/   YOUR method:
                    - Canny near the LEFT and RIGHT keypoints -> snap each to the
                      real bar edge -> straight L-R line (the bar)
                    - MIDDLE = perpendicular drop from the predicted middle onto
                      the L-R line (the foot = the real middle)

Drawing: small points, a line connecting them, and the point NAME (L / R / M).

Run:
    python predict_compare_refined.py
"""

import glob
import os
import random
from pathlib import Path

import requests
import numpy as np
import cv2
from ultralytics import YOLO
from predict_keypoints import snap_collinear

OWNER = "Aj1VP1jX1aMKUwLXUrxprL6Hzua2"
HERE = Path(__file__).resolve().parent
OUT = HERE / "predict"
TMP = Path("/tmp/predref"); TMP.mkdir(parents=True, exist_ok=True)
N = 50
NAMES = ["L", "R", "M"]                 # kpt order: id0=left, id1=right, id2=middle


def find_latest_nano():
    cands = glob.glob("runs/**/weights/best.pt", recursive=True)
    nano = []
    for c in cands:
        args = Path(c).parents[1] / "args.yaml"
        if args.exists() and "n-pose" in args.read_text():
            nano.append(c)
    return max(nano or cands, key=os.path.getmtime)


def snap_endpoint(img, pt, direction, margin=22, max_ang_deg=25):
    """Snap one endpoint onto the bar edge detected near it (parallel to direction)."""
    H, W = img.shape[:2]
    x, y = pt
    x0, y0 = int(max(0, x - margin)), int(max(0, y - margin))
    x1, y1 = int(min(W, x + margin)), int(min(H, y + margin))
    roi = img[y0:y1, x0:x1]
    if roi.size == 0 or min(roi.shape[:2]) < 5:
        return np.array(pt, float)
    edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=15,
                            minLineLength=int(0.6 * margin), maxLineGap=6)
    if lines is None:
        return np.array(pt, float)
    pred_ang = np.arctan2(direction[1], direction[0])
    best, bd = None, 1e9
    for lx0, ly0, lx1, ly1 in lines[:, 0, :]:
        ang = np.arctan2(ly1 - ly0, lx1 - lx0)
        diff = abs(((ang - pred_ang + np.pi / 2) % np.pi) - np.pi / 2)
        if diff < bd:
            bd, best = diff, (lx0, ly0, lx1, ly1)
    if best is None or bd > np.radians(max_ang_deg):
        return np.array(pt, float)
    p0 = np.array([best[0] + x0, best[1] + y0], float)
    p1 = np.array([best[2] + x0, best[3] + y0], float)
    dv = p1 - p0
    nrm = np.linalg.norm(dv)
    if nrm < 1e-6:
        return np.array(pt, float)
    dv /= nrm
    pv = np.array(pt, float)
    return p0 + ((pv - p0) @ dv) * dv          # project endpoint onto detected bar line


def foot_on_line(p, a, b):
    """Perpendicular foot of p onto line a-b (the 'real middle')."""
    p, a, b = np.array(p, float), np.array(a, float), np.array(b, float)
    ab = b - a
    t = np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9)
    return a + t * ab


def refine_bar(img, kpts):
    """L/R snapped to bar via Canny; M = perpendicular drop onto the L-R line."""
    kpts = np.asarray(kpts, float)
    if len(kpts) < 3:
        return snap_collinear(kpts)
    left, right, mid = kpts[0], kpts[1], kpts[2]
    direction = right - left
    if np.linalg.norm(direction) < 1e-6:
        direction = np.array([1.0, 0.0])
    left_s = snap_endpoint(img, left, direction)
    right_s = snap_endpoint(img, right, direction)
    mid_s = foot_on_line(mid, left_s, right_s)
    return np.array([left_s, right_s, mid_s])


def draw(img, kpts):
    im = img.copy()
    kpts = np.asarray(kpts, float)
    if len(kpts) >= 2:
        # connect L -> M -> R (the bar)
        order = [0, 2, 1] if len(kpts) >= 3 else [0, 1]
        for j in range(len(order) - 1):
            cv2.line(im, tuple(kpts[order[j]].astype(int)),
                     tuple(kpts[order[j + 1]].astype(int)), (0, 255, 0), 1)
    for k, (x, y) in enumerate(kpts):
        cv2.circle(im, (int(x), int(y)), 3, (0, 0, 255), -1)
        cv2.putText(im, NAMES[k] if k < len(NAMES) else str(k), (int(x) + 4, int(y) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return im


def main():
    for s in ["raw", "basic", "line"]:
        (OUT / s).mkdir(parents=True, exist_ok=True)
    w = find_latest_nano()
    print("nano model:", w)
    model = YOLO(w)

    thook = set(open(HERE / "thook_done.txt").read().split())
    keep = set(open(HERE / "keep_final.txt").read().split())
    cands = [c for c in thook if c not in keep]
    random.seed(0)
    random.shuffle(cands)

    count = 0
    for iid in cands:
        if count >= N:
            break
        fp = TMP / f"{iid}.jpg"
        try:
            fp.write_bytes(requests.get(
                f"https://source.roboflow.com/{OWNER}/{iid}/original.jpg", timeout=30).content)
        except Exception:
            continue
        img = cv2.imread(str(fp)); fp.unlink(missing_ok=True)
        if img is None:
            continue
        r = model(img, conf=0.25, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            continue
        i = int(r.boxes.conf.argmax())
        kp = r.keypoints.xy[i].cpu().numpy()
        name = f"{count:03d}.jpg"
        cv2.imwrite(str(OUT / "raw" / name), draw(img, kp))
        cv2.imwrite(str(OUT / "basic" / name), draw(img, snap_collinear(kp)))
        cv2.imwrite(str(OUT / "line" / name), draw(img, refine_bar(img, kp)))
        count += 1
    print(f"saved {count} images x3 (raw / basic / line) -> {OUT}")


if __name__ == "__main__":
    main()
