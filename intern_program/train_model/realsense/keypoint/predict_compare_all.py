"""
Compare ALL keypoint post-processing methods on 50 T-hook images (latest NANO
model). One folder per method under predict/2026-06-11/ (same filename = same
image). Drawing: small points + L-M-R line + names (L/R/M).

Methods:
  raw         model keypoints, no post-process
  collinear   snap all 3 onto their PCA-fitted line
  canny_lr    Canny near L & R -> snap each to bar edge -> L-R line; M = perp drop
  bright      same as canny_lr but detects the bar by BRIGHTNESS (metallic bar)
  ransac      robust line fit (cv2.fitLine/Huber) to bar edges near the line
  centerline  detect the bar's two edges -> snap to the CENTER line between them

Any method that can't find the bar falls back to snap_collinear (safe).

Run:  python predict_compare_all.py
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
DATE = "2026-06-11"
OUT = HERE / "predict" / DATE
TMP = Path("/tmp/predall"); TMP.mkdir(parents=True, exist_ok=True)
N = 50
NAMES = ["L", "R", "M"]


def find_latest_nano():
    cands = glob.glob("runs/**/weights/best.pt", recursive=True)
    nano = []
    for c in cands:
        a = Path(c).parents[1] / "args.yaml"
        if a.exists() and "n-pose" in a.read_text():
            nano.append(c)
    return max(nano or cands, key=os.path.getmtime)


def proj(p, a, d):                       # project p onto line through a, unit dir d
    p = np.array(p, float)
    return a + ((p - a) @ d) * d


def foot(p, a, b):                       # perpendicular foot of p onto segment a-b
    p, a, b = np.array(p, float), np.array(a, float), np.array(b, float)
    ab = b - a
    t = np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9)
    return a + t * ab


def bar_line_near(img, pt, direction, margin, bright):
    """Detect a bar line near pt -> (point_on_line, unit_dir) global, or None."""
    H, W = img.shape[:2]
    x, y = pt
    x0, y0 = int(max(0, x - margin)), int(max(0, y - margin))
    x1, y1 = int(min(W, x + margin)), int(min(H, y + margin))
    roi = img[y0:y1, x0:x1]
    if roi.size == 0 or min(roi.shape[:2]) < 5:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if bright:
        thr = max(60, int(np.percentile(gray, 80)))
        ys, xs = np.where(gray >= thr)
        if len(xs) < 6:
            return None
        b = np.column_stack([xs, ys]).astype(float)
        c = b.mean(0)
        _, _, vt = np.linalg.svd(b - c)
        return (np.array([c[0] + x0, c[1] + y0]), vt[0])
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 15, minLineLength=int(0.6 * margin), maxLineGap=6)
    if lines is None:
        return None
    pa = np.arctan2(direction[1], direction[0])
    best, bd = None, 1e9
    for lx0, ly0, lx1, ly1 in lines[:, 0, :]:
        ang = np.arctan2(ly1 - ly0, lx1 - lx0)
        diff = abs(((ang - pa + np.pi / 2) % np.pi) - np.pi / 2)
        if diff < bd:
            bd, best = diff, (lx0, ly0, lx1, ly1)
    if best is None or bd > np.radians(25):
        return None
    p0 = np.array([best[0] + x0, best[1] + y0], float)
    p1 = np.array([best[2] + x0, best[3] + y0], float)
    dv = p1 - p0
    n = np.linalg.norm(dv)
    return (p0, dv / n) if n > 1e-6 else None


def snap_lr_mid(img, kpts, bright=False):
    k = np.asarray(kpts, float)
    if len(k) < 3:
        return snap_collinear(k)
    left, right, mid = k[0], k[1], k[2]
    direction = right - left
    if np.linalg.norm(direction) < 1e-6:
        direction = np.array([1.0, 0.0])

    def s(pt):
        r = bar_line_near(img, pt, direction, 22, bright)
        return proj(pt, r[0], r[1]) if r else np.array(pt, float)
    ls, rs = s(left), s(right)
    return np.array([ls, rs, foot(mid, ls, rs)])


def strip_edges(img, k, margin):
    H, W = img.shape[:2]
    x0, y0 = int(max(0, k[:, 0].min() - margin)), int(max(0, k[:, 1].min() - margin))
    x1, y1 = int(min(W, k[:, 0].max() + margin)), int(min(H, k[:, 1].max() + margin))
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return None, None
    edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 50, 150)
    ys, xs = np.where(edges > 0)
    return (np.column_stack([xs + x0, ys + y0]).astype(np.float32) if len(xs) else None), (x0, y0)


def ransac_line(img, kpts, margin=18):
    k = np.asarray(kpts, float)
    c = k.mean(0)
    _, _, vt = np.linalg.svd(k - c)
    d = vt[0]
    pe, _ = strip_edges(img, k, margin)
    if pe is None or len(pe) < 8:
        return snap_collinear(k)
    nperp = np.array([-d[1], d[0]])
    pe = pe[np.abs((pe - c) @ nperp) < max(6, margin * 0.5)]
    if len(pe) < 8:
        return snap_collinear(k)
    vx, vy, x_, y_ = cv2.fitLine(pe, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    a, dd = np.array([x_, y_]), np.array([vx, vy])
    L, R = proj(k[0], a, dd), proj(k[1], a, dd)
    return np.array([L, R, foot(k[2], L, R)])


def centerline(img, kpts, margin=22):
    k = np.asarray(kpts, float)
    direction = k[1] - k[0]
    if np.linalg.norm(direction) < 1e-6:
        direction = np.array([1.0, 0.0])
    H, W = img.shape[:2]
    x0, y0 = int(max(0, k[:, 0].min() - margin)), int(max(0, k[:, 1].min() - margin))
    x1, y1 = int(min(W, k[:, 0].max() + margin)), int(min(H, k[:, 1].max() + margin))
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return snap_collinear(k)
    edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 15,
                            minLineLength=int(0.5 * np.hypot(x1 - x0, y1 - y0)), maxLineGap=6)
    if lines is None:
        return snap_collinear(k)
    pa = np.arctan2(direction[1], direction[0])
    nperp = np.array([-direction[1], direction[0]]); nperp /= np.linalg.norm(nperp)
    c = k.mean(0)
    offs = []
    for lx0, ly0, lx1, ly1 in lines[:, 0, :]:
        ang = np.arctan2(ly1 - ly0, lx1 - lx0)
        if abs(((ang - pa + np.pi / 2) % np.pi) - np.pi / 2) < np.radians(20):
            lc = np.array([(lx0 + lx1) / 2 + x0, (ly0 + ly1) / 2 + y0])
            offs.append((lc - c) @ nperp)
    if not offs:
        return snap_collinear(k)
    center_off = (min(offs) + max(offs)) / 2 if len(offs) >= 2 else offs[0]
    a = c + center_off * nperp
    dd = direction / np.linalg.norm(direction)
    L, R = proj(k[0], a, dd), proj(k[1], a, dd)
    return np.array([L, R, foot(k[2], L, R)])


def bar_shape(img, kpts, margin=25):
    """Use the bar's SHAPE: segment the bright bar -> fit a rotated rectangle ->
    short-edge midpoints = the two rounded ENDS = L/R, rectangle center = M."""
    k = np.asarray(kpts, float)
    H, W = img.shape[:2]
    x0, y0 = int(max(0, k[:, 0].min() - margin)), int(max(0, k[:, 1].min() - margin))
    x1, y1 = int(min(W, k[:, 0].max() + margin)), int(min(H, k[:, 1].max() + margin))
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return snap_collinear(k)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    thr = max(60, int(np.percentile(gray, 75)))
    mask = (gray >= thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return snap_collinear(k)
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 20:
        return snap_collinear(k)
    box = cv2.boxPoints(cv2.minAreaRect(c)).astype(float) + [x0, y0]
    if np.linalg.norm(box[0] - box[1]) >= np.linalg.norm(box[1] - box[2]):
        e1, e2 = (box[1] + box[2]) / 2, (box[3] + box[0]) / 2   # midpoints of short edges
    else:
        e1, e2 = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2
    L, R = (e1, e2) if np.linalg.norm(e1 - k[0]) <= np.linalg.norm(e2 - k[0]) else (e2, e1)
    return np.array([L, R, (L + R) / 2])


def axis_project(img, kpts, margin=25):
    """Bar CENTER-LINE: rotated-rect long axis; project each keypoint onto it so
    the points sit on the MIDDLE of the bar (its axis), keeping the model's
    along-bar positions (L/R/M stay where the model put them, just centered)."""
    k = np.asarray(kpts, float)
    H, W = img.shape[:2]
    x0, y0 = int(max(0, k[:, 0].min() - margin)), int(max(0, k[:, 1].min() - margin))
    x1, y1 = int(min(W, k[:, 0].max() + margin)), int(min(H, k[:, 1].max() + margin))
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return snap_collinear(k)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    thr = max(60, int(np.percentile(gray, 75)))
    mask = cv2.morphologyEx((gray >= thr).astype(np.uint8) * 255, cv2.MORPH_CLOSE,
                            np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return snap_collinear(k)
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 20:
        return snap_collinear(k)
    rect = cv2.minAreaRect(c)
    (cx, cy), _, _ = rect
    box = cv2.boxPoints(rect)
    s01, s12 = box[1] - box[0], box[2] - box[1]
    d = s01 if np.linalg.norm(s01) >= np.linalg.norm(s12) else s12
    nrm = np.linalg.norm(d)
    if nrm < 1e-6:
        return snap_collinear(k)
    d = d / nrm
    center = np.array([cx + x0, cy + y0])
    return np.array([proj(k[i], center, d) for i in range(len(k))])


METHODS = {
    "raw": lambda img, kp: np.asarray(kp, float),
    "collinear": lambda img, kp: snap_collinear(kp),
    "canny_lr": lambda img, kp: snap_lr_mid(img, kp, False),
    "bright": lambda img, kp: snap_lr_mid(img, kp, True),
    "ransac": lambda img, kp: ransac_line(img, kp),
    "centerline": lambda img, kp: centerline(img, kp),
    "bar_shape": lambda img, kp: bar_shape(img, kp),
    "axis": lambda img, kp: axis_project(img, kp),
}


def draw(img, kpts):
    im = img.copy()
    k = np.asarray(kpts, float)
    if len(k) >= 3:
        for j0, j1 in [(0, 2), (2, 1)]:
            cv2.line(im, tuple(k[j0].astype(int)), tuple(k[j1].astype(int)), (0, 255, 0), 1)
    for i, (x, y) in enumerate(k):
        cv2.circle(im, (int(x), int(y)), 3, (0, 0, 255), -1)
        cv2.putText(im, NAMES[i] if i < len(NAMES) else str(i), (int(x) + 4, int(y) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return im


def main():
    for m in METHODS:
        (OUT / m).mkdir(parents=True, exist_ok=True)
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
        for m, fn in METHODS.items():
            try:
                out_kp = fn(img, kp)
            except Exception:
                out_kp = snap_collinear(kp)
            cv2.imwrite(str(OUT / m / name), draw(img, out_kp))
        count += 1
    print(f"saved {count} images x{len(METHODS)} methods -> {OUT}")


if __name__ == "__main__":
    main()
