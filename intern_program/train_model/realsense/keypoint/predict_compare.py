"""
Compare 3 keypoint post-processings on 50 T-hook images, side by side.

For each image (only ones where the model finds a T-hook) it saves 3 versions:
  predict/raw/   <- model keypoints, no post-process
  predict/basic/ <- snap_collinear (fit predicted points' line)
  predict/line/  <- snap_to_real_bar (project onto the detected real bar)

Same index file name in each folder = same image, so you can compare directly.

Run:
    python predict_compare.py
"""

import random
from pathlib import Path

import requests
import numpy as np
import cv2
from ultralytics import YOLO
from predict_keypoints import snap_collinear, find_weights
from predict_keypoints_barfit import snap_to_real_bar

API = "RV66efGRV1dBEXPMeWFX"
OWNER = "Aj1VP1jX1aMKUwLXUrxprL6Hzua2"
HERE = Path(__file__).resolve().parent
OUT = HERE / "predict"
SUBS = ["raw", "basic", "line"]
TMP = Path("/tmp/predcmp"); TMP.mkdir(parents=True, exist_ok=True)
N = 50

for s in SUBS:
    (OUT / s).mkdir(parents=True, exist_ok=True)

model = YOLO(find_weights())
print("model:", find_weights())


def draw(img, kpts):
    im = img.copy()
    kpts = np.asarray(kpts, float)
    if len(kpts) >= 2:
        cv2.line(im, tuple(kpts[0].astype(int)), tuple(kpts[-1].astype(int)), (0, 255, 0), 2)
    for (x, y) in kpts:
        cv2.circle(im, (int(x), int(y)), 5, (0, 0, 255), -1)
    return im


thook = set(open(HERE / "thook_done.txt").read().split())
keep = set(open(HERE / "keep_final.txt").read().split())
cands = [c for c in thook if c not in keep]      # non-training t-hook images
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
    img = cv2.imread(str(fp))
    fp.unlink(missing_ok=True)
    if img is None:
        continue
    r = model(img, conf=0.25, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
        continue                                  # only t-hook images
    i = int(r.boxes.conf.argmax())
    kp = r.keypoints.xy[i].cpu().numpy()
    name = f"{count:03d}.jpg"
    cv2.imwrite(str(OUT / "raw" / name), draw(img, kp))
    cv2.imwrite(str(OUT / "basic" / name), draw(img, snap_collinear(kp)))
    cv2.imwrite(str(OUT / "line" / name), draw(img, snap_to_real_bar(img, kp)))
    count += 1

print(f"saved {count} images x3 (raw / basic / line) -> {OUT}")
