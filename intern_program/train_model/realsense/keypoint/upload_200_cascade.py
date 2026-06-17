"""
Add 200 MORE diverse t-hook images to t-hook_keypointttt (Annotating batch),
using a 3-model cascade per image:

  1. trained POSE model -> box + 3 PREDICTED keypoints (snapped collinear)
  2. else drone_t_hook.pt -> box only (placeholder keypoints to drag)
  3. else realsense_merged.pt -> box only (placeholder keypoints to drag)
  4. else skip (no t-hook)

Pose-found images come with predicted keypoints (you just correct); the others
come with placeholder keypoints. Pushes into batch 'label_200_more_2' (Annotating).
Stops at TARGET genuinely-new uploads (dedupes are skipped). Resumable.

Run:
    python upload_200_cascade.py 5      # test 5
    python upload_200_cascade.py        # 200
"""

import sys
import os
import glob
import random
from pathlib import Path

import requests
from roboflow import Roboflow
from ultralytics import YOLO
from predict_keypoints import snap_collinear

API_KEY = "RV66efGRV1dBEXPMeWFX"
PROJECT = "t-hook_keypointttt"
OWNER = "Aj1VP1jX1aMKUwLXUrxprL6Hzua2"
CLASS_NAME = "t-hook"
POSE_CONF, DET_CONF = 0.25, 0.25
DRONE_HOOK_ID = 1
BATCH = "label_200_more_2"
MODELS = Path("/home/mannaja/intern_in_MuroranIT/intern_program/models")
HERE = Path(__file__).resolve().parent
TMP = Path("/tmp/cascade200"); TMP.mkdir(parents=True, exist_ok=True)
DONE = HERE / "cascade_done.txt"


def find_pose():
    c = glob.glob("runs/**/weights/best.pt", recursive=True)
    if not c:
        sys.exit("no trained pose model found (runs/**/weights/best.pt)")
    return max(c, key=os.path.getmtime)


pose = YOLO(find_pose())
drone = YOLO(str(MODELS / "drone_t_hook.pt"))
merged = YOLO(str(MODELS / "realsense_merged.pt"))
rf = Roboflow(api_key=API_KEY)
project = rf.workspace("i-a").project(PROJECT)


def label_line(cx, cy, w, h, kpts):
    """kpts = list of 3 (x,y) normalized; +2 deleted slots for the 5-pt skeleton."""
    body = " ".join(f"{x} {y} 2" for x, y in kpts[:3])
    return f"0 {cx} {cy} {w} {h} {body} 0 0 0 0 0 0"


def cascade(fp):
    """Return (cx, cy, w, h, kpts, source) or None."""
    pr = pose(str(fp), conf=POSE_CONF, verbose=False)[0]
    if pr.boxes is not None and len(pr.boxes) and pr.keypoints is not None:
        i = int(pr.boxes.conf.argmax())
        cx, cy, w, h = pr.boxes.xywhn[i].tolist()
        kp = snap_collinear(pr.keypoints.xyn[i].cpu().numpy())
        return cx, cy, w, h, [(float(x), float(y)) for x, y in kp[:3]], "pose"
    dr = drone(str(fp), conf=DET_CONF, verbose=False)[0]
    cs = [(float(b.conf), b.xywhn[0].tolist()) for b in dr.boxes if int(b.cls) == DRONE_HOOK_ID]
    if cs:
        cx, cy, w, h = max(cs)[1]
        return cx, cy, w, h, [(cx - 0.3 * w, cy), (cx + 0.3 * w, cy), (cx, cy)], "drone"
    mr = merged(str(fp), conf=DET_CONF, verbose=False)[0]
    cs = [(float(b.conf), b.xywhn[0].tolist()) for b in mr.boxes
          if "hook" in merged.names[int(b.cls)].lower()]
    if cs:
        cx, cy, w, h = max(cs)[1]
        return cx, cy, w, h, [(cx - 0.3 * w, cy), (cx + 0.3 * w, cy), (cx, cy)], "merged"
    return None


def main():
    target = next((int(a) for a in sys.argv[1:] if a.isdigit()), 200)
    batch = next((a for a in sys.argv[1:] if not a.isdigit()), BATCH)
    cands = list(set(open(HERE / "delete_list.txt").read().split()))
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    cands = [c for c in cands if c not in done]
    random.seed(11)
    random.shuffle(cands)
    print(f"candidates: {len(cands)} | target new: {target}", flush=True)

    counts = {"pose": 0, "drone": 0, "merged": 0, "none": 0, "dup": 0, "err": 0}
    new = 0
    for iid in cands:
        if new >= target:
            break
        fp, txt = TMP / f"{iid}.jpg", TMP / f"{iid}.txt"
        try:
            fp.write_bytes(requests.get(
                f"https://source.roboflow.com/{OWNER}/{iid}/original.jpg", timeout=30).content)
            res = cascade(fp)
            if res is None:
                counts["none"] += 1
                continue
            cx, cy, w, h, kpts, src = res
            txt.write_text(label_line(cx, cy, w, h, kpts) + "\n")
            r = project.single_upload(image_path=str(fp), annotation_path=str(txt),
                                      annotation_labelmap={0: CLASS_NAME},
                                      batch_name=batch, num_retry_uploads=2)
            if isinstance(r, dict) and r.get("image", {}).get("duplicate"):
                counts["dup"] += 1
                continue
            counts[src] += 1
            new += 1
            with open(DONE, "a") as f:
                f.write(iid + "\n")
            if new % 20 == 0:
                print(f"  new={new}/{target} {counts}", flush=True)
        except Exception as e:  # noqa: BLE001
            counts["err"] += 1
            print("  ERR", iid[:8], repr(e)[:100], flush=True)
        finally:
            fp.unlink(missing_ok=True)
            txt.unlink(missing_ok=True)
    print(f"DONE new={new} {counts} | batch '{batch}'", flush=True)


if __name__ == "__main__":
    main()
