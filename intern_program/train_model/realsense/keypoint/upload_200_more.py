"""
Add 200 MORE diverse t-hook images to t-hook_keypointttt for keypoint labeling.

- Candidates = diverse t-hook frames found earlier (thook_done.txt) that are NOT
  already in your 285 (keep_final.txt). Shuffled for source diversity.
- For each: download by ID, confirm a T-hook with drone_t_hook.pt, then upload
  the image + box + 3 DRAGGABLE keypoints into an ANNOTATING batch (batch_name),
  NOT the dataset. Stops at TARGET found.

Run:
    conda activate intern_muroranIT_py312
    python upload_200_more.py 5      # test 5
    python upload_200_more.py        # the 200
"""

import sys
import random
import threading
from pathlib import Path

import requests
from roboflow import Roboflow
from ultralytics import YOLO

# --- config -----------------------------------------------------------------
API_KEY = "RV66efGRV1dBEXPMeWFX"
PROJECT = "t-hook_keypointttt"
OWNER = "Aj1VP1jX1aMKUwLXUrxprL6Hzua2"
CLASS_NAME = "t-hook"
DET_THOOK_ID = 1            # 'muroranIT_t-hook' in drone_t_hook.pt
DET_CONF = 0.25
BATCH = "label_200_more"    # Annotating batch name (not dataset)
MODELS_DIR = Path("/home/mannaja/intern_in_MuroranIT/intern_program/models")

HERE = Path(__file__).resolve().parent
TMP = Path("/tmp/more200"); TMP.mkdir(parents=True, exist_ok=True)
# ----------------------------------------------------------------------------

model = YOLO(str(MODELS_DIR / "drone_t_hook.pt"))
rf = Roboflow(api_key=API_KEY)
project = rf.workspace("i-a").project(PROJECT)
upload_lock = threading.Lock()
counters = {"pushed": 0, "no_thook": 0, "err": 0}


def main():
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    thook = set(open(HERE / "thook_done.txt").read().split())
    keep = set(open(HERE / "keep_final.txt").read().split())
    cands = list(thook - keep)
    random.seed(7)
    random.shuffle(cands)               # source diversity
    
    print(f"candidates: {len(cands)} | target: {target}", flush=True)

    for iid in cands:
        if counters["pushed"] >= target:
            break
        fp, txt = TMP / f"{iid}.jpg", TMP / f"{iid}.txt"
        try:
            fp.write_bytes(requests.get(
                f"https://source.roboflow.com/{OWNER}/{iid}/original.jpg", timeout=30).content)
            r = model(str(fp), conf=DET_CONF, verbose=False)[0]
            cset = [(float(b.conf), b.xywhn[0].tolist()) for b in r.boxes
                    if int(b.cls) == DET_THOOK_ID]
            if not cset:
                counters["no_thook"] += 1
                continue
            cx, cy, w, h = max(cset)[1]
            kp = f"{cx-0.3*w} {cy} 2 {cx+0.3*w} {cy} 2 {cx} {cy} 2 0 0 0 0 0 0"
            txt.write_text(f"0 {cx} {cy} {w} {h} {kp}\n")
            project.single_upload(
                image_path=str(fp), annotation_path=str(txt),
                annotation_labelmap={0: CLASS_NAME}, batch_name=BATCH,
                num_retry_uploads=3)
            counters["pushed"] += 1
            if counters["pushed"] % 20 == 0:
                print(f"  pushed {counters['pushed']}/{target}", flush=True)
        except Exception as e:  # noqa: BLE001
            counters["err"] += 1
            print("  ERR", iid[:8], repr(e)[:110], flush=True)
        finally:
            fp.unlink(missing_ok=True)
            txt.unlink(missing_ok=True)

    print(f"DONE {counters} | batch '{BATCH}'", flush=True)


if __name__ == "__main__":
    main()
