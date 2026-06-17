"""
Pre-label every image already in the Roboflow keypoint project with a T-hook
BOX, using the local detection model. You then only place the 2 bar keypoints.

Flow per image (the "download from website, pre-label, push" pipeline):
  1. list all image IDs in the project (search API)
  2. download the original from source.roboflow.com by ID
  3. run drone_t_hook.pt -> T-hook box
  4. save_annotation() the box onto that exact image ID (keypoints left unplaced)

Existing boxes are overwritten. Completed IDs are logged to prelabel_done.txt
so re-running resumes where it left off.

Run:
    conda activate intern_muroranIT_py312
    python realsense_prelabel_keypoint_byid.py 20      # test on 20
    python realsense_prelabel_keypoint_byid.py         # all images

SECURITY: regenerate this API key in Roboflow when done (it is in git + chat).
"""

import os
import sys
import time
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from roboflow import Roboflow
from ultralytics import YOLO

# --- config -----------------------------------------------------------------
API_KEY = os.environ.get("ROBOFLOW_API_KEY", "RV66efGRV1dBEXPMeWFX")
WORKSPACE = "i-a"
PROJECT = "t-hook_keypoint"
CLASS_NAME = "t-hook-keypoint"
OWNER = "Aj1VP1jX1aMKUwLXUrxprL6Hzua2"   # source.roboflow.com owner id for this account
THOOK_CLASS_ID = 1                        # 'muroranIT_t-hook' in the detection model
CONF = 0.5
WORKERS = 8

HERE = Path(__file__).resolve().parent
MODEL_W = HERE / "runs" / "detect" / "train-6" / "weights" / "drone_t_hook.pt"
TMP = Path("/tmp/thook_prelabel")
DONE_LOG = HERE / "prelabel_done.txt"
# ----------------------------------------------------------------------------

TMP.mkdir(parents=True, exist_ok=True)
model = YOLO(str(MODEL_W))
infer_lock = threading.Lock()
done_lock = threading.Lock()
count_lock = threading.Lock()
rf = Roboflow(api_key=API_KEY)
project = rf.workspace(WORKSPACE).project(PROJECT)

done = set(DONE_LOG.read_text().split()) if DONE_LOG.exists() else set()
counters = {"ok": 0, "no_thook": 0, "err": 0, "skip": 0}


def bump(key: str) -> None:
    with count_lock:
        counters[key] += 1


def list_all_ids():
    items, offset, total = [], 0, None
    url = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}/search?api_key={API_KEY}"
    while True:
        r = requests.post(url, json={"limit": 500, "offset": offset,
                                     "fields": ["id", "name"]}).json()
        res = r.get("results", [])
        total = r.get("total", total)
        if not res:
            break
        items += [it["id"] for it in res]
        offset += len(res)
        if total is not None and offset >= total:
            break
    return items


def process(iid: str) -> None:
    if iid in done:
        bump("skip")
        return
    fp = TMP / f"{iid}.jpg"
    txt = TMP / f"{iid}.txt"
    try:
        url = f"https://source.roboflow.com/{OWNER}/{iid}/original.jpg"
        fp.write_bytes(requests.get(url, timeout=30).content)

        with infer_lock:
            res = model(str(fp), verbose=False)[0]
        lines = []
        for box in res.boxes:
            if int(box.cls) == THOOK_CLASS_ID and float(box.conf) >= CONF:
                cx, cy, w, h = box.xywhn[0].tolist()
                # 2 VISIBLE keypoints (v=2) offset left/right so they render as
                # draggable points; you drag each onto the real bar end.
                x1, x2 = cx - 0.25 * w, cx + 0.25 * w
                lines.append(f"0 {cx} {cy} {w} {h} {x1} {cy} 2 {x2} {cy} 2")
        if not lines:
            bump("no_thook")
            return

        txt.write_text("\n".join(lines) + "\n")
        project.save_annotation(
            annotation_path=str(txt),
            annotation_labelmap={0: CLASS_NAME},
            image_id=iid,
            annotation_overwrite=True,
            num_retry_uploads=3,
        )
        bump("ok")
        with done_lock, open(DONE_LOG, "a") as f:
            f.write(iid + "\n")
    except Exception as e:  # noqa: BLE001 - report and continue
        bump("err")
        print("  ERR", iid, repr(e)[:140], flush=True)
    finally:
        fp.unlink(missing_ok=True)
        txt.unlink(missing_ok=True)


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    ids = list_all_ids()
    if limit:
        ids = ids[:limit]
    print(f"Images to process: {len(ids)} | already done: {len(done)}", flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(process, iid) for iid in ids]
        for i, _ in enumerate(as_completed(futs), 1):
            if i % 200 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(ids)} {counters} {el:.0f}s", flush=True)

    print(f"DONE {counters} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
