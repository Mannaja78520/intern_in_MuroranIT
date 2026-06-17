"""
Predict T-hook BOXES on N images with drone_t_hook.pt and push them to Roboflow
for keypoint marking. Two outcomes:

  * T-hook found  -> push box + 3 DRAGGABLE keypoints (you drag them onto the
                     bar ends/middle) into jobs  thook_found_NN  (<=200 each)
  * not found     -> logged to need_thook.txt (can't push an empty annotation;
                     box these by hand)

Your 100 hand-labeled images (label_100.txt) are skipped. Resumable via
thook_done.txt. Pushes are serialized so each job is one clean <=200 batch.

Run:
    conda activate intern_muroranIT_py312
    python realsense_predict_thook_box.py 20     # test on 20
    python realsense_predict_thook_box.py 500     # the 500 you asked for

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
WORKSPACE, PROJECT = "i-a", "t-hook_keypoint"
OWNER = "Aj1VP1jX1aMKUwLXUrxprL6Hzua2"
CLASS_NAME = "t-hook"
DET_THOOK_ID = 1        # 'muroranIT_t-hook' class in drone_t_hook.pt
DET_CONF = 0.25         # low: this dataset mixes sources, T-hook conf ~0.4 on some
N_KPTS = 3
JOB_SIZE = 200
WORKERS = 8

HERE = Path(__file__).resolve().parent
DET_W = Path("/home/mannaja/intern_in_MuroranIT/intern_program/models/drone_t_hook.pt")
TMP = Path("/tmp/thook_box"); TMP.mkdir(parents=True, exist_ok=True)
DONE_LOG = HERE / "thook_done.txt"
NEED_THOOK_LOG = HERE / "need_thook.txt"
LIST = HERE / "label_100.txt"
# ----------------------------------------------------------------------------

if not DET_W.exists():
    sys.exit(f"drone_t_hook.pt not found at {DET_W}")
model = YOLO(str(DET_W))
infer_lock = threading.Lock()
io_lock = threading.Lock()
push_lock = threading.Lock()
job_n = [0]

skip = set(l.split("\t")[1] for l in LIST.read_text().splitlines() if "\t" in l) if LIST.exists() else set()
done = set(DONE_LOG.read_text().split()) if DONE_LOG.exists() else set()
counters = {"found": 0, "unfound": 0, "skip_manual": 0, "skip_done": 0, "err": 0}


def bump(k):
    with io_lock:
        counters[k] += 1


def list_ids():
    url = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}/search?api_key={API_KEY}"
    ids, off, total = [], 0, None
    while True:
        r = requests.post(url, json={"limit": 500, "offset": off, "fields": ["id"]}).json()
        res = r.get("results", [])
        total = r.get("total", total)
        if not res:
            break
        ids += [it["id"] for it in res]
        off += len(res)
        if total is not None and off >= total:
            break
    return ids


def process(iid):
    if iid in skip:
        bump("skip_manual"); return
    if iid in done:
        bump("skip_done"); return
    fp, txt = TMP / f"{iid}.jpg", TMP / f"{iid}.txt"
    try:
        fp.write_bytes(requests.get(
            f"https://source.roboflow.com/{OWNER}/{iid}/original.jpg", timeout=30).content)
        with infer_lock:
            r = model(str(fp), conf=DET_CONF, verbose=False)[0]
        cands = [(float(b.conf), b.xywhn[0].tolist()) for b in r.boxes
                 if int(b.cls) == DET_THOOK_ID]
        if not cands:
            bump("unfound")
            with io_lock, open(NEED_THOOK_LOG, "a") as f:
                f.write(iid + "\n")
            return
        cx, cy, w, h = max(cands)[1]   # single highest-confidence T-hook box
        # skeleton has 5 slots: 3 draggable (left/right/middle) + 2 unused (deleted v=0)
        kp = f"{cx-0.3*w} {cy} 2 {cx+0.3*w} {cy} 2 {cx} {cy} 2 0 0 0 0 0 0"
        txt.write_text(f"0 {cx} {cy} {w} {h} {kp}\n")
        with push_lock:
            job_n[0] += 1
            job = f"thook_found_{(job_n[0]-1)//JOB_SIZE + 1:02d}"
            project.save_annotation(annotation_path=str(txt), annotation_labelmap={0: CLASS_NAME},
                                    image_id=iid, job_name=job, annotation_overwrite=True,
                                    num_retry_uploads=3)
        bump("found")
        with io_lock, open(DONE_LOG, "a") as f:
            f.write(iid + "\n")
    except Exception as e:  # noqa: BLE001
        bump("err")
        print("  ERR", iid, repr(e)[:140], flush=True)
    finally:
        fp.unlink(missing_ok=True)
        txt.unlink(missing_ok=True)


rf = Roboflow(api_key=API_KEY)
project = rf.workspace(WORKSPACE).project(PROJECT)


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    ids = [i for i in list_ids() if i not in skip][:limit]
    print(f"Processing {len(ids)} images | skip(manual)={len(skip)} done={len(done)}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(process, i) for i in ids]
        for n, _ in enumerate(as_completed(futs), 1):
            if n % 100 == 0:
                print(f"  {n}/{len(ids)} {counters} {time.time()-t0:.0f}s", flush=True)
    print(f"DONE {counters} in {time.time()-t0:.0f}s", flush=True)
    print(f"thook_found jobs: {(counters['found']+JOB_SIZE-1)//JOB_SIZE}")


if __name__ == "__main__":
    main()
