"""
Step 4: run the trained pose model on every project image and push results back
into Roboflow, organized into jobs of <=200 images so they're easy to review.

Per image (your 100 hand-labeled images in label_100.txt are skipped):
  1. trained POSE model finds T-hook + 3 keypoints
        -> push box + 3 keypoints   into jobs  keypoints_part_NN
  2. else drone_t_hook.pt finds the T-hook box (keypoints couldn't be found)
        -> push box only (keypoints unplaced) into jobs  need_keypoints_part_NN
  3. else no T-hook found at all
        -> can't push an empty annotation via API; ID logged to need_thook.txt
           (these stay unannotated in their current job for you to box by hand)

Each job holds at most JOB_SIZE (200) images. Resumable via predict_done.txt.

Run (after training):
    conda activate intern_muroranIT_py312
    python realsense_predict_push_keypoint.py 40    # test on 40
    python realsense_predict_push_keypoint.py        # all images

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
N_KPTS = 3
POSE_CONF = 0.40        # trained pose model: T-hook detection confidence
DET_CONF = 0.50         # drone_t_hook fallback confidence
DET_THOOK_ID = 1        # 'muroranIT_t-hook' class in drone_t_hook.pt
JOB_SIZE = 200          # max images per Roboflow job
WORKERS = 8

HERE = Path(__file__).resolve().parent
POSE_W = HERE / "runs" / "pose" / "thook_keypoint" / "weights" / "best.pt"
DET_W = HERE / "runs" / "detect" / "train-6" / "weights" / "drone_t_hook.pt"
TMP = Path("/tmp/thook_predict"); TMP.mkdir(parents=True, exist_ok=True)
DONE_LOG = HERE / "predict_done.txt"
NEED_THOOK_LOG = HERE / "need_thook.txt"
LIST = HERE / "label_100.txt"
# ----------------------------------------------------------------------------

if not POSE_W.exists():
    sys.exit(f"Trained pose model not found: {POSE_W}\nRun realsense_train_keypoint.py first.")

pose_model = YOLO(str(POSE_W))
det_model = YOLO(str(DET_W))
infer_lock = threading.Lock()
io_lock = threading.Lock()
job_lock = threading.Lock()
push_lock = threading.Lock()   # serialize pushes so same-named jobs don't race
rf = Roboflow(api_key=API_KEY)
project = rf.workspace(WORKSPACE).project(PROJECT)

skip = set(l.split("\t")[1] for l in LIST.read_text().splitlines() if "\t" in l)
done = set(DONE_LOG.read_text().split()) if DONE_LOG.exists() else set()
job_count = {"keypoints": 0, "need_keypoints": 0}
counters = {"keypoints": 0, "need_keypoints": 0, "need_thook": 0,
            "skip_manual": 0, "skip_done": 0, "err": 0}


def bump(k):
    with io_lock:
        counters[k] += 1


JOB_PREFIX = {"keypoints": "pred_kp", "need_keypoints": "need_kp"}


def next_job(cat: str) -> str:
    """Return the current job name for a category, capped at JOB_SIZE images."""
    with job_lock:
        job_count[cat] += 1
        idx = (job_count[cat] - 1) // JOB_SIZE + 1
        return f"{JOB_PREFIX[cat]}_{idx:02d}"


def list_ids():
    url = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}/search?api_key={API_KEY}"
    ids, offset, total = [], 0, None
    while True:
        r = requests.post(url, json={"limit": 500, "offset": offset,
                                     "fields": ["id"]}).json()
        res = r.get("results", [])
        total = r.get("total", total)
        if not res:
            break
        ids += [it["id"] for it in res]
        offset += len(res)
        if total is not None and offset >= total:
            break
    return ids


def push(iid, txt, cat):
    # serialized so the first push to a new job name creates it before others append
    with push_lock:
        job = next_job(cat)
        project.save_annotation(annotation_path=str(txt), annotation_labelmap={0: CLASS_NAME},
                                image_id=iid, job_name=job, annotation_overwrite=True,
                                num_retry_uploads=3)
    bump(cat)
    with io_lock, open(DONE_LOG, "a") as f:
        f.write(iid + "\n")


def process(iid):
    if iid in skip:
        bump("skip_manual"); return
    if iid in done:
        bump("skip_done"); return
    fp, txt = TMP / f"{iid}.jpg", TMP / f"{iid}.txt"
    try:
        fp.write_bytes(requests.get(
            f"https://source.roboflow.com/{OWNER}/{iid}/original.jpg", timeout=30).content)

        # 1) trained pose model -> box + 3 keypoints
        with infer_lock:
            pr = pose_model(str(fp), conf=POSE_CONF, verbose=False)[0]
        if pr.boxes is not None and len(pr.boxes) and pr.keypoints is not None:
            lines = []
            for i in range(len(pr.boxes)):
                cx, cy, w, h = pr.boxes.xywhn[i].tolist()
                kp = pr.keypoints.xyn[i].tolist()
                if len(kp) < N_KPTS:
                    continue
                parts = [f"{cx} {cy} {w} {h}"] + [f"{x} {y} 2" for x, y in kp[:N_KPTS]]
                lines.append("0 " + " ".join(parts))
            if lines:
                txt.write_text("\n".join(lines) + "\n")
                push(iid, txt, "keypoints"); return

        # 2) fallback: drone_t_hook box only (keypoints unplaced, v=0)
        with infer_lock:
            dr = det_model(str(fp), conf=DET_CONF, verbose=False)[0]
        lines = []
        for b in dr.boxes:
            if int(b.cls) == DET_THOOK_ID:
                cx, cy, w, h = b.xywhn[0].tolist()
                kp = " ".join([f"{cx} {cy} 0"] * N_KPTS)
                lines.append(f"0 {cx} {cy} {w} {h} {kp}")
        if lines:
            txt.write_text("\n".join(lines) + "\n")
            push(iid, txt, "need_keypoints"); return

        # 3) no T-hook at all -> can't push empty annotation
        bump("need_thook")
        with io_lock, open(NEED_THOOK_LOG, "a") as f:
            f.write(iid + "\n")
    except Exception as e:  # noqa: BLE001
        bump("err")
        print("  ERR", iid, repr(e)[:140], flush=True)
    finally:
        fp.unlink(missing_ok=True)
        txt.unlink(missing_ok=True)


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    ids = list_ids()
    if limit:
        ids = ids[:limit]
    print(f"Images: {len(ids)} | skip(manual): {len(skip)} | done: {len(done)}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(process, i) for i in ids]
        for n, _ in enumerate(as_completed(futs), 1):
            if n % 200 == 0:
                print(f"  {n}/{len(ids)} {counters} {time.time()-t0:.0f}s", flush=True)
    print(f"DONE {counters} in {time.time()-t0:.0f}s", flush=True)
    print(f"jobs created: keypoints={ (job_count['keypoints']+JOB_SIZE-1)//JOB_SIZE }, "
          f"need_keypoints={ (job_count['need_keypoints']+JOB_SIZE-1)//JOB_SIZE }")


if __name__ == "__main__":
    main()
