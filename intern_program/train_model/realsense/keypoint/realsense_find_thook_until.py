"""
Keep scanning images (drone_t_hook + merged ensemble), SKIPPING frames with no
T-hook, until the project has TARGET_TOTAL images with a T-hook box pushed.

Found  -> box + 3 draggable keypoints -> thook_found_NN jobs (<=200 each),
          numbering continues after the highest existing thook_found_NN.
No T-hook -> logged to need_thook.txt and skipped.

Already-found (thook_done.txt), already-empty (need_thook.txt) and your 100
labeled (label_100.txt) images are skipped, so re-running just extends toward
the target. Resumable.

Run:
    conda activate intern_muroranIT_py312
    python realsense_find_thook_until.py          # target 500 total
    python realsense_find_thook_until.py 600       # target 600 total
"""

import os
import sys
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
ENS_CONF = 0.25
JOB_SIZE = 200
WORKERS = 8
MODELS_DIR = Path("/home/mannaja/intern_in_MuroranIT/intern_program/models")

HERE = Path(__file__).resolve().parent
DONE = HERE / "thook_done.txt"
NEED = HERE / "need_thook.txt"
LIST = HERE / "label_100.txt"
TMP = Path("/tmp/thook_find"); TMP.mkdir(parents=True, exist_ok=True)
# ----------------------------------------------------------------------------

# Single model only — the ensemble produced false positives. Use drone_t_hook.pt
# (precise) or switch to realsense_merged.pt by changing DET_MODEL.
DET_MODEL = "drone_t_hook.pt"
model = YOLO(str(MODELS_DIR / DET_MODEL))
infer_lock = threading.Lock()
push_lock = threading.Lock()
io_lock = threading.Lock()
stop = threading.Event()
rf = Roboflow(api_key=API_KEY)
project = rf.workspace(WORKSPACE).project(PROJECT)

job_n = [0]
counters = {"found": 0, "unfound": 0, "err": 0}


def loadset(p):
    return set(p.read_text().split()) if p.exists() else set()


def best_thook(model, fp):
    r = model(str(fp), conf=0.01, verbose=False)[0]
    best = (0.0, None)
    for b in r.boxes:
        if "hook" in model.names[int(b.cls)].lower():
            c = float(b.conf)
            if c > best[0]:
                best = (c, b.xywhn[0].tolist())
    return best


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


def make_process(target_new, job_start):
    def process(iid):
        if stop.is_set():
            return
        fp, txt = TMP / f"{iid}.jpg", TMP / f"{iid}.txt"
        try:
            fp.write_bytes(requests.get(
                f"https://source.roboflow.com/{OWNER}/{iid}/original.jpg", timeout=30).content)
            with infer_lock:
                conf, box = best_thook(model, fp)
            if conf >= ENS_CONF and box:
                cx, cy, w, h = box
                kp = f"{cx-0.3*w} {cy} 2 {cx+0.3*w} {cy} 2 {cx} {cy} 2 0 0 0 0 0 0"
                txt.write_text(f"0 {cx} {cy} {w} {h} {kp}\n")
                with push_lock:
                    if counters["found"] >= target_new:
                        stop.set(); return
                    job_n[0] += 1
                    job = f"thook_found_{job_start + (job_n[0]-1)//JOB_SIZE + 1:02d}"
                    project.save_annotation(annotation_path=str(txt), annotation_labelmap={0: CLASS_NAME},
                                            image_id=iid, job_name=job, annotation_overwrite=True,
                                            num_retry_uploads=3)
                    counters["found"] += 1
                    with open(DONE, "a") as f:
                        f.write(iid + "\n")
                    if counters["found"] >= target_new:
                        stop.set()
            else:
                with io_lock:
                    counters["unfound"] += 1
                    with open(NEED, "a") as f:
                        f.write(iid + "\n")
        except Exception as e:  # noqa: BLE001
            with io_lock:
                counters["err"] += 1
            print("  ERR", iid, repr(e)[:110], flush=True)
        finally:
            fp.unlink(missing_ok=True)
            txt.unlink(missing_ok=True)
    return process


def main():
    target_total = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    done, need, labeled = loadset(DONE), loadset(NEED), set(
        l.split("\t")[1] for l in LIST.read_text().splitlines() if "\t" in l) if LIST.exists() else set()
    skip = done | need | labeled
    existing = len(done)
    target_new = max(0, target_total - existing)

    jobs = project.get_annotation_jobs()["jobs"]
    nums = [int(j["name"].rsplit("_", 1)[1]) for j in jobs
            if j.get("name", "").startswith("thook_found_") and j["name"].rsplit("_", 1)[1].isdigit()]
    job_start = max(nums) if nums else 0

    todo = [i for i in list_ids() if i not in skip]
    print(f"existing found={existing}, target={target_total}, need {target_new} more | "
          f"{len(todo)} candidates | new jobs start at thook_found_{job_start+1:02d}", flush=True)
    if target_new == 0:
        print("Already at target."); return

    process = make_process(target_new, job_start)
    for i in range(0, len(todo), 300):
        if stop.is_set():
            break
        chunk = todo[i:i + 300]
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(as_completed([ex.submit(process, x) for x in chunk]))
        print(f"  scanned ~{i+len(chunk)} | found_new={counters['found']} unfound={counters['unfound']}", flush=True)

    print(f"DONE {counters} | total T-hook images now ~{existing + counters['found']}", flush=True)


if __name__ == "__main__":
    main()
