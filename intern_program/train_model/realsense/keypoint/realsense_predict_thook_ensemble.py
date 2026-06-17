"""
Ensemble pass: run drone_t_hook.pt + realsense_merged.pt on the images that the
single drone model MISSED (need_thook.txt), and recover any T-hook either model
finds. Recovered images get box + 3 draggable keypoints pushed into
thook_ensemble_NN jobs (<=200 each); need_thook.txt is rewritten to the images
still without a T-hook.

Run:
    conda activate intern_muroranIT_py312
    python realsense_predict_thook_ensemble.py
"""

import os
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
NEED = HERE / "need_thook.txt"
DONE = HERE / "thook_done.txt"
TMP = Path("/tmp/thook_ens"); TMP.mkdir(parents=True, exist_ok=True)
# ----------------------------------------------------------------------------

drone = YOLO(str(MODELS_DIR / "drone_t_hook.pt"))
merged = YOLO(str(MODELS_DIR / "realsense_merged.pt"))
infer_lock = threading.Lock()
push_lock = threading.Lock()
io_lock = threading.Lock()
job_n = [0]
rf = Roboflow(api_key=API_KEY)
project = rf.workspace(WORKSPACE).project(PROJECT)

still_unfound, recovered = [], []
counters = {"recovered": 0, "still_unfound": 0, "err": 0}


def best_thook(model, fp):
    """Highest-confidence T-hook box from a model: (conf, [cx,cy,w,h]) normalized."""
    r = model(str(fp), conf=0.01, verbose=False)[0]
    best = (0.0, None)
    for b in r.boxes:
        if "hook" in model.names[int(b.cls)].lower():
            c = float(b.conf)
            if c > best[0]:
                best = (c, b.xywhn[0].tolist())
    return best


def process(iid):
    fp, txt = TMP / f"{iid}.jpg", TMP / f"{iid}.txt"
    try:
        fp.write_bytes(requests.get(
            f"https://source.roboflow.com/{OWNER}/{iid}/original.jpg", timeout=30).content)
        with infer_lock:
            cd, cm = best_thook(drone, fp), best_thook(merged, fp)
        conf, box = cd if cd[0] >= cm[0] else cm   # best across both models
        if conf >= ENS_CONF and box:
            cx, cy, w, h = box
            kp = f"{cx-0.3*w} {cy} 2 {cx+0.3*w} {cy} 2 {cx} {cy} 2 0 0 0 0 0 0"
            txt.write_text(f"0 {cx} {cy} {w} {h} {kp}\n")
            with push_lock:
                job_n[0] += 1
                job = f"thook_ensemble_{(job_n[0]-1)//JOB_SIZE + 1:02d}"
                project.save_annotation(annotation_path=str(txt), annotation_labelmap={0: CLASS_NAME},
                                        image_id=iid, job_name=job, annotation_overwrite=True,
                                        num_retry_uploads=3)
            with io_lock:
                counters["recovered"] += 1
                recovered.append(iid)
        else:
            with io_lock:
                counters["still_unfound"] += 1
                still_unfound.append(iid)
    except Exception as e:  # noqa: BLE001
        with io_lock:
            counters["err"] += 1
        print("  ERR", iid, repr(e)[:120], flush=True)
    finally:
        fp.unlink(missing_ok=True)
        txt.unlink(missing_ok=True)


def main():
    ids = NEED.read_text().split() if NEED.exists() else []
    print(f"Ensemble on {len(ids)} drone-missed images ...", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(as_completed([ex.submit(process, i) for i in ids]))
    NEED.write_text("\n".join(still_unfound) + ("\n" if still_unfound else ""))
    with open(DONE, "a") as f:
        for i in recovered:
            f.write(i + "\n")
    print(f"DONE {counters}", flush=True)
    print(f"thook_ensemble jobs: {(counters['recovered']+JOB_SIZE-1)//JOB_SIZE}")


if __name__ == "__main__":
    main()
