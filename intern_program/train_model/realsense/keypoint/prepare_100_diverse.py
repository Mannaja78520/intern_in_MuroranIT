"""
Re-prepare the 100 diverse images listed in label_100.txt: push a clean T-hook
box + 2 DRAGGABLE keypoints (visibility 2, offset left/right) onto each, so they
are ready for you to drag the bar ends in Roboflow.

Run:
    conda activate intern_muroranIT_py312
    python prepare_100_diverse.py
"""

import os
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from roboflow import Roboflow
from ultralytics import YOLO

API_KEY = os.environ.get("ROBOFLOW_API_KEY", "RV66efGRV1dBEXPMeWFX")
WORKSPACE, PROJECT = "i-a", "t-hook_keypoint"
OWNER = "Aj1VP1jX1aMKUwLXUrxprL6Hzua2"
CLASS_NAME = "t-hook-keypoint"
THOOK_CLASS_ID, CONF, WORKERS = 1, 0.5, 8

HERE = Path(__file__).resolve().parent
MODEL_W = HERE / "runs" / "detect" / "train-6" / "weights" / "drone_t_hook.pt"
LIST = HERE / "label_100.txt"
TMP = Path("/tmp/prep100"); TMP.mkdir(parents=True, exist_ok=True)

model = YOLO(str(MODEL_W))
lock = threading.Lock()
rf = Roboflow(api_key=API_KEY)
project = rf.workspace(WORKSPACE).project(PROJECT)
counts = {"ok": 0, "no_thook": 0, "err": 0}


def process(line: str) -> None:
    name, iid = line.split("\t")
    fp, txt = TMP / f"{iid}.jpg", TMP / f"{iid}.txt"
    try:
        fp.write_bytes(requests.get(
            f"https://source.roboflow.com/{OWNER}/{iid}/original.jpg", timeout=30).content)
        with lock:
            res = model(str(fp), verbose=False)[0]
        lines = []
        for b in res.boxes:
            if int(b.cls) == THOOK_CLASS_ID and float(b.conf) >= CONF:
                cx, cy, w, h = b.xywhn[0].tolist()
                x1, x2 = cx - 0.25 * w, cx + 0.25 * w
                lines.append(f"0 {cx} {cy} {w} {h} {x1} {cy} 2 {x2} {cy} 2")
        if not lines:
            counts["no_thook"] += 1
            return
        txt.write_text("\n".join(lines) + "\n")
        project.save_annotation(annotation_path=str(txt),
                                annotation_labelmap={0: CLASS_NAME},
                                image_id=iid, annotation_overwrite=True,
                                num_retry_uploads=3)
        counts["ok"] += 1
    except Exception as e:  # noqa: BLE001
        counts["err"] += 1
        print("  ERR", name, repr(e)[:120], flush=True)
    finally:
        fp.unlink(missing_ok=True)
        txt.unlink(missing_ok=True)


def main() -> None:
    lines = [l for l in LIST.read_text().splitlines() if "\t" in l]
    print(f"Re-preparing {len(lines)} diverse images ...", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(as_completed([ex.submit(process, l) for l in lines]))
    print("DONE", counts, flush=True)


if __name__ == "__main__":
    main()
