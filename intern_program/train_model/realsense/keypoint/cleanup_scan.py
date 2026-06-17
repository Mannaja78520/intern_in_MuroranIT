"""
Phase 1 of cleanup: scan every image I auto-pushed to (from the push-logs),
classify each as KEEP (hand-labeled) or DELETE (auto placeholder), and write the
two id lists. NOTHING is deleted here — review the counts first.

KEEP rule (safe): a box has 3 PLACED keypoints that are NOT all at box-center-y
(i.e. you dragged them onto the bar). Everything else (placeholder keypoints all
at center-y, boxes with no/﹤3 placed keypoints, no annotation) -> DELETE.
"""

import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from roboflow import Roboflow

API_KEY = "RV66efGRV1dBEXPMeWFX"
HERE = Path(__file__).resolve().parent
LOGS = ["prelabel_done.txt", "thook_done.txt", "predict_done.txt", "label_100.txt"]

rf = Roboflow(api_key=API_KEY)
project = rf.workspace("i-a").project("t-hook_keypoint")
lock = threading.Lock()
keep, delete = [], []
n_done = [0]


def loadset(name):
    p = HERE / name
    if not p.exists():
        return set()
    out = set()
    for line in p.read_text().splitlines():
        out.add(line.split("\t")[0] if "\t" in line else line.strip())
    return {x for x in out if x}


def classify(ann):
    for b in ann.get("boxes", []):
        kpts = [k for k in b.get("keypoints", []) if not k.get("deleted")]
        if len(kpts) < 3:
            return "delete"
        by, bh = float(b["y"]), float(b["height"])
        if all(abs(float(k["y"]) - by) < 0.05 * bh for k in kpts):
            return "delete"          # all keypoints at box-center-y = placeholder
        return "keep"                # 3 dragged keypoints = hand-labeled
    return "delete"


def scan(iid):
    try:
        ann = project.image(iid).get("annotation")
        verdict = classify(ann) if ann else "delete"
    except Exception:
        verdict = "skip"
    with lock:
        (keep if verdict == "keep" else delete if verdict == "delete" else []).append(iid)
        n_done[0] += 1
        if n_done[0] % 1000 == 0:
            print(f"  scanned {n_done[0]} | keep={len(keep)} delete={len(delete)}", flush=True)


def main():
    cands = set()
    for name in LOGS:
        cands |= loadset(name)
    cands = list(cands)
    print(f"Candidate annotated images: {len(cands)}", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(as_completed([ex.submit(scan, i) for i in cands]))
    (HERE / "keep_ids.txt").write_text("\n".join(keep) + "\n")
    (HERE / "delete_ids.txt").write_text("\n".join(delete) + "\n")
    print(f"DONE  KEEP={len(keep)}  DELETE={len(delete)}", flush=True)
    print("wrote keep_ids.txt / delete_ids.txt", flush=True)


if __name__ == "__main__":
    main()
