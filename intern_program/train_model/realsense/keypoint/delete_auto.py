"""
Clean t-hook_keypointttt: delete every ANNOTATED image that is NOT one of your
285 hand-labeled keep_final.txt images. Unannotated images are left alone.

A hard guard skips keep_final.txt, so your hand-labeled data can never be
deleted. A sanity range aborts if the delete count looks wrong.
"""

import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from roboflow import Roboflow

API_KEY = "RV66efGRV1dBEXPMeWFX"
PROJECT = "t-hook_keypointttt"
HERE = Path(__file__).resolve().parent

KEEP = set(x for x in (HERE / "keep_final.txt").read_text().split() if x)
rf = Roboflow(api_key=API_KEY)
project = rf.workspace("i-a").project(PROJECT)
lock = threading.Lock()
to_delete = []
scanned = [0]


def list_ids():
    url = f"https://api.roboflow.com/i-a/{PROJECT}/search?api_key={API_KEY}"
    ids, off, total = [], 0, None
    while True:
        r = requests.post(url, json={"limit": 500, "offset": off, "fields": ["id"]}).json()
        res = r.get("results", [])
        total = r.get("total", total)
        if not res:
            break
        ids += [it["id"] for it in res]
        off += len(res)
        if off >= total:
            break
    return ids


def check(iid):
    if iid in KEEP:           # hard guard: never delete hand-labeled
        return
    try:
        ann = project.image(iid).get("annotation") or {}
        if ann.get("boxes"):
            with lock:
                to_delete.append(iid)
    except Exception:
        pass
    with lock:
        scanned[0] += 1
        if scanned[0] % 1000 == 0:
            print(f"  scanned {scanned[0]} | to_delete={len(to_delete)}", flush=True)


def main():
    ids = list_ids()
    targets = [i for i in ids if i not in KEEP]
    print(f"total={len(ids)} keep={len(KEEP)} to_scan={len(targets)}", flush=True)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(as_completed([ex.submit(check, i) for i in targets]))

    assert not (set(to_delete) & KEEP), "SAFETY FAIL: keep id in delete list"
    (HERE / "delete_list.txt").write_text("\n".join(to_delete) + "\n")
    print(f"annotated auto images to delete: {len(to_delete)}", flush=True)

    if not (2000 <= len(to_delete) <= 7000):
        print("ABORT: delete count outside expected range; not deleting.", flush=True)
        return

    print("Deleting ...", flush=True)
    for i in range(0, len(to_delete), 100):
        try:
            project.delete_images(to_delete[i:i + 100])
        except Exception as e:  # noqa: BLE001
            print("  del err", repr(e)[:100], flush=True)
        if i % 1000 == 0:
            print(f"  deleted ~{i}", flush=True)
    print(f"DONE deleted {len(to_delete)}", flush=True)


if __name__ == "__main__":
    main()
