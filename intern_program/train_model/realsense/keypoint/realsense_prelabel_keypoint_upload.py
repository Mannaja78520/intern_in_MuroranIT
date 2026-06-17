"""
Pre-label T-hook BOXES with the trained detection model and upload them to the
Roboflow keypoint project, so you only have to place the 2 bar keypoints by hand.

Why this instead of deploying the model: Roboflow refuses to attach a detection
model to a keypoint (pose) project, so Label Assist is not possible. Instead we
run the model locally, write YOLO-pose label files (box + 2 unplaced keypoints,
visibility 0), and upload image + label together.

Run:
    conda activate intern_muroranIT_py312
    python realsense_prelabel_keypoint_upload.py            # test: LIMIT images
    python realsense_prelabel_keypoint_upload.py 300        # upload first 300

SECURITY: regenerate this API key in Roboflow when done (it is in git + chat).
"""

import os
import sys
import glob
from pathlib import Path

from roboflow import Roboflow
from ultralytics import YOLO

# --- config -----------------------------------------------------------------
API_KEY = os.environ.get("ROBOFLOW_API_KEY", "RV66efGRV1dBEXPMeWFX")
WORKSPACE = "i-a"
PROJECT = "t-hook_keypoint"
CLASS_NAME = "t-hook-keypoint"          # the keypoint project's class
THOOK_CLASS_ID = 1                      # 'muroranIT_t-hook' in the detection model
CONF = 0.5                              # min confidence for a T-hook box

HERE = Path(__file__).resolve().parent
MODEL_W = HERE / "runs" / "detect" / "train-6" / "weights" / "drone_t_hook.pt"
SOURCE_DIR = HERE / "t-hook_crazyfile-drone-1" / "train" / "images"
OUT_LABELS = HERE / "prelabels"
BATCH_NAME = "prelabeled_boxes"
DEFAULT_LIMIT = 5                       # small test batch by default
# ----------------------------------------------------------------------------


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LIMIT
    model = YOLO(str(MODEL_W))
    rf = Roboflow(api_key=API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    OUT_LABELS.mkdir(exist_ok=True)

    images = sorted(glob.glob(str(SOURCE_DIR / "*.jpg")))[:limit]
    print(f"Pre-labeling + uploading {len(images)} images to {WORKSPACE}/{PROJECT} ...")

    uploaded = skipped = failed = 0
    for img in images:
        r = model(img, verbose=False)[0]
        lines = []
        for box in r.boxes:
            if int(box.cls) != THOOK_CLASS_ID or float(box.conf) < CONF:
                continue
            cx, cy, w, h = box.xywhn[0].tolist()
            # box + 2 placeholder keypoints (visibility 0 = not placed yet)
            lines.append(f"0 {cx} {cy} {w} {h} {cx} {cy} 0 {cx} {cy} 0")
        if not lines:
            skipped += 1
            print("  no T-hook, skipped:", Path(img).name)
            continue

        txt = OUT_LABELS / (Path(img).stem + ".txt")
        txt.write_text("\n".join(lines) + "\n")
        try:
            res = project.upload(
                image_path=img,
                annotation_path=str(txt),
                annotation_labelmap={0: CLASS_NAME},
                split="train",
                batch_name=BATCH_NAME,
                num_retry_uploads=2,
            )
            uploaded += 1
            print("  uploaded:", Path(img).name, "->", res)
        except Exception as e:  # noqa: BLE001 - report and continue
            failed += 1
            print("  FAILED:", Path(img).name, "->", repr(e))

    print(f"\nDone. uploaded={uploaded} skipped(no T-hook)={skipped} failed={failed}")
    print("Check the project in Roboflow -> Annotate to confirm the boxes imported.")


if __name__ == "__main__":
    main()
