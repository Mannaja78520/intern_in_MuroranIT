"""Run thook_keypoint_v2-2 pose model over every image in t-hook_keypointttt-2-2.

Writes annotated images to predictions_v2-2/<split>/ (original filenames kept)
and a CSV of the raw keypoint/box values to predictions_v2-2/predictions.csv.
"""

import csv
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "t-hook_keypointttt-2-2"
WEIGHTS = ROOT / "runs/pose/runs/pose/thook_keypoint_v2-2/weights/best.pt"
OUT = ROOT / "predictions_v2-2"
SPLITS = ["train", "valid", "test"]
KPT_NAMES = ["L", "R", "M"]
CONF = 0.25
BATCH = 8

device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO(str(WEIGHTS))

OUT.mkdir(exist_ok=True)
csv_path = OUT / "predictions.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    header = ["split", "image", "det_idx", "conf", "x1", "y1", "x2", "y2"]
    for n in KPT_NAMES:
        header += [f"{n}_x", f"{n}_y", f"{n}_conf"]
    writer.writerow(header)

    for split in SPLITS:
        img_dir = DATASET / split / "images"
        out_dir = OUT / split
        out_dir.mkdir(parents=True, exist_ok=True)
        images = sorted(
            p for p in img_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        n_det = 0
        n_empty = 0

        # predict in small chunks: a whole list source is loaded as one batch
        # and blows up GPU memory on thousands of images.
        def chunked_results():
            for i in range(0, len(images), BATCH):
                chunk = images[i:i + BATCH]
                res = model.predict(
                    [str(p) for p in chunk],
                    conf=CONF,
                    device=device,
                    save=False,
                    verbose=False,
                )
                yield from zip(chunk, res)

        for src, res in chunked_results():
            cv2.imwrite(str(out_dir / src.name), res.plot())

            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                n_empty += 1
                writer.writerow([split, src.name, -1, "", "", "", "", ""] + [""] * 9)
                continue
            kpts = res.keypoints
            for j in range(len(boxes)):
                n_det += 1
                x1, y1, x2, y2 = boxes.xyxy[j].tolist()
                row = [split, src.name, j, round(float(boxes.conf[j]), 4),
                       round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
                xy = kpts.xy[j].tolist()
                kconf = (kpts.conf[j].tolist()
                         if kpts.conf is not None else [None] * len(xy))
                for k in range(len(KPT_NAMES)):
                    if k < len(xy):
                        row += [round(xy[k][0], 2), round(xy[k][1], 2),
                                round(float(kconf[k]), 4) if kconf[k] is not None else ""]
                    else:
                        row += ["", "", ""]
                writer.writerow(row)

        print(f"{split}: {len(images)} images, {n_det} detections, "
              f"{n_empty} with no detection")

print(f"\nannotated images -> {OUT}")
print(f"csv -> {csv_path}")
