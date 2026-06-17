"""
Local offline augmentation for a YOLO-pose dataset (free替代 Roboflow's paid aug).
Adds motion/Gaussian blur + small rotation + brightness, transforming the BBOX
and KEYPOINTS correctly (via albumentations), and writes N augmented copies of
each TRAIN image. Val/test are left untouched (never augment validation).

Run AFTER you download the dataset:
    conda activate intern_muroranIT_py312
    python augment_local.py t-hook_keypointttt-2          # 2 extra copies/img
    python augment_local.py t-hook_keypointttt-2 3        # 3 extra copies/img

It writes into <dataset>/train/images and /train/labels (or export/* if that's
where the data is). data.yaml is unchanged.
"""

import sys
import glob
from pathlib import Path

import cv2
import numpy as np
import albumentations as A

N_KPTS = 3

# rotation small (large rotation can confuse left/right); strong blur for drone
transform = A.Compose(
    [
        # NO rotation -> keeps the bar angle precise (rotation caused +-10deg tilt).
        A.MotionBlur(blur_limit=(3, 9), p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.6),
    ],
    keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    bbox_params=A.BboxParams(format="yolo", label_fields=["cls"]),
)


def find_split_dir(ds: Path):
    for sub in ["train", "export"]:
        if (ds / sub / "images").is_dir() and any((ds / sub / "labels").glob("*.txt")):
            return ds / sub
    raise SystemExit(f"no train/export images+labels under {ds}")


def parse_label(txt, W, H):
    """Return list of (cls, bbox_yolo[4], kpts_px[[x,y]], vis[]) per object."""
    objs = []
    for line in Path(txt).read_text().split("\n"):
        p = line.split()
        if len(p) < 5 + N_KPTS * 3:
            continue
        cls = int(float(p[0]))
        bbox = [float(x) for x in p[1:5]]            # cx,cy,w,h normalized
        kp_px, vis = [], []
        for i in range(N_KPTS):
            x, y, v = p[5 + i * 3:8 + i * 3]
            kp_px.append([float(x) * W, float(y) * H])
            vis.append(int(float(v)))
        objs.append((cls, bbox, kp_px, vis))
    return objs


def main():
    path_arg = next((a for a in sys.argv[1:] if not a.isdigit()), None)
    copies = next((int(a) for a in sys.argv[1:] if a.isdigit()), 2)  # 2 -> 3x total
    if path_arg:
        ds = Path(path_arg)
    else:
        cands = glob.glob("t-hook_keypointttt-*/") or glob.glob("t-hook_keypoint*-*/")
        if not cands:
            raise SystemExit("pass the dataset folder, e.g. t-hook_keypointttt-2")
        # newest by version NUMBER
        ds = Path(max(cands, key=lambda p: int(p.rstrip("/").split("-")[-1])))

    sp = find_split_dir(ds)
    img_dir, lbl_dir = sp / "images", sp / "labels"
    imgs = [p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg")
            and "_aug" not in p.stem]
    print(f"augmenting {len(imgs)} images x{copies} -> {sp}", flush=True)

    made = 0
    for ip in imgs:
        lp = lbl_dir / (ip.stem + ".txt")
        if not lp.exists():
            continue
        img = cv2.imread(str(ip))
        if img is None:
            continue
        H, W = img.shape[:2]
        objs = parse_label(lp, W, H)
        if not objs:
            continue
        # flatten all objects' keypoints (single t-hook per image expected)
        cls = [o[0] for o in objs]
        bboxes = [o[1] for o in objs]
        kpts = [pt for o in objs for pt in o[2]]
        vis = [v for o in objs for v in o[3]]

        for c in range(copies):
            try:
                t = transform(image=img, bboxes=bboxes, cls=cls, keypoints=kpts)
            except Exception:
                continue
            aug, abox, acls, akp = t["image"], t["bboxes"], t["cls"], t["keypoints"]
            if not abox:
                continue
            stem = f"{ip.stem}_aug{c}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), aug)
            lines = []
            ah, aw = aug.shape[:2]
            for oi, (bb, cc) in enumerate(zip(abox, acls)):
                parts = [str(cc)] + [f"{v:.6f}" for v in bb]
                for k in range(N_KPTS):
                    x, y = akp[oi * N_KPTS + k]
                    v = vis[oi * N_KPTS + k]
                    if v == 0 or not (0 <= x < aw and 0 <= y < ah):
                        parts += ["0", "0", "0"]
                    else:
                        parts += [f"{x/aw:.6f}", f"{y/ah:.6f}", "2"]
                lines.append(" ".join(parts))
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
            made += 1
    print(f"DONE: created {made} augmented images in {img_dir}", flush=True)
    print("Now run: python train_keypoint_basic.py", flush=True)


if __name__ == "__main__":
    main()
