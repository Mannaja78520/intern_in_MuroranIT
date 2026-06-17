"""
Auto-fix the left/right keypoint SWAP without re-labeling by hand.

For every label it reorders the 3 keypoints to a fixed rule by IMAGE-X:
    id0 = leftmost,  id1 = rightmost,  id2 = middle
So no matter how left/right were labeled (or swapped because the base flipped),
every image ends up consistent. Applies to ALL splits (train/valid/test/export).

Run on the downloaded dataset BEFORE augment_local.py + training:
    conda activate intern_muroranIT_py312
    python normalize_keypoints.py                 # newest download, auto
    python normalize_keypoints.py t-hook_keypointttt-3
"""

import sys
import glob
from pathlib import Path

N_KPTS = 3


def find_ds():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    cands = glob.glob("t-hook_keypointttt-*/") or glob.glob("t-hook_keypoint*-*/")
    if not cands:
        raise SystemExit("pass the dataset folder, e.g. t-hook_keypointttt-3")
    return Path(max(cands, key=lambda p: int(p.rstrip("/").split("-")[-1])))


def fix_line(line):
    p = line.split()
    if len(p) < 5 + N_KPTS * 3:
        return line
    head = p[:5]
    kps = [p[5 + i * 3: 8 + i * 3] for i in range(N_KPTS)]   # each [x, y, v]
    s = sorted(kps, key=lambda k: float(k[0]))               # by x: left -> right
    left, mid, right = s[0], s[1], s[2]
    new = [left, right, mid]                                 # id0=L, id1=R, id2=mid
    return " ".join(head + [v for k in new for v in k])


def main():
    ds = find_ds()
    files = list(ds.rglob("labels/*.txt"))
    if not files:
        raise SystemExit(f"no label files under {ds}")
    changed = 0
    for f in files:
        lines = f.read_text().splitlines()
        new = [fix_line(l) for l in lines if l.strip()]
        out = "\n".join(new) + "\n"
        if out != f.read_text():
            changed += 1
        f.write_text(out)
    print(f"normalized {len(files)} label files ({changed} reordered) in {ds}")
    print("now: python augment_local.py 2   then   python train_keypoint_basic.py")


if __name__ == "__main__":
    main()
