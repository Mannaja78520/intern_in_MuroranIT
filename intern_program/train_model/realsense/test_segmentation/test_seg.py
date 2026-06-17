"""
Test / evaluate a trained YOLO-seg cable+t-hook model.

Two things happen:
  1. Quantitative: run model.val() on the dataset's `test` split and print
     mask + box mAP (skipped if the split has no labels).
  2. Qualitative: run prediction on the source image (default: frame_000545.png
     in this folder, override with --source folder/image) and save the mask
     overlays to test_predict_seg/.

Usage:
    conda activate intern_muroranIT_py312
    python test_seg.py                                  # default best.pt + test split
    python test_seg.py --weights runs/segment/cable_thook_seg/weights/best.pt
    python test_seg.py --source ../realsense/couple_of_image --no-metrics
    python test_seg.py --conf 0.4
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = HERE / "runs" / "segment" / "cable_thook_seg" / "weights" / "best.pt"
DATA = HERE / "cable-seg-yolo" / "data.yaml"
DEFAULT_SOURCE = HERE / "frame_000545.png"  # single test image in this folder


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Test a YOLO-seg cable/t-hook model")
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS),
                   help="path to trained .pt (default: best.pt of the standard run)")
    p.add_argument("--data", default=str(DATA), help="data.yaml for metric eval")
    p.add_argument("--source", default=str(DEFAULT_SOURCE),
                   help="image file or folder to visualize predictions on")
    p.add_argument("--outdir", default=str(HERE / "test_predict_seg"))
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=0, help="GPU index or 'cpu'")
    p.add_argument("--no-metrics", action="store_true",
                   help="skip model.val(), only save prediction overlays")
    return p.parse_args()


def run_metrics(model: YOLO, data: str, imgsz: int, device) -> None:
    print("=== Metrics on test split ===")
    try:
        m = model.val(data=data, split="test", imgsz=imgsz, device=device)
        print(f"  mask mAP50    : {m.seg.map50:.4f}")
        print(f"  mask mAP50-95 : {m.seg.map:.4f}")
        print(f"  box  mAP50    : {m.box.map50:.4f}")
        print(f"  box  mAP50-95 : {m.box.map:.4f}")
    except Exception as e:  # e.g. test split has no labels
        print(f"  [skipped] could not evaluate test split: {e}")


def run_predictions(model: YOLO, source: str, outdir: Path, conf: float,
                    imgsz: int, device) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    src = Path(source)
    if src.is_dir():
        images = sorted(p for p in src.rglob("*")
                        if p.suffix.lower() in exts and not p.stem.endswith("_mask"))
    else:
        images = [src]

    print(f"\n=== Predictions ({len(images)} image(s)) -> {outdir} ===")
    for img_path in images:
        results = model(str(img_path), conf=conf, imgsz=imgsz, device=device, verbose=False)
        for r in results:
            overlay = r.plot()  # draws masks + boxes + labels
            n = 0 if r.masks is None else len(r.masks)
            cv2.putText(overlay, f"{img_path.name}  ({n} masks)", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            save_path = outdir / f"pred_{img_path.stem}.jpg"
            cv2.imwrite(str(save_path), overlay)
            print(f"  {img_path.name}: {n} masks -> {save_path.name}")


def main() -> None:
    args = parse_args()
    if not Path(args.weights).exists():
        raise SystemExit(
            f"Weights not found: {args.weights}\n"
            f"Train first with: python train_seg.py"
        )

    model = YOLO(args.weights)
    if not args.no_metrics:
        run_metrics(model, args.data, args.imgsz, args.device)
    run_predictions(model, args.source, Path(args.outdir), args.conf,
                    args.imgsz, args.device)


if __name__ == "__main__":
    main()
