"""
Train a YOLO instance-segmentation model on the cable / t-hook dataset.

Run convert_masks_to_yolo.py first to produce cable-seg-yolo/data.yaml, then:

    conda activate intern_muroranIT_py312
    python train_seg.py                 # full run (100 epochs)
    python train_seg.py --epochs 2      # quick smoke test
    python train_seg.py --model yolo26s-seg.pt --batch 8

The dataset is tiny (14 train images), so we lean on a pretrained backbone and
augmentation to fight overfitting. Mosaic is turned off in the last epochs by
ultralytics' `close_mosaic` so the model finishes on clean images.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
DATA = HERE / "cable-seg-yolo" / "data.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train YOLO-seg on cable/t-hook masks")
    p.add_argument("--model", default="yolo26n-seg.pt",
                   help="pretrained seg checkpoint (n/s/m/l/x) or a .yaml")
    p.add_argument("--data", default=str(DATA), help="path to data.yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default=0, help="GPU index or 'cpu'")
    p.add_argument("--name", default="cable_thook_seg", help="run name under runs/segment")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not Path(args.data).exists():
        raise SystemExit(
            f"{args.data} not found. Run convert_masks_to_yolo.py first."
        )

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
        patience=30,            # early stop if val mAP plateaus
        close_mosaic=10,        # disable mosaic for the final 10 epochs
        # --- augmentation: heavy, because only 14 training images ---
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, translate=0.1, scale=0.5, fliplr=0.5, flipud=0.0,
        mosaic=1.0,
    )

    # Report validation metrics on the best weights.
    metrics = model.val(data=args.data)
    print("\nValidation results (best weights):")
    print(f"  mask mAP50    : {metrics.seg.map50:.4f}")
    print(f"  mask mAP50-95 : {metrics.seg.map:.4f}")
    print(f"  box  mAP50    : {metrics.box.map50:.4f}")
    print(f"Best weights: {model.trainer.best}")


if __name__ == "__main__":
    main()
