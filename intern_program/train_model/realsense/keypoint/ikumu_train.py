"""
Train a YOLOv8-Pose model for the T-hook L/R/M keypoints.

Dataset:
    Roboflow workspace: i-a
    Roboflow project: t-hook_keypointttt-2
    Dataset version: 2
    Export format: yolov8

Expected keypoint order:
    0 = L
    1 = R
    2 = M

Setup:
    pip install -U ultralytics roboflow pyyaml torch

Usage:
    1. Paste the Roboflow API key into ROBOFLOW_API_KEY below.
    2. Run: python train_t_hook_pose_v2.py

Final output:
    trained_models/t_hook_pose_v2_best.pt
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import torch
import yaml
from roboflow import Roboflow
from ultralytics import YOLO


# ============================================================================
# EDIT ONLY THIS VALUE
# ============================================================================
ROBOFLOW_API_KEY = "RV66efGRV1dBEXPMeWFX"


# ============================================================================
# Dataset configuration
# ============================================================================
ROBOFLOW_WORKSPACE = "i-a"
ROBOFLOW_PROJECT = "t-hook_keypointttt-2"
ROBOFLOW_VERSION = 2
ROBOFLOW_FORMAT = "yolov8"

EXPECTED_KEYPOINT_NAMES = ["L", "R", "M"]
EXPECTED_FLIP_INDEX = [1, 0, 2]


# ============================================================================
# Training configuration
# ============================================================================
# YOLOv8s-Pose provides a good accuracy/speed balance on a GPU.
BASE_MODEL = "yolov8s-pose.pt"
IMAGE_SIZE = 640
MAX_EPOCHS = 150
PATIENCE = 30
SEED = 42

# Automatic batching on CUDA; conservative batching on CPU.
GPU_BATCH = -1
CPU_BATCH = 8

# Windows is most reliable with workers=0. Linux can safely use more workers.
WINDOWS_WORKERS = 0
LINUX_WORKERS = min(8, max(2, (os.cpu_count() or 4) // 2))

# Conservative augmentation. The dataset already contains real viewpoint
# variation. Horizontal flip remains disabled to protect L/R semantics.
FLIP_LR = 0.0
FLIP_UD = 0.0
DEGREES = 5.0
TRANSLATE = 0.05
SCALE = 0.20
SHEAR = 0.0
PERSPECTIVE = 0.0001
MOSAIC = 0.0
MIXUP = 0.0
HSV_H = 0.01
HSV_S = 0.10
HSV_V = 0.10

SCRIPT_DIR = Path(__file__).resolve().parent
DOWNLOAD_ROOT = SCRIPT_DIR / "roboflow_dataset_v2"
RUNS_ROOT = SCRIPT_DIR / "pose_training_results_v2"
FINAL_MODEL_DIR = SCRIPT_DIR / "trained_models"
RUN_NAME = "t_hook_pose_v2_yolov8s_640"
FINAL_MODEL_PATH = FINAL_MODEL_DIR / "t_hook_pose_v2_best.pt"


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def get_api_key() -> str:
    key = ROBOFLOW_API_KEY.strip()
    if not key:
        raise RuntimeError(
            "Please paste a valid Roboflow API key into ROBOFLOW_API_KEY "
            "near the top of this script."
        )
    return key


def normalize_class_names(names):
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    if isinstance(names, list):
        return {index: str(value) for index, value in enumerate(names)}
    raise ValueError(f"Unsupported class-name format: {type(names).__name__}")


def validate_and_patch_data_yaml(yaml_path: Path) -> dict:
    """Validate the Pose metadata and safely correct flip_idx."""
    if not yaml_path.is_file():
        raise FileNotFoundError(f"data.yaml was not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError("data.yaml is empty or invalid.")

    missing = [key for key in ("train", "val", "names") if key not in data]
    if missing:
        raise ValueError(f"Missing required data.yaml entries: {missing}")

    keypoint_shape = data.get("kpt_shape")
    if not keypoint_shape or len(keypoint_shape) != 2:
        raise ValueError(
            "kpt_shape is missing. Export the Roboflow dataset as YOLOv8 Pose."
        )

    number_of_keypoints = int(keypoint_shape[0])
    keypoint_dimensions = int(keypoint_shape[1])
    if number_of_keypoints != 3 or keypoint_dimensions not in (2, 3):
        raise ValueError(
            "Expected kpt_shape [3, 2] or [3, 3], "
            f"but received {keypoint_shape}."
        )

    exported_keypoint_names = data.get("kpt_names")
    if exported_keypoint_names:
        names = exported_keypoint_names.get(
            0, exported_keypoint_names.get("0", [])
        )
        if list(names) != EXPECTED_KEYPOINT_NAMES:
            raise ValueError(
                f"Unexpected keypoint order: {list(names)}. "
                f"Expected {EXPECTED_KEYPOINT_NAMES}."
            )
    else:
        data["kpt_names"] = {0: EXPECTED_KEYPOINT_NAMES}

    data["names"] = normalize_class_names(data["names"])

    old_flip_index = data.get("flip_idx")
    data["flip_idx"] = EXPECTED_FLIP_INDEX
    if old_flip_index != EXPECTED_FLIP_INDEX:
        print(
            f"[INFO] Corrected flip_idx from {old_flip_index} "
            f"to {EXPECTED_FLIP_INDEX}."
        )

    with yaml_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, allow_unicode=True, sort_keys=False)

    print(f"[INFO] data.yaml: {yaml_path}")
    print(f"[INFO] classes: {data['names']}")
    print(f"[INFO] keypoint shape: {data['kpt_shape']}")
    print(f"[INFO] keypoint order: {EXPECTED_KEYPOINT_NAMES}")
    print(f"[INFO] flip index metadata: {data['flip_idx']}")
    return data


def find_split_directory(root: Path, split: str, kind: str) -> Path | None:
    aliases = [split]
    if split == "val":
        aliases.append("valid")

    candidates = []
    for alias in aliases:
        candidates.extend((root / alias / kind, root / kind / alias))

    return next((path for path in candidates if path.is_dir()), None)


def inspect_dataset(root: Path) -> None:
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    total_images = 0
    total_labels = 0

    for split in ("train", "val", "test"):
        image_directory = find_split_directory(root, split, "images")
        label_directory = find_split_directory(root, split, "labels")

        image_count = 0
        label_count = 0
        if image_directory:
            image_count = sum(
                1
                for path in image_directory.rglob("*")
                if path.suffix.lower() in image_extensions
            )
        if label_directory:
            label_count = sum(1 for _ in label_directory.rglob("*.txt"))

        total_images += image_count
        total_labels += label_count
        print(
            f"[INFO] {split:5s}: images={image_count}, labels={label_count}"
        )

        if split in ("train", "val") and image_count == 0:
            raise RuntimeError(f"No images were found in the {split} split.")
        if split in ("train", "val") and label_count == 0:
            raise RuntimeError(f"No labels were found in the {split} split.")

    print(f"[INFO] total images: {total_images}")
    print(f"[INFO] total labels: {total_labels}")


def download_dataset(api_key: str) -> Path:
    print_header("1. DOWNLOAD ROBOFLOW DATASET VERSION 2")
    DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)

    original_directory = Path.cwd()
    os.chdir(DOWNLOAD_ROOT)
    try:
        roboflow = Roboflow(api_key=api_key)
        project = roboflow.workspace(ROBOFLOW_WORKSPACE).project(
            ROBOFLOW_PROJECT
        )
        version = project.version(ROBOFLOW_VERSION)
        dataset = version.download(ROBOFLOW_FORMAT)
    finally:
        os.chdir(original_directory)

    dataset_root = Path(dataset.location).resolve()
    yaml_path = dataset_root / "data.yaml"
    print(f"[INFO] dataset root: {dataset_root}")

    inspect_dataset(dataset_root)
    validate_and_patch_data_yaml(yaml_path)
    return yaml_path


def make_eta_callback(maximum_epochs: int):
    state = {"last_time": None, "durations": []}

    def callback(trainer) -> None:
        current_time = time.monotonic()
        completed_epochs = int(trainer.epoch) + 1

        if state["last_time"] is not None:
            state["durations"].append(current_time - state["last_time"])
            state["durations"] = state["durations"][-5:]
        state["last_time"] = current_time

        if state["durations"]:
            average_seconds = sum(state["durations"]) / len(state["durations"])
            remaining_epochs = max(maximum_epochs - completed_epochs, 0)
            estimated_finish = datetime.now() + timedelta(
                seconds=average_seconds * remaining_epochs
            )
            print(
                f"[ETA] epoch {completed_epochs}/{maximum_epochs} | "
                f"recent average {average_seconds:.1f} sec/epoch | "
                f"estimated finish {estimated_finish:%Y-%m-%d %H:%M:%S}"
            )
        else:
            print(
                f"[ETA] epoch {completed_epochs}/{maximum_epochs} | "
                "waiting for another completed epoch to estimate finish time"
            )

    return callback


def select_runtime() -> tuple[object, int, int]:
    cuda_available = torch.cuda.is_available()
    device = 0 if cuda_available else "cpu"
    batch = GPU_BATCH if cuda_available else CPU_BATCH
    workers = WINDOWS_WORKERS if os.name == "nt" else LINUX_WORKERS
    return device, batch, workers


def train_model(yaml_path: Path) -> Path:
    print_header("2. TRAIN YOLOv8-POSE MODEL")

    device, batch, workers = select_runtime()
    cuda_available = torch.cuda.is_available()

    print(f"[INFO] Python: {sys.version.split()[0]}")
    print(f"[INFO] PyTorch: {torch.__version__}")
    print(f"[INFO] CUDA available: {cuda_available}")
    if cuda_available:
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[WARNING] CUDA is unavailable. Training will run on the CPU.")
    print(f"[INFO] base model: {BASE_MODEL}")
    print(f"[INFO] image size: {IMAGE_SIZE}")
    print(f"[INFO] maximum epochs: {MAX_EPOCHS}")
    print(f"[INFO] early-stopping patience: {PATIENCE}")
    print(f"[INFO] batch: {batch}")
    print(f"[INFO] data-loader workers: {workers}")
    print("[INFO] horizontal flip: disabled")
    print("[INFO] mosaic: disabled")

    model = YOLO(BASE_MODEL)
    model.add_callback("on_train_epoch_end", make_eta_callback(MAX_EPOCHS))

    model.train(
        task="pose",
        data=str(yaml_path),
        epochs=MAX_EPOCHS,
        patience=PATIENCE,
        imgsz=IMAGE_SIZE,
        batch=batch,
        device=device,
        workers=workers,
        project=str(RUNS_ROOT),
        name=RUN_NAME,
        exist_ok=False,
        pretrained=True,
        optimizer="auto",
        seed=SEED,
        deterministic=True,
        cache=False,
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
        fliplr=FLIP_LR,
        flipud=FLIP_UD,
        degrees=DEGREES,
        translate=TRANSLATE,
        scale=SCALE,
        shear=SHEAR,
        perspective=PERSPECTIVE,
        mosaic=MOSAIC,
        mixup=MIXUP,
        close_mosaic=0,
        hsv_h=HSV_H,
        hsv_s=HSV_S,
        hsv_v=HSV_V,
    )

    best_path = Path(model.trainer.best).resolve()
    if not best_path.is_file():
        fallback = RUNS_ROOT / RUN_NAME / "weights" / "best.pt"
        if not fallback.is_file():
            raise FileNotFoundError(
                "Training finished, but the best.pt checkpoint was not found."
            )
        best_path = fallback.resolve()

    return best_path


def validate_and_export(best_path: Path, yaml_path: Path) -> Path:
    print_header("3. VALIDATE AND EXPORT THE BEST MODEL")

    device, _, workers = select_runtime()
    model = YOLO(str(best_path))
    metrics = model.val(
        data=str(yaml_path),
        imgsz=IMAGE_SIZE,
        device=device,
        workers=workers,
        split="val",
        plots=True,
    )

    if model.task != "pose":
        raise RuntimeError(f"Expected a Pose model, but model.task={model.task}")

    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, FINAL_MODEL_PATH)

    print(f"[INFO] original best checkpoint: {best_path}")
    print(f"[INFO] exported best model: {FINAL_MODEL_PATH}")
    print(f"[INFO] model task: {model.task}")

    pose_metrics = getattr(metrics, "pose", None)
    if pose_metrics is not None:
        for attribute, label in (
            ("map50", "Pose mAP50"),
            ("map", "Pose mAP50-95"),
            ("mp", "Pose precision"),
            ("mr", "Pose recall"),
        ):
            value = getattr(pose_metrics, attribute, None)
            if value is not None:
                print(f"[RESULT] {label}: {float(value):.4f}")

    return FINAL_MODEL_PATH


def main() -> None:
    print_header("T-HOOK YOLOv8-POSE TRAINING - DATASET VERSION 2")
    print("[IMPORTANT] Expected keypoint order: 0=L, 1=R, 2=M")
    print("[IMPORTANT] Input image size: 640")

    api_key = get_api_key()
    yaml_path = download_dataset(api_key)
    best_path = train_model(yaml_path)
    final_path = validate_and_export(best_path, yaml_path)

    print_header("TRAINING COMPLETED")
    print("Use this model for Auto Bar Pitch:")
    print(final_path)
    print("Please evaluate the model on held-out videos before reporting accuracy.")


if __name__ == "__main__":
    main()
