import cv2
import json
import os
import numpy as np


def _write_image(path, frame):
    """Save a BGR frame to disk safely, even on non-ASCII paths."""
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        return False
    with open(path, mode="w+b") as f:
        encoded.tofile(f)
    return True


def process_all_sessions():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(script_dir, "yolo_dataset")

    if not os.path.exists(dataset_dir):
        print(f"ERROR: {dataset_dir} not found. Please run the capture program first.")
        return

    # Session folders only; ignore the calibration_* folders that hold the
    # startup per-pixel depth set.
    session_folders = [
        f for f in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, f))
        and not f.startswith("calibration_")
    ]

    if not session_folders:
        print("No recorded sessions to process.")
        return

    print(f"Found {len(session_folders)} session folder(s). Starting batch processing...\n")

    total_wrapped = 0
    total_approaching = 0

    for folder_name in session_folders:
        session_dir = os.path.join(dataset_dir, folder_name)
        json_path = os.path.join(session_dir, "frame_metadata.json")
        rgb_video_path = os.path.join(session_dir, "rgb.mp4")

        if not os.path.exists(json_path) or not os.path.exists(rgb_video_path):
            continue

        print(f"> Processing: {folder_name} ...")

        wrapped_dir = os.path.join(session_dir, "dataset_wrapped")
        approaching_dir = os.path.join(session_dir, "dataset_approaching")
        os.makedirs(wrapped_dir, exist_ok=True)
        os.makedirs(approaching_dir, exist_ok=True)

        with open(json_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        cap = cv2.VideoCapture(rgb_video_path)
        frame_index = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_index += 1
            meta = next((item for item in metadata if item["frame_index"] == frame_index), None)
            if not meta:
                continue

            tag = meta["label_tag"]
            if tag == "WRAPPED":
                save_path = os.path.join(wrapped_dir, f"wrapped_{folder_name}_f{frame_index}.jpg")
                _write_image(save_path, frame)
                total_wrapped += 1
            elif tag == "APPROACHING":
                save_path = os.path.join(approaching_dir, f"approaching_{folder_name}_f{frame_index}.jpg")
                _write_image(save_path, frame)
                total_approaching += 1

        cap.release()
        print("  done.\n")

    print("=" * 50)
    print("All sessions processed.")
    print("Extracted frame counts:")
    print(f"  WRAPPED      : {total_wrapped} images")
    print(f"  APPROACHING  : {total_approaching} images")
    print("=" * 50)
    print("Per-pixel depth reference lives under yolo_dataset/calibration_<timestamp>/.")


if __name__ == "__main__":
    process_all_sessions()
