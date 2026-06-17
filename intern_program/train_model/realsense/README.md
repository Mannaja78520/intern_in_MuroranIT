# train_model/realsense

Scripts and datasets for training YOLO models on RealSense D435i footage of the T-hook and drone cable.

## Folder structure

```
train_model/realsense/
├── keypoint/          # T-hook bar keypoint model training (3 kpts: L / R / M)
├── obj_detect/        # T-hook + drone object detection model training (and ensemble)
├── test_segmentation/ # Cable segmentation model experiments (YOLO-seg)
└── yolo26n-pose.pt    # Base YOLOv6 nano pose weight used as starting point
```

## keypoint/

Training pipeline for the YOLO-pose keypoint model that localises the three bar endpoints.
Keypoints: **0 = Left end**, **1 = Right end**, **2 = Middle**.

| Script | Purpose |
|---|---|
| `download_keypoint_dataset.py` | Download labelled frames from Roboflow |
| `realsense_prelabel_keypoint_byid.py` | Auto-prelabel new frames using existing model |
| `realsense_prelabel_keypoint_upload.py` | Upload prelabelled frames back to Roboflow |
| `realsense_train_keypoint.py` / `train_keypoint_basic.py` | Run YOLO-pose fine-tune |
| `augment_local.py` | Local augmentation pass before upload |
| `normalize_keypoints.py` | Normalise raw keypoint coordinates |
| `predict_keypoints.py` / `predict_keypoints_barfit.py` | Run inference + bar-fit geometry |
| `predict_v6_2_all_methods.py` | Compare projection methods on v6-2 |
| `realsense_find_thook_until.py` | Stream live + wait until T-hook is detected |
| `realsense_predict_push_keypoint.py` | Live inference → push result to display |
| `t-hook_keypoint-1` … `t-hook_keypointttt-7` | Roboflow dataset versions |
| `runs/` | YOLO training output (weights, metrics) |

Production model is **v6-2** (`thook_keypoint_v6-2.pt`), copied to `intern_program/models/`.

## obj_detect/

Object detection (bounding-box) training for T-hook and drone.  
Explores RGB-only, IR-only, and merged (RGB+IR) datasets plus ensemble combination.

| Script | Purpose |
|---|---|
| `realsense_drone_t-hook_download.py` | Download drone+T-hook dataset |
| `realsense_rgb_data_download.py` / `realsense_ir_data_download.py` | Download colour/IR-only sets |
| `realsense_merged_data_download.py` / `_v2.py` | Download merged RGB+IR dataset |
| `train_data.py` | Run YOLO training |
| `test_predict.py` / `test_predict_floder.py` / `test_predict_pair.py` | Inference evaluation |
| `combine_predictions.py` | Fuse RGB + IR predictions (NMS merge) |
| `ensemble_predict_folder.py` | Run ensemble over a folder |
| `merge_models_averrage_method.py` | Average-weight model merging |
| `predict_video.py` | Run detection on a recorded video |
| `realsense_predict_t-hook_stream.py` | Live RealSense stream inference |
| `realsense_drone_t-hook_deploy.py` | Deployed combined detector |
| `runs/` | Training outputs |

## test_segmentation/

Early experiments with YOLO-seg for cable segmentation (not used in production).

| Script | Purpose |
|---|---|
| `download_segmentation_data.py` | Download segmentation dataset |
| `convert_masks_to_yolo.py` | Convert polygon masks to YOLO-seg label format |
| `train_seg.py` | Train YOLO-seg model |
| `test_seg.py` | Run segmentation inference |

## Environment

```bash
# Option A — conda (recommended)
conda activate intern_muroranIT_py312

# Option B — any Python 3.12 env with the required packages
pip install ultralytics opencv-python numpy
```
