# models

Trained YOLO model weights used across all programs in this project.
All files are `.pt` (PyTorch) weights loadable with `ultralytics`.

## Detection models (bounding-box)

| File | Description |
|---|---|
| `drone_t_hook.pt` | YOLOv6 detector for **drone body** and **T-hook** (RGB) |
| `realsense_rgb.pt` | T-hook detector trained on RealSense **colour** images |
| `realsense_ir.pt` | T-hook detector trained on RealSense **IR** images |
| `realsense_merged.pt` | T-hook detector trained on **merged** (RGB+IR) dataset |
| `realsense_merged_0.5.pt` | Merged model at 0.5 NMS threshold |
| `realsense_merged_0.7.pt` | Merged model at 0.7 NMS threshold |

## Keypoint models (pose — 3-point bar localisation)

All keypoint models detect the T-hook bar with **3 keypoints: 0 = Left end, 1 = Right end, 2 = Middle**.

| File | Description |
|---|---|
| `thook_keypoint.pt` | v1 — initial training |
| `thook_keypoint_v3.pt` | v3 — improved dataset |
| `thook_keypoint_v4-2.pt` | v4-2 — augmented dataset |
| `thook_keypoint_v5.pt` / `v5-2.pt` / `v5-3.pt` | v5 variants |
| `thook_keypoint_v6.pt` / `v6-2.pt` / `v6-3.pt` | v6 variants — **v6-2 is the production model** |
| `thook_keypoint_v7.pt` | v7 — latest experimental |

## Production model

**`thook_keypoint_v6-2.pt`** — used by all bar-pitch and wrap-state analyzers.
- Confidence threshold: `conf=0.25`, `kpt_conf=0.30`
- Best balance of detection rate and keypoint accuracy across indoor lighting conditions
