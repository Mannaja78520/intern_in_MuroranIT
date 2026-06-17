# test_file

Early standalone scripts for experimenting with colour-based cable detection on a plain webcam or recorded video — no RealSense depth required.

## Files

| File | Purpose |
|---|---|
| `color_detect.py` | Basic HSV threshold → mask → contour bounding box for the red cable |
| `color_detect_remove_background.py` | Same as above but subtracts the background first (MOG2) before thresholding |
| `color_detect_color_opticalflow.py` | Combines HSV colour mask with Lucas-Kanade optical flow to track cable motion |

## Usage

```bash
# Option A — conda
conda activate intern_muroranIT_py312

# Option B — any Python 3.x env
pip install opencv-python numpy

python color_detect.py            # press q to quit
python color_detect_remove_background.py
python color_detect_color_opticalflow.py
```

These scripts were written as proof-of-concept before the full `vision_analyzer` GUI pipeline was built.
