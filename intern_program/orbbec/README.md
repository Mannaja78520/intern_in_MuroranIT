# orbbec

Scripts for streaming and detecting cable with the **Orbbec Astra Pro** depth camera.
These are parallel experiments to the RealSense work; the production pipeline uses D435i.

## Files

| File | Purpose |
|---|---|
| `astra_pro_tk.py` | Tkinter GUI live viewer — colour stream + depth overlay |
| `astra_pro_tk_video.py` | Same but also records video |
| `astra_pro_color_detect.py` | HSV cable detection on the Astra colour stream |
| `astra_pro_hsv.py` | Interactive HSV slider tuning for cable colour |
| `check_indices.py` | Print available stream indices (useful when multiple Orbbec devices are connected) |
| `utils.py` | Shared helpers (frame conversion, depth colourmap, etc.) |

## Usage

```bash
# Option A — conda
conda activate intern_muroranIT_py312

# Option B — any Python 3.12 env
pip install opencv-python numpy pyorbbecsdk

python astra_pro_tk.py
```

The Orbbec SDK (`pyorbbecsdk`) must be installed and the camera connected via USB 3.
