# Drone T-Hook Wire-Wrap Inspection — Muroran IT Internship

Detection and analysis of cable-wrapping state between a drone and a T-hook bar  
using Intel RealSense RGB-D video and computer-vision pipelines.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Directory Layout](#2-directory-layout)
3. [Prerequisites](#3-prerequisites)
4. [Installation — Ubuntu (Linux)](#4-installation--ubuntu-linux)
5. [Installation — Windows](#5-installation--windows)
6. [Quick-Start Guide](#6-quick-start-guide)
7. [Key Programs](#7-key-programs)
8. [YOLO Models](#8-yolo-models)
9. [Recorded Data](#9-recorded-data)
10. [Docker (optional)](#10-docker-optional)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Project Overview

| Component | What it does |
|---|---|
| **Vision Analyzer GUI** | Interactive GUI: tune HSV/IR/LAB detection + export pipelines |
| **Realtime Bar-pitch Analyzer** | Live D435i stream → YOLO keypoints → cable pitch in mm |
| **Cable-approach Analyzer** | Frame-by-frame cable-state machine (IDLE→APPROACH→WRAP→PLACED) |
| **Bar-pitch Analyzer (video)** | Measures cable pitch on T-hook bar from a recorded video clip |
| **YOLO models** | Detect drone + T-hook; keypoint model locates L/R/M bar joints |
| **RealSense utilities** | Record, playback, depth-fusion, 3-D point-inspection tools |

---

## 2. Directory Layout

```
intern_in_MuroranIT/
├── README.md                             ← this file
└── intern_program/
    ├── vision_analyzer/
    │   └── 2026_06_16/                   ← Vision Analyzer GUI (latest)
    ├── realsense/
    │   ├── 2026_06_17/v5/                ← realtime bar-pitch via live D435i  ← CURRENT
    │   ├── 2026_06_16/                   ← cable-approach analyzer
    │   ├── 2026_06_12/v4/                ← bar-pitch analyzer (video file)
    │   └── example_test/                 ← basic streaming / detection starters
    ├── train_model/realsense/            ← YOLO training scripts + datasets
    ├── test_file/                        ← early standalone colour-detect scripts
    ├── orbbec/                           ← Orbbec Astra Pro scripts
    └── models/                           ← YOLO .pt weight files
```

---

## 3. Prerequisites

| Item | Required | Notes |
|---|---|---|
| Python 3.12 | yes | via Conda **or** direct install |
| Conda (Miniconda / Anaconda) | **no** | optional — simplifies env management |
| Tkinter | yes | bundled on Windows; separate pkg on Linux |
| NVIDIA GPU + CUDA 12.x | no | speeds up YOLO; CPU works too |
| Intel RealSense SDK 2.0 | no | only needed for **live** camera (`2026_06_17/v5`) |

---

## 4. Installation — Ubuntu (Linux)

### Step 1 — System packages

```bash
sudo apt update
sudo apt install -y \
    python3-tk \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 libxext6 libxrender-dev
```

`python3-tk` provides Tkinter.  
The OpenGL/X11 libraries prevent OpenCV display errors on remote/headless sessions.

### Step 2 — Python environment

**Option A — Conda (recommended)**

```bash
conda create -n intern_muroranIT_py312 python=3.12 -y
conda activate intern_muroranIT_py312
```

**Option B — System / venv (no Conda needed)**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install Python packages

```bash
# Core vision
pip install "opencv-python==4.13.0.92" numpy pillow scipy matplotlib

# Deep learning — choose ONE of the three options below:

# Option A: CUDA 12.1 GPU (recommended if you have an NVIDIA GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Option B: CUDA 11.8 GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Option C: CPU only (slower YOLO inference)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# YOLO
pip install ultralytics

# Intel RealSense (skip if you don't have a D-series camera)
pip install pyrealsense2
```

### Step 4 — Activate the environment each session

```bash
# If using Conda:
conda activate intern_muroranIT_py312

# If using venv:
source .venv/bin/activate
```

---

## 5. Installation — Windows

### Step 1 — Python environment

**Option A — Miniconda (recommended)**

Download the **Windows 64-bit** installer from  
<https://docs.conda.io/en/latest/miniconda.html> and run it.  
Open **Anaconda Prompt** for all subsequent commands.

```bat
conda create -n intern_muroranIT_py312 python=3.12 -y
conda activate intern_muroranIT_py312
```

**Option B — Python installer (no Conda)**

Install Python 3.12 from <https://www.python.org/downloads/>, then:

```bat
python -m venv .venv
.venv\Scripts\activate
```

### Step 2 — Install Python packages

```bat
:: Core vision (Tkinter is included automatically on Windows)
pip install opencv-python numpy pillow scipy matplotlib

:: Deep learning — choose ONE option:

:: Option A: CUDA 12.1 GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

:: Option B: CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

:: YOLO
pip install ultralytics

:: Intel RealSense (optional)
pip install pyrealsense2
```

### Step 3 — Tkinter check

```bat
python -c "import tkinter; print('Tkinter OK')"
```

If it fails with Conda, run `conda install -c conda-forge tk`.

---

## 6. Quick-Start Guide

> Activate your environment first (Conda or venv — see Installation), then run any program below.

### 6-1. Realtime Bar-pitch (live D435i camera)

```bash
cd intern_program/realsense/2026_06_17/v5
python realtime_bar_pitch.py
```

Controls: `SPACE` freeze · `s`/`p` save frame · `k` cycle markers · `i` toggle HUD · `t` top-bar · `q` quit

### 6-2. Vision Analyzer GUI

```bash
cd intern_program/vision_analyzer/2026_06_16
python vision_analyzer.py
```

### 6-3. Cable-approach Analyzer (video file)

```bash
cd intern_program/realsense/2026_06_16
python cable_approach_analyzer.py
```

### 6-4. Bar-pitch Analyzer v4 (video file)

```bash
cd intern_program/realsense/2026_06_12/v4
python auto_bar_pitch.py
```

---

## 7. Key Programs

### Realtime Bar-pitch — `realsense/2026_06_17/v5/realtime_bar_pitch.py`

Live Intel RealSense D435i version of the bar-pitch tool.

1. Opens D435i colour + IR streams (reads intrinsics automatically)
2. Runs YOLO-pose (`thook_keypoint_v6-2.pt`) to locate L / R / M bar keypoints
3. Computes mm/px scale from known bar length (185 mm)
4. Detects cable crossings via the HSV pipeline → returns pitch in mm
5. Displays fixed-size annotated window (bar+markers | WRAP VIEW | HUD)

Config: `config.json` in the same folder.

### Vision Analyzer GUI — `vision_analyzer/2026_06_16/vision_analyzer.py`

| Feature | How to use |
|---|---|
| Load video | "Open RGB" + "Open IR" buttons |
| Tune HSV/LAB detection | Sliders in the left panel (H1, H2, S, V, LAB ranges) |
| Directional Gaussian blur | Separate KX / KY sliders — blur along cable axis |
| RGB detection mode | Dropdown: Color (HSV hue) / Achromatic / Brightness / LAB / HSV+LAB |
| Add pipeline steps | "+ Add Step" cards (Morph / Blur / Threshold / Edge / Bitwise ops) |
| YOLO detection | Tick "Use YOLO"; select classes; adjust confidence slider |
| User branches | "+ New Branch" tab: parallel pipeline with its own detection + steps |
| Export pipeline | "Export pipeline" → .py script / _lib.py / JSON config / PNG flowchart / README |
| All-Masks flowchart | "All Masks" button: live thumbnail grid of every pipeline stage |

### Cable-approach Analyzer — `realsense/2026_06_16/cable_approach_analyzer.py`

Reads saved RealSense RGB+IR clip pairs. Uses YOLO + the exported Vision Analyzer  
pipeline (`analyzer_pipeline_lib.py` + `analyzer_config.json`) to classify each frame:

`IDLE → APPROACH → WRAP → PLACED`

Results saved as annotated video + per-frame state CSV in `outputs/`.

### Bar-pitch Analyzer v4 (video) — `realsense/2026_06_12/v4/auto_bar_pitch.py`

1. Runs YOLO-pose to locate L / R / M bar keypoints from a recorded clip
2. Computes mm/px scale from known bar length (185 mm)
3. Counts cable crossings → pitch in mm per crossing

Output: annotated video + CSV in `outputs/`.

---

## 8. YOLO Models

All weight files are in `intern_program/models/`.

| File | Task | Classes / keypoints |
|---|---|---|
| `drone_t_hook.pt` | Detection | 0 = drone, 1 = T-hook |
| `realsense_rgb.pt` | Detection (RGB-trained) | same as above |
| `realsense_ir.pt` | Detection (IR-trained) | same as above |
| `realsense_merged.pt` | Merged RGB+IR ensemble | same as above |
| `thook_keypoint_v6-2.pt` | Pose / keypoints — **production** | kpt 0 = L, 1 = R, 2 = M |
| `thook_keypoint_v7.pt` | Pose / keypoints (latest experimental) | same |

The Vision Analyzer loads `drone_t_hook.pt` by default.  
The bar-pitch and realtime programs use `thook_keypoint_v6-2.pt` (set in `config.json`).

---

## 9. Recorded Data

Video clips are stored as matched pairs:

```
videos/realsense/recordings/
  <timestamp>/
    rgb_<timestamp>.mp4    ← colour (1280×720 BGR)
    ir_<timestamp>.mp4     ← IR grayscale (encoded as 3-channel for compatibility)
```

RealSense depth calibration files:

```
pictures/realsense/<timestamp>/calibration/
  depth_intrinsics.json   ← focal length, principal point, depth scale
```

---

## 10. Docker (optional)

A Docker image is provided for running the analyzer inside a container with  
GUI forwarding (X11) and USB access for the RealSense camera.

### Build

```bash
sudo docker build -t intern-muroran-it-app:latest .
```

### Run (GUI + camera access)

```bash
xhost +local:docker
docker run -it --rm \
  --privileged \
  --net=host \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /dev:/dev \
  -v /dev/bus/usb:/dev/bus/usb \
  intern-muroran-it-app:latest
```

### Run with saved video output

```bash
xhost +local:docker
docker run -it --rm --privileged --net=host \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /dev:/dev \
  -v /dev/bus/usb:/dev/bus/usb \
  -v $(pwd)/recordings:/intern_MuroranIT/recordings \
  -v /etc/passwd:/etc/passwd:ro \
  -v /etc/group:/etc/group:ro \
  --user $(id -u):$(id -g) \
  intern-muroran-it-app:latest
```

### Useful Docker commands

```bash
docker stop $(docker ps -aq) 2>/dev/null   # stop all containers
docker rm $(docker ps -aq) 2>/dev/null     # remove all containers
docker rmi $(docker images -q) 2>/dev/null # remove all images
docker system prune -a --volumes -f        # full cleanup
docker build --no-cache -t intern-muroran-it-app:latest .  # build without cache
```

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: cv2` | Activate your env: `conda activate intern_muroranIT_py312` or `source .venv/bin/activate` |
| `No module named tkinter` | Ubuntu: `sudo apt install python3-tk` |
| YOLO model not found | Check `config.json` → `model_path`; verify `models/` folder exists |
| Black / grey video panels | Wrong source — use "Open RGB / IR" buttons to load a clip |
| RealSense camera not detected | Install Intel RealSense SDK 2.0, then `pip install pyrealsense2` |
| YOLO runs on CPU despite GPU | Check `nvidia-smi`; reinstall torch with the correct CUDA index URL |
| Export PNG is blank | `pip install pillow` in the active env |
| Window keeps resizing | Make sure you are running `2026_06_17/v5` — earlier versions used `WINDOW_NORMAL` |
| `OSError: [Errno 22]` on file write | Update to the `2026_06_16` version; older versions lacked `encoding="utf-8"` |
| Slow playback | Settings → Process scale 50%; Frame skip 2 |

---

*Muroran Institute of Technology Internship · 2026*
