Worked examples — exported Vision Analyzer pipeline
===================================================

Everything here is self-contained. Run any example directly:
    python example_run_anything.py             (demo image)
    python example_run_anything.py 0            (camera 0)
    python example_run_anything.py clip.mp4     (a video)
    python example_run_anything.py photo.jpg    (an image)

Files
-----
  exported_pipeline.py          standalone pipeline — the FULL export,
                       every branch and Combine baked in;
                       runs on its own.
  exported_pipeline_lib.py    reusable library (load_pipeline).
  configs/             pipeline_main.json = the tuned
                       pipeline, plus colour + detection-
                       mode variants.
  example_1..7_*.py    stock examples (import the module).
  example_run_anything camera / video / image, OpenCV-style.
  example_rgb_only / rgb_gray / gray / ir / both
                       the 5 input modes.
  example_color_classify   red / green / blue.
  example_detect_modes     the 5 RGB detection modes.
  example_yolo_focus       box a YOLO object + zoom in.
  example_all_pipeline     every mask view the pipeline
                       makes (branches included).

Swap configs: every library example does
    load_pipeline("configs/pipeline_main.json")
Point it at any other JSON to run a different pipeline —
no code change needed.
