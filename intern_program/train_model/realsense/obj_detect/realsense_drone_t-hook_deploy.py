"""
Upload (deploy) the trained drone / T-hook YOLO model to Roboflow so it can be
used for Label Assist (auto-drawing the T-hook box) in the keypoint project.

After this runs, open the `t-hook_keypoint` project in Roboflow -> Annotate ->
enable Label Assist and pick this model. It will auto-suggest the T-hook box;
you then only place the 2 bar keypoints.

Run python realsense_drone_t-hook_deploy.py

SECURITY: the API key below is the one already used in this folder's other
scripts, so it is already in your git history. It was also pasted in chat.
Please REGENERATE it in Roboflow (Settings -> API Keys) when you are done, and
prefer setting it via the ROBOFLOW_API_KEY environment variable instead of
hard-coding it.
"""

import os
from pathlib import Path

from roboflow import Roboflow

# --- config -----------------------------------------------------------------
API_KEY = os.environ.get("ROBOFLOW_API_KEY", "RV66efGRV1dBEXPMeWFX")
WORKSPACE = "i-a"                       # from the project URL .../i-a/t-hook_keypoint
PROJECT_IDS = ["t-hook_keypoint"]       # attach the model to this project
MODEL_NAME = "drone-t-hook-detector"
MODEL_TYPE = "yolo26"                    # weights were trained from yolo26n.pt

# train-6 is the run that produced drone_t_hook.pt. Roboflow needs the run
# folder (it reads results.csv / args.yaml from here) plus the weights file.
HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "runs" / "detect" / "train-6"
WEIGHTS_FILENAME = "weights/drone_t_hook.pt"   # not best.pt, so override default
# ----------------------------------------------------------------------------


def main() -> None:
    weights = MODEL_PATH / WEIGHTS_FILENAME
    if not weights.exists():
        raise FileNotFoundError(f"weights not found: {weights}")
    print(f"Deploying {weights} to Roboflow project(s) {PROJECT_IDS} ...")

    rf = Roboflow(api_key=API_KEY)
    workspace = rf.workspace(WORKSPACE)
    workspace.deploy_model(
        model_type=MODEL_TYPE,
        model_path=str(MODEL_PATH),
        project_ids=PROJECT_IDS,
        model_name=MODEL_NAME,
        filename=WEIGHTS_FILENAME,
    )
    print("Done. Open the project in Roboflow -> Annotate -> Label Assist to use it.")


if __name__ == "__main__":
    main()
