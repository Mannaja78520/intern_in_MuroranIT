"""
Download the LATEST generated version of t-hook_keypointttt in YOLO pose format.
Auto-picks the highest version number, so when you Generate a new version in
Roboflow you can just re-run this and it grabs the newest one.
"""

from roboflow import Roboflow

API_KEY = "RV66efGRV1dBEXPMeWFX"   # regenerate in Roboflow when done

rf = Roboflow(api_key=API_KEY)
project = rf.workspace("i-a").project("t-hook_keypointttt-2")


def vnum(v):
    try:
        return int(str(v.version).rstrip("/").split("/")[-1])
    except Exception:
        return 0


versions = project.versions()
if not versions:
    raise SystemExit("No versions yet — Generate one in Roboflow first.")
latest = max(versions, key=vnum)
print(f"Latest version: {vnum(latest)}")
dataset = latest.download("yolov8")          # -> t-hook_keypointttt-<N>/
print("Downloaded to:", dataset.location)
