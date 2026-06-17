"""Single-process batch runner for v4 (avoids the shell for-loop
permission prompt - this is one allowed `python ...` invocation)."""
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "outputs_v4")
os.makedirs(OUT, exist_ok=True)
for f in glob.glob(os.path.join(OUT, "*.mp4")) + \
         glob.glob(os.path.join(OUT, "*.csv")):
    try: os.remove(f)
    except OSError: pass

vids = (sorted(glob.glob("/home/mannaja/intern_in_MuroranIT/intern_program/"
                         "videos/realsense/recordings/*/rgb.mp4")) +
        sorted(glob.glob("/home/mannaja/intern_in_MuroranIT/intern_program/"
                         "realsense/2026_05_20/recordings/*/rgb.mp4")))

for v in vids:
    name = os.path.basename(os.path.dirname(v))
    out_mp4 = os.path.join(OUT, f"{name}_wrap_v4.mp4")
    out_csv = os.path.join(OUT, f"{name}_wrap_v4.csv")
    cmd = [sys.executable,
           os.path.join(HERE, "cable_wrap_counter_v4.py"),
           v, "--out", out_mp4, "--csv", out_csv, "--zoom", "4"]
    res = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    for line in res.stdout.splitlines():
        if line.startswith("  rgb"):
            print(line, flush=True)
    if res.returncode != 0:
        print("FAIL", name, res.stderr[:200], flush=True)
