import argparse
from datetime import datetime
import time
import pyautogui

# --- CONFIGURATION ---
DEFAULT_HOUR = 2
DEFAULT_MINUTE = 45
# ---------------------

# Setting up argument parsing
parser = argparse.ArgumentParser(
    description="Press the Enter key once at a specific target time."
)
parser.add_argument(
    "--hour",
    type=int,
    default=DEFAULT_HOUR,
    help=f"Target hour (24-hour format). Default: {DEFAULT_HOUR}",
)
parser.add_argument(
    "--minute",
    type=int,
    default=DEFAULT_MINUTE,
    help=f"Target minute. Default: {DEFAULT_MINUTE}",
)

args = parser.parse_args()

# Use the parsed arguments
TARGET_HOUR = args.hour
TARGET_MINUTE = args.minute


print(
    f"Script started. Waiting until {TARGET_HOUR:02d}:{TARGET_MINUTE:02d} to press Enter..."
)

# 1) Wait until the target time is reached.
while True:
    now = datetime.now()
    if now.hour == TARGET_HOUR and now.minute == TARGET_MINUTE:
        break
    # Not time yet: check every 5 seconds to stay accurate without wasting CPU.
    time.sleep(5)

print(f"Time reached ({now.strftime('%H:%M:%S')})! Pressing Enter...")

# 2) Press Enter exactly once, then exit.
pyautogui.press("enter")
print("Pressed Enter once.")

print("Done.")
