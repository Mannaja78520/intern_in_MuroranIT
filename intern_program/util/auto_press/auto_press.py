import argparse
from datetime import datetime
import time
import pyautogui

# --- CONFIGURATION ---
DEFAULT_HOUR = 2
DEFAULT_MINUTE = 45
IMAGE_NAME = "button.png"
IMAGE2_NAME = "Manual.png"
CONFIDENCE = 0.8
# How long to keep retrying if the image is not on screen yet (seconds)
RETRY_TIMEOUT = 60
RETRY_INTERVAL = 2
# ---------------------

# Setting up argument parsing
parser = argparse.ArgumentParser(
    description="Automated clicker based on a specific target time."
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


def click_image_once(image_name):
    """Locate an image on screen and click it exactly once.

    Retries for up to RETRY_TIMEOUT seconds in case the image is not on
    screen yet. Returns True if it clicked, False if it gave up.
    """
    deadline = time.monotonic() + RETRY_TIMEOUT
    while time.monotonic() < deadline:
        try:
            location = pyautogui.locateCenterOnScreen(image_name, confidence=CONFIDENCE)
        except pyautogui.ImageNotFoundException:
            location = None

        if location is not None:
            pyautogui.click(location)
            print(f"Successfully clicked '{image_name}' at {location}.")
            return True

        print(f"'{image_name}' not found yet, retrying in {RETRY_INTERVAL}s...")
        time.sleep(RETRY_INTERVAL)

    print(f"Gave up on '{image_name}' after {RETRY_TIMEOUT}s.")
    return False


print(
    f"Script started. Waiting until {TARGET_HOUR:02d}:{TARGET_MINUTE:02d} to click..."
)

# 1) Wait until the target time is reached.
while True:
    now = datetime.now()
    if now.hour == TARGET_HOUR and now.minute == TARGET_MINUTE:
        break
    # Not time yet: check every 5 seconds to stay accurate without wasting CPU.
    time.sleep(5)

print(f"Time reached ({now.strftime('%H:%M:%S')})! Locating image...")

# 2) Click the button exactly once, then exit.
click_image_once(IMAGE_NAME)

# To click a second button, uncomment the lines below:

# time.sleep(5)
# click_image_once(IMAGE2_NAME)

# time.sleep(5)
# click_image_once(IMAGE_NAME)

print("Done.")
