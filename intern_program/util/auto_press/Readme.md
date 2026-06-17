# Auto Press

A small utility that waits until a set time, then finds a button on the screen
(by matching a reference image) and clicks it **once**.

## How it works

1. The script waits, checking the clock every 5 seconds, until the target
   `HH:MM` is reached.
, 2. When the time is reached it takes a screenshot and looks for the reference
   image (`button.png`) using image matching.
3. As soon as the image is found it clicks the center of it **one time** and
   exits. If the image is not on screen yet, it retries every 2 seconds for up
   to 60 seconds before giving up.

## Usage

```bash
# Run with a target time (24-hour clock)
python3 auto_press.py --hour 7 --minute 45
```

| Argument   | Description                          | Default |
| ---------- | ------------------------------------ | ------- |
| `--hour`   | Target hour (0-23, 24-hour format)   | 2       |
| `--minute` | Target minute (0-59)                 | 45      |

## Configuration

Edit the constants at the top of `auto_press.py`:

| Constant         | Meaning                                              |
| ---------------- | ---------------------------------------------------- |
| `IMAGE_NAME`     | Reference image of the button to click               |
| `IMAGE2_NAME`    | Optional second button (see commented block in code) |
| `CONFIDENCE`     | Image match threshold (0-1, default 0.8)             |
| `RETRY_TIMEOUT`  | How long to keep retrying if the image isn't visible |
| `RETRY_INTERVAL` | Seconds between retries                              |

Replace `button.png` with a cropped screenshot of the button you want clicked.

## Notes

- The match requires the button to look the same as `button.png` (same theme,
  scale, and resolution), otherwise it won't be found.
- `confidence` matching needs OpenCV installed (`pip install opencv-python`).
