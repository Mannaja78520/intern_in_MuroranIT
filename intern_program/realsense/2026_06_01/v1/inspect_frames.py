"""Interactive frame inspector with zoom + pan.

Loads any video and lets you scrub through it frame by frame, zoom
into any region with the mouse wheel, pan with click-and-drag, and
dump the current view (raw frame or zoomed crop) to disk for later
study.

Designed for the V9 composite panels that include FRONT, YAW-90
side projection, skeleton, motion and STATE — so you can verify
every method on every frame.

Controls (case-sensitive):
  → / d / l / SPACE     next frame
  ← / a / h             previous frame
  PgDn / e              skip +30 frames
  PgUp / q              skip -30 frames
  Home / g              jump to frame 0
  End  / G              jump to last frame
  +  / =                zoom in (1.25x)
  -  / _                zoom out (1.25x)
  0                     reset zoom + pan
  r                     reset zoom but keep frame index
  s                     save the current view as PNG (zoomed crop)
  S                     save the full raw frame as PNG
  i                     print metrics at this frame (if a CSV is loaded)
  ?                     show help overlay
  ESC / x               exit
  mouse wheel           zoom under cursor
  click + drag          pan

Usage (conda env: intern_muroranIT_py312):
  python inspect_frames.py outputs/20260427_152214_wrap_state.mp4
  python inspect_frames.py outputs/20260427_152214_wrap_state.mp4 \
         --csv outputs/20260427_152214_wrap_state.csv
  python inspect_frames.py /path/to/any.mp4 --start 900
"""
import argparse
import csv as _csv
import os
import sys

import cv2
import numpy as np


WIN = "wrap_state inspector — ? for help"


class Inspector:
    def __init__(self, path, csv_path=None, start=0,
                 win_w=1400, win_h=820):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.nfr = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.w   = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h   = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.idx = max(0, min(self.nfr - 1, int(start)))
        self.frame = None
        # display state
        self.zoom = 1.0; self.cx = self.w * 0.5; self.cy = self.h * 0.5
        self.dragging = False; self.drag_x = 0; self.drag_y = 0
        self.show_help = False
        self.win_w = win_w; self.win_h = win_h
        self.csv = None
        if csv_path and os.path.isfile(csv_path):
            self.csv = list(_csv.DictReader(open(csv_path)))
            print("loaded csv with %d rows; column keys: %s"
                  % (len(self.csv),
                     ", ".join(self.csv[0].keys()) if self.csv else "(empty)"))
        os.makedirs(os.path.join(os.path.dirname(path) or ".",
                                  "inspect_dumps"), exist_ok=True)
        self.dump_dir = os.path.join(os.path.dirname(path) or ".",
                                      "inspect_dumps")

    def read(self, idx):
        idx = max(0, min(self.nfr - 1, int(idx)))
        if idx != self.idx + 1 or self.frame is None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = self.cap.read()
        if ok:
            self.idx = idx; self.frame = fr
        return ok

    # ----- viewport math
    def _viewport(self):
        view_w = max(1, int(self.w / self.zoom))
        view_h = max(1, int(self.h / self.zoom))
        x0 = int(self.cx - view_w / 2); y0 = int(self.cy - view_h / 2)
        x0 = max(0, min(self.w - view_w, x0))
        y0 = max(0, min(self.h - view_h, y0))
        return x0, y0, view_w, view_h

    def _hud(self, img):
        info = ("frame %d / %d   t=%.2fs   zoom=%.2fx   centre=(%d,%d)"
                % (self.idx, self.nfr - 1, self.idx / self.fps,
                   self.zoom, int(self.cx), int(self.cy)))
        cv2.putText(img, info, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, info, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        if self.csv and 0 <= self.idx < len(self.csv):
            r = self.csv[self.idx]
            keys_priority = ["state", "front_wraps", "front_placed",
                              "front_crossings", "front_pitch_px",
                              "wraps_smoothed", "wraps_consensus",
                              "success", "failed_attempts", "red_frac",
                              "motion_frac", "cable_pitch_px"]
            keys = [k for k in keys_priority if k in r]
            txt = "  ".join("%s=%s" % (k, r[k]) for k in keys)
            cv2.putText(img, txt, (10, 44), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, txt, (10, 44), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (180, 220, 255), 1, cv2.LINE_AA)
        if self.show_help:
            help_lines = __doc__.splitlines()[6:30]
            y = 70
            for ln in help_lines:
                cv2.putText(img, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (255, 255, 255), 1, cv2.LINE_AA)
                y += 18
        return img

    def render(self):
        if self.frame is None: return np.zeros((100, 100, 3), np.uint8)
        x0, y0, vw, vh = self._viewport()
        view = self.frame[y0:y0 + vh, x0:x0 + vw]
        s = min(self.win_w / vw, self.win_h / vh)
        nw, nh = max(1, int(vw * s)), max(1, int(vh * s))
        out = cv2.resize(view, (nw, nh),
                         interpolation=cv2.INTER_NEAREST if self.zoom > 1.0
                         else cv2.INTER_AREA)
        canvas = np.zeros((self.win_h, self.win_w, 3), np.uint8)
        ox = (self.win_w - nw) // 2; oy = (self.win_h - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = out
        return self._hud(canvas)

    # ----- mouse
    def on_mouse(self, ev, mx, my, flag, _):
        # convert window coords -> raw image coords
        x0, y0, vw, vh = self._viewport()
        s = min(self.win_w / vw, self.win_h / vh)
        nw, nh = max(1, int(vw * s)), max(1, int(vh * s))
        ox = (self.win_w - nw) // 2; oy = (self.win_h - nh) // 2
        if not (ox <= mx < ox + nw and oy <= my < oy + nh): return
        img_x = x0 + (mx - ox) / s; img_y = y0 + (my - oy) / s
        if ev == cv2.EVENT_MOUSEWHEEL:
            # `flag` MSB is the wheel delta on linux opencv 4.x
            delta = (flag >> 16) & 0xFFFF
            up = delta < 32768
            f = 1.25 if up else 1 / 1.25
            new_zoom = max(1.0, min(20.0, self.zoom * f))
            if new_zoom != self.zoom:
                # keep mouse-pointed image position fixed under cursor
                self.cx = img_x - (img_x - self.cx) * (self.zoom / new_zoom)
                self.cy = img_y - (img_y - self.cy) * (self.zoom / new_zoom)
                self.zoom = new_zoom
        elif ev == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True; self.drag_x = mx; self.drag_y = my
        elif ev == cv2.EVENT_MOUSEMOVE and self.dragging:
            dx = mx - self.drag_x; dy = my - self.drag_y
            self.drag_x = mx; self.drag_y = my
            self.cx -= dx / s; self.cy -= dy / s
        elif ev == cv2.EVENT_LBUTTONUP:
            self.dragging = False

    def save_view(self, full=False):
        if self.frame is None: return
        if full: img = self.frame
        else:
            x0, y0, vw, vh = self._viewport()
            img = self.frame[y0:y0 + vh, x0:x0 + vw]
        tag = "full" if full else "view"
        out = os.path.join(self.dump_dir,
            f"{os.path.splitext(os.path.basename(self.path))[0]}_frame{self.idx:05d}_{tag}.png")
        cv2.imwrite(out, img); print("saved ->", out)

    def print_metrics(self):
        if not self.csv or not (0 <= self.idx < len(self.csv)):
            print("no metrics csv loaded"); return
        r = self.csv[self.idx]
        print("--- frame %d (t=%.2fs) ---" % (self.idx, self.idx / self.fps))
        for k, v in r.items(): print("  %-22s = %s" % (k, v))

    def run(self):
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, self.win_w, self.win_h)
        cv2.setMouseCallback(WIN, self.on_mouse)
        self.read(self.idx)
        print(f"inspector: {self.path}  ({self.w}x{self.h}, "
              f"{self.nfr} frames, {self.fps:.1f} fps)")
        print("press ? for help, ESC to quit")
        while True:
            cv2.imshow(WIN, self.render())
            k = cv2.waitKeyEx(15)
            if k == -1: continue
            ch = k & 0xFF
            if k in (27,) or ch == ord('x'): break
            elif ch in (ord(' '), ord('d'), ord('l')) or k in (65363, 2555904):
                self.read(self.idx + 1)
            elif ch in (ord('a'), ord('h')) or k in (65361, 2424832):
                self.read(self.idx - 1)
            elif ch == ord('e') or k in (65366, 2228224):
                self.read(self.idx + 30)
            elif ch == ord('q') or k in (65365, 2162688):
                self.read(self.idx - 30)
            elif ch == ord('g') or k in (65360, 2359296):
                self.read(0)
            elif ch == ord('G') or k in (65367, 2293760):
                self.read(self.nfr - 1)
            elif ch in (ord('+'), ord('=')):
                self.zoom = min(20.0, self.zoom * 1.25)
            elif ch in (ord('-'), ord('_')):
                self.zoom = max(1.0, self.zoom / 1.25)
            elif ch == ord('0'):
                self.zoom = 1.0; self.cx = self.w * 0.5; self.cy = self.h * 0.5
            elif ch == ord('r'):
                self.zoom = 1.0; self.cx = self.w * 0.5; self.cy = self.h * 0.5
            elif ch == ord('s'): self.save_view(full=False)
            elif ch == ord('S'): self.save_view(full=True)
            elif ch == ord('i'): self.print_metrics()
            elif ch == ord('?'): self.show_help = not self.show_help
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    ap.add_argument("--csv", default=None,
        help="matching per-frame CSV — adds HUD readings of state/wraps/etc.")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--win-w", type=int, default=1400)
    ap.add_argument("--win-h", type=int, default=820)
    args = ap.parse_args()
    if not os.path.isfile(args.video):
        sys.exit("missing: " + args.video)
    Inspector(args.video, args.csv, args.start,
              args.win_w, args.win_h).run()


if __name__ == "__main__":
    main()
