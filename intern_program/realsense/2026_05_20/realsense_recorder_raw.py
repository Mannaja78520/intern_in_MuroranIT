import cv2
import json
import math
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
import pyrealsense2 as rs
import os
from datetime import datetime


class RealSenseDashboardRecorder:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)

        self.recording = False
        self.writers = {}
        self.output_dir = "recordings"

        self.latest_accel = None
        self.latest_gyro = None
        self.has_imu = False

        self.depth_sensor = None
        self.baseline_distance_m = None
        self.calibration_samples = []
        self.calibration_dir = None

        self.pipeline = rs.pipeline()
        self.config = rs.config()

        # Try with depth + IMU first (D435i / D455). Fall back progressively if unsupported.
        profile = None
        try:
            self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            self.config.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)
            self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            self.config.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, 63)
            self.config.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, 200)
            profile = self.pipeline.start(self.config)
            self.has_imu = True
            print("IMU enabled (D435i / D455 detected)")
        except Exception:
            self.pipeline = rs.pipeline()
            self.config = rs.config()
            self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            self.config.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)
            self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            try:
                profile = self.pipeline.start(self.config)
                print("IMU not available on this device. Orientation will not be saved.")
            except Exception as e:
                print(f"Error initializing streams: {e}")
                self.window.destroy()
                return

        # Keep a handle on the depth sensor so we can switch the laser emitter on/off.
        try:
            self.depth_sensor = profile.get_device().first_depth_sensor()
        except Exception:
            self.depth_sensor = None

        # Align depth (and IR) to the color image plane so a saved depth PNG
        # holds the distance for the *same* pixel as the RGB image.
        self.align = rs.align(rs.stream.color)

        # In-memory references to the most recent recording's calibration set.
        # Each entry: {"rgb_path", "depth_path", "depth_array_mm", "center_distance_m"}.
        # Populated when a recording starts via _capture_session_calibration.
        self.calibration_frames = []

        # Standby preview: emitter OFF (clean IR). It is re-enabled briefly
        # inside start_recording() to capture the 10 (RGB + depth) pairs.
        self._set_emitter(False)

        self.backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=False)
        self.ir_backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=False)

        # --- UI Layout ---
        self.frame_top = tk.Frame(self.window)
        self.frame_top.pack()
        self.frame_bottom = tk.Frame(self.window)
        self.frame_bottom.pack()
        self.frame_controls = tk.Frame(self.window)
        self.frame_controls.pack(pady=5)

        self.lbl_color = tk.Label(self.frame_top, text="RGB Waiting...")
        self.lbl_color.pack(side="left", padx=5, pady=5)

        self.lbl_color_mask = tk.Label(self.frame_top, text="RGB Mask Waiting...")
        self.lbl_color_mask.pack(side="left", padx=5, pady=5)

        self.lbl_ir = tk.Label(self.frame_bottom, text="IR Waiting...")
        self.lbl_ir.pack(side="left", padx=5, pady=5)

        self.lbl_ir_mask = tk.Label(self.frame_bottom, text="IR Mask Waiting...")
        self.lbl_ir_mask.pack(side="left", padx=5, pady=5)

        # --- Combined 2x2 view ---
        self.frame_combined = tk.Frame(self.window)
        self.frame_combined.pack()
        self.lbl_combined = tk.Label(self.frame_combined, text="Combined Waiting...")
        self.lbl_combined.pack(padx=5, pady=5)

        # --- Record Button ---
        self.btn_record = tk.Button(
            self.frame_controls, text="Start Recording",
            bg="green", fg="white", font=("Arial", 12, "bold"),
            command=self.toggle_recording, width=20
        )
        self.btn_record.pack(side="left", padx=10)

        # Baseline updates after each recording's calibration step finishes.
        self.lbl_baseline = tk.Label(
            self.frame_controls,
            text="Baseline: captured on Start",
            fg="blue", font=("Arial", 10),
        )
        self.lbl_baseline.pack(side="left", padx=10)

        self.lbl_status = tk.Label(self.frame_controls, text="Not Recording", fg="gray", font=("Arial", 10))
        self.lbl_status.pack(side="left", padx=10)

        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.update_feed()

    def _set_emitter(self, enabled):
        """Force the IR projector ON (for accurate depth) or OFF (for clean IR).
        Whenever distance is calculated or per-pixel depth is captured, the
        emitter MUST be ON so the stereo depth solver has its projected pattern."""
        if self.depth_sensor is None:
            return
        try:
            if self.depth_sensor.supports(rs.option.emitter_enabled):
                self.depth_sensor.set_option(rs.option.emitter_enabled, 1 if enabled else 0)
                print(f"IR emitter {'ON' if enabled else 'OFF'}.")
        except Exception as e:
            print(f"Could not change emitter state: {e}")

    def _capture_session_calibration(self, session_dir, target_frames=10):
        """Per-recording calibration step. Runs at the start of EACH recording.

        With the emitter ON, grab `target_frames` frame pairs and save BOTH
        the RGB image and the full per-pixel depth map (16-bit PNG, mm/pixel)
        for each one. Saves into <session_dir>/calibration/. Also keeps the
        depth arrays in memory at self.calibration_frames so the running
        program can use them directly. Turns the emitter OFF when done."""
        calib_dir = os.path.join(session_dir, "calibration")
        os.makedirs(calib_dir, exist_ok=True)

        self.calibration_dir = calib_dir
        self.calibration_frames = []
        self.calibration_samples = []
        self.baseline_distance_m = None

        # Emitter MUST be ON while we capture per-pixel depth.
        self._set_emitter(True)

        print(f"Capturing {target_frames} (RGB + per-pixel depth) pairs with emitter ON...")
        png_params = [cv2.IMWRITE_PNG_COMPRESSION, 1]

        max_attempts = target_frames * 20  # ~6 s at 30 fps per 10 frames
        attempt = 0
        while len(self.calibration_frames) < target_frames and attempt < max_attempts:
            attempt += 1
            try:
                frames = self.pipeline.wait_for_frames(2000)
            except RuntimeError:
                continue

            aligned = self.align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            depth_matrix = np.asanyarray(depth_frame.get_data())  # uint16, mm

            h, w = depth_matrix.shape
            cx, cy = w // 2, h // 2
            center_zone = depth_matrix[cy - 5:cy + 5, cx - 5:cx + 5]
            valid = center_zone[center_zone > 0]
            if valid.size == 0:
                continue

            idx = len(self.calibration_frames) + 1
            rgb_path = os.path.join(calib_dir, f"frame_{idx:02d}.jpg")
            depth_path = os.path.join(calib_dir, f"frame_{idx:02d}_depth.png")
            cv2.imwrite(rgb_path, color_image)
            cv2.imwrite(depth_path, depth_matrix, png_params)

            distance_m = float(np.median(valid)) * 0.001
            self.calibration_samples.append(distance_m)
            self.calibration_frames.append({
                "rgb_path": rgb_path,
                "depth_path": depth_path,
                # uint16 array, distance in millimeters per pixel.
                "depth_array_mm": depth_matrix.copy(),
                "center_distance_m": distance_m,
            })
            print(f"  pair {idx}/{target_frames}: center={distance_m:.3f} m  -> {os.path.basename(rgb_path)} + depth")

        if self.calibration_samples:
            self.baseline_distance_m = float(np.median(self.calibration_samples))
            print(f"Baseline center distance (median of {len(self.calibration_samples)}): "
                  f"{self.baseline_distance_m:.3f} m")
        else:
            print("Warning: could not capture any valid frame pairs.")

        calib_json_path = os.path.join(calib_dir, "calibration.json")
        payload = {
            "timestamp": datetime.now().isoformat(),
            "frame_count": len(self.calibration_frames),
            "baseline_distance_meters": round(self.baseline_distance_m, 4)
            if self.baseline_distance_m is not None else None,
            "depth_units": "millimeters",
            "frames": [
                {
                    "index": i + 1,
                    "rgb_file": os.path.relpath(item["rgb_path"], calib_dir),
                    "depth_file": os.path.relpath(item["depth_path"], calib_dir),
                    "center_distance_meters": round(item["center_distance_m"], 4),
                }
                for i, item in enumerate(self.calibration_frames)
            ],
        }
        try:
            with open(calib_json_path, "w") as f:
                json.dump(payload, f, indent=2)
            print(f"Calibration index saved to {calib_json_path}")
        except Exception as e:
            print(f"Could not write calibration file: {e}")

        # Done: emitter OFF for the rest of the recording.
        self._set_emitter(False)

    def load_calibration_depth_meters(self, frame_index=0):
        """Return one of the captured calibration depth maps as float meters
        per pixel. `frame_index` selects which (0..N-1). Useful from any code
        in the program that needs the per-pixel distance reference."""
        if not self.calibration_frames:
            return None
        item = self.calibration_frames[frame_index]
        depth_mm = item.get("depth_array_mm")
        if depth_mm is None:
            depth_mm = cv2.imread(item["depth_path"], cv2.IMREAD_UNCHANGED)
        if depth_mm is None:
            return None
        return depth_mm.astype(np.float32) * 0.001

    def toggle_recording(self):
        if not self.recording:
            self.start_recording()
        else:
            self.stop_recording()

    def _save_orientation(self, session_dir):
        if not self.has_imu or self.latest_accel is None:
            return
        ax, ay, az = self.latest_accel.x, self.latest_accel.y, self.latest_accel.z
        pitch = math.degrees(math.atan2(ax, math.sqrt(ay ** 2 + az ** 2)))
        roll = math.degrees(math.atan2(ay, az))
        data = {
            "timestamp": datetime.now().isoformat(),
            "accel": {"x": ax, "y": ay, "z": az},
            "gyro":  {"x": self.latest_gyro.x, "y": self.latest_gyro.y, "z": self.latest_gyro.z}
                     if self.latest_gyro else None,
            "orientation_deg": {"pitch": round(pitch, 3), "roll": round(roll, 3)},
        }
        path = os.path.join(session_dir, "orientation.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Orientation saved: pitch={pitch:.1f} deg, roll={roll:.1f} deg")

    def _save_session_calibration(self, session_dir):
        """Write a pointer to the startup calibration set inside the session,
        so each recording knows where its per-pixel depth reference lives."""
        payload = {
            "timestamp": datetime.now().isoformat(),
            "sample_count": len(self.calibration_samples),
            "samples_meters": [round(s, 4) for s in self.calibration_samples],
            "baseline_distance_meters": round(self.baseline_distance_m, 4)
            if self.baseline_distance_m is not None else None,
            "calibration_dir": self.calibration_dir,
        }
        path = os.path.join(session_dir, "distance_calibration.json")
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    def start_recording(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = os.path.join(self.output_dir, timestamp)
        os.makedirs(session_dir, exist_ok=True)

        # 1. Capture the 10-frame per-pixel depth set FIRST (emitter ON -> OFF).
        self._capture_session_calibration(session_dir, target_frames=10)

        # Refresh the on-screen baseline distance label.
        baseline_text = (
            f"Baseline: {self.baseline_distance_m:.3f} m"
            if self.baseline_distance_m is not None else
            "Baseline: n/a"
        )
        self.lbl_baseline.config(text=baseline_text)

        # 2. Now the regular session metadata and video writers.
        self._save_orientation(session_dir)
        self._save_session_calibration(session_dir)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = 30.0
        size = (640, 480)

        self.writers = {
            "rgb": cv2.VideoWriter(os.path.join(session_dir, "rgb.mp4"), fourcc, fps, size),
            "ir":  cv2.VideoWriter(os.path.join(session_dir, "ir.mp4"),  fourcc, fps, size),
        }

        # Recording proper: emitter OFF (clean IR), depth set already captured.
        self.recording = True
        self.btn_record.config(text="Stop Recording", bg="red")
        self.lbl_status.config(text=f"Recording -> {session_dir}/", fg="red")
        print(f"Recording started: {session_dir}/")

    def stop_recording(self):
        self.recording = False
        for writer in self.writers.values():
            writer.release()
        self.writers = {}
        self.btn_record.config(text="Start Recording", bg="green")
        self.lbl_status.config(text="Not Recording", fg="gray")
        print("Recording stopped. Videos saved.")

    def update_feed(self):
        try:
            frames = self.pipeline.wait_for_frames(10)

            if self.has_imu:
                for f in frames:
                    if f.is_motion_frame():
                        data = f.as_motion_frame().get_motion_data()
                        if f.get_profile().stream_type() == rs.stream.accel:
                            self.latest_accel = data
                        elif f.get_profile().stream_type() == rs.stream.gyro:
                            self.latest_gyro = data

            color_frame = frames.get_color_frame()
            ir_frame = frames.get_infrared_frame(1)

            if color_frame and ir_frame:
                self.process_frames(color_frame, ir_frame)

        except RuntimeError:
            pass

        self.window.after(15, self.update_feed)

    def process_frames(self, color_frame, ir_frame):
        imageFrame = np.asanyarray(color_frame.get_data())
        ir_8bit = np.asanyarray(ir_frame.get_data())

        # --- Color processing (preview-only) ---
        fg_mask = self.backSub.apply(imageFrame)
        hsv = cv2.cvtColor(imageFrame, cv2.COLOR_BGR2HSV)

        mask1 = cv2.inRange(hsv, np.array([0, 80, 40]),   np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([160, 80, 40]), np.array([180, 255, 255]))
        color_mask = cv2.bitwise_or(mask1, mask2)

        combined_color_mask = cv2.bitwise_and(color_mask, fg_mask)
        kernel = np.ones((10, 3), np.uint8)
        final_color_mask = cv2.morphologyEx(combined_color_mask, cv2.MORPH_CLOSE, kernel)

        # --- IR processing (preview-only) ---
        ir_display = cv2.cvtColor(ir_8bit, cv2.COLOR_GRAY2BGR)
        ir_fg_mask = self.ir_backSub.apply(ir_8bit)
        _, ir_thresh = cv2.threshold(ir_fg_mask, 100, 255, cv2.THRESH_BINARY)
        ir_kernel = np.ones((10, 3), np.uint8)
        ir_cleaned = cv2.morphologyEx(ir_thresh, cv2.MORPH_CLOSE, ir_kernel)

        # --- Build combined 2x2 frame for preview only ---
        rgb_mask_bgr = cv2.cvtColor(final_color_mask, cv2.COLOR_GRAY2BGR)
        ir_mask_bgr  = cv2.cvtColor(ir_cleaned,       cv2.COLOR_GRAY2BGR)

        def labeled(img, title):
            out = img.copy()
            cv2.putText(out, title, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            return out

        combined = np.vstack([
            np.hstack([labeled(imageFrame,   "RGB"),      labeled(rgb_mask_bgr, "RGB Mask")]),
            np.hstack([labeled(ir_display,   "IR"),       labeled(ir_mask_bgr,  "IR Mask")]),
        ])
        combined_display = cv2.resize(combined, (640, 480))

        # --- Write only raw RGB and raw IR ---
        if self.recording:
            self.writers["rgb"].write(imageFrame)
            self.writers["ir"].write(ir_display)

        # --- Update Tkinter labels ---
        self.set_image(self.lbl_color,      imageFrame,       is_bgr=True)
        self.set_image(self.lbl_color_mask, final_color_mask, is_gray=True)
        self.set_image(self.lbl_ir,         ir_display,       is_bgr=True)
        self.set_image(self.lbl_ir_mask,    ir_cleaned,       is_gray=True)
        self.set_image(self.lbl_combined,   combined_display, is_bgr=True)

    def set_image(self, label, cv_img, is_bgr=False, is_gray=False):
        if is_bgr:
            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        elif is_gray:
            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
        img = Image.fromarray(cv_img)
        imgtk = ImageTk.PhotoImage(image=img)
        label.imgtk = imgtk
        label.configure(image=imgtk)

    def on_closing(self):
        if self.recording:
            self.stop_recording()
        print("Shutting down RealSense pipeline...")
        self.pipeline.stop()
        self.window.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = RealSenseDashboardRecorder(root, "RealSense - Cable Tracking (Raw Recorder)")
    root.mainloop()
