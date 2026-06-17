# -*- coding: utf-8 -*-
"""
================================================================================
YOLO dataset capture system for RealSense (RGB + IR + Depth + IMU + metadata)
================================================================================
Description:
    Capture system for building a knot/wrapping detection dataset.

    Features:
    1. Hardware alignment (rs.align): IR and depth aligned to the RGB frame,
       so RGB labelling coordinates also apply to the IR image.
    2. Real-time distance to target (depth): live readout on screen and saved
       per-frame in the metadata log.
    3. Live annotation (state tag): tap a key while recording to label each
       frame as WRAPPED or APPROACHING in the JSON metadata.
    4. Multithreaded recording (Queue): disk writes happen on dedicated
       worker threads so the capture loop does not drop frames.
    5. IMU sync: when an IMU is present (D435i / D455), per-frame Pitch and
       Roll are logged alongside raw accelerometer readings.
    6. Distance calibration on startup: 10 depth samples are captured at the
       center of the frame WITH the laser emitter ON, saved to JSON, and only
       then is the emitter switched OFF so the IR stream is clean for capture.
================================================================================
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import json
import time
import os
import threading
from queue import Queue
from datetime import datetime


class UltimateRealSenseRecorder:
    def __init__(self):
        # ----------------------------------------------------------------------
        # 1. Initial parameters
        # ----------------------------------------------------------------------
        self.width = 640
        self.height = 480
        self.fps = 30

        # Flags / state
        self.is_running = True
        self.is_recording = False
        self.current_tag = "NORMAL"  # NORMAL, APPROACHING, WRAPPED
        self.frame_count = 0

        # Recording queues (one per output stream) to keep the capture loop unblocked
        self.rgb_queue = Queue(maxsize=120)
        self.ir_queue = Queue(maxsize=120)

        # Metadata buffer
        self.metadata_log = []
        self.session_dir = ""

        # Latest IMU samples
        self.latest_accel = [0.0, 0.0, 0.0]
        self.latest_gyro = [0.0, 0.0, 0.0]

        # Distance calibration state
        self.depth_sensor = None
        self.calibration_samples = []
        self.baseline_distance_m = None

        # ----------------------------------------------------------------------
        # 2. Build the RealSense pipeline and streams
        # ----------------------------------------------------------------------
        self.pipeline = rs.pipeline()
        self.config = rs.config()

        # Enable color, IR, and depth
        self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        self.config.enable_stream(rs.stream.infrared, 1, self.width, self.height, rs.format.y8, self.fps)
        self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)

        # Enable IMU streams when the connected device supports them (D435i / D455 etc.)
        self.has_imu = False
        try:
            self.config.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, 63)
            self.config.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, 200)
            profile = self.pipeline.start(self.config)
            self.has_imu = True
            print("[INFO] IMU (accelerometer + gyroscope) streams enabled.")
        except Exception:
            # If the device has no IMU (e.g. D435), restart without motion streams.
            print("[WARN] IMU not detected. Starting with video streams only.")
            self.pipeline = rs.pipeline()
            self.config = rs.config()
            self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            self.config.enable_stream(rs.stream.infrared, 1, self.width, self.height, rs.format.y8, self.fps)
            self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            profile = self.pipeline.start(self.config)

        # ----------------------------------------------------------------------
        # 3. Sensor tuning
        # ----------------------------------------------------------------------
        # Keep the depth sensor handle so we can toggle the IR projector
        # (emitter) on/off around the per-session calibration step.
        try:
            self.depth_sensor = profile.get_device().first_depth_sensor()
        except Exception as e:
            print(f"[WARN] Could not access depth sensor: {e}")
            self.depth_sensor = None

        # Alignment helper: project IR + depth into the RGB frame's coordinate system.
        self.align_to = rs.stream.color
        self.align = rs.align(self.align_to)

        # The emitter stays OFF while the program is just previewing in standby.
        # It will be re-enabled on demand at the start of each recording, used
        # for the 10-frame depth-per-pixel capture, then turned off again.
        self._set_emitter(False)

        # In-memory references to the most-recent calibration set. Populated by
        # _capture_session_calibration() at the start of each recording so the
        # program can use the captured per-pixel depth images programmatically.
        # Each entry: {"rgb_path", "depth_path", "depth_array_mm", "center_distance_m"}.
        self.calibration_frames = []
        self.calibration_dir = None

        # ----------------------------------------------------------------------
        # 5. Background video writer threads (no dropped frames)
        # ----------------------------------------------------------------------
        self.rgb_writer_thread = threading.Thread(target=self._video_writer_worker, args=(self.rgb_queue, "rgb.mp4"))
        self.ir_writer_thread = threading.Thread(target=self._video_writer_worker, args=(self.ir_queue, "ir.mp4"))
        self.rgb_writer_thread.start()
        self.ir_writer_thread.start()

    def _set_emitter(self, enabled):
        """Force the IR projector ON (for accurate depth) or OFF (for clean IR).
        Whenever distance is calculated or per-pixel depth is captured, the
        emitter MUST be ON so the stereo depth solver has its projected pattern."""
        if self.depth_sensor is None:
            return
        try:
            if self.depth_sensor.supports(rs.option.emitter_enabled):
                self.depth_sensor.set_option(rs.option.emitter_enabled, 1 if enabled else 0)
                state = "ON" if enabled else "OFF"
                print(f"[INFO] IR emitter {state}.")
        except Exception as e:
            print(f"[WARN] Could not change emitter state: {e}")

    def _capture_session_calibration(self, session_dir, target_frames=10):
        """Per-recording calibration step.

        Runs at the start of EACH recording. With the emitter ON, grab
        `target_frames` frame pairs and save BOTH the RGB image and the full
        per-pixel depth map (16-bit PNG, mm/pixel) for each one. The depth
        images and a JSON index land in <session_dir>/calibration/ and are
        also kept in memory at self.calibration_frames so the running program
        can use them directly. The emitter is switched OFF once finished."""
        calib_dir = os.path.join(session_dir, "calibration")
        os.makedirs(calib_dir, exist_ok=True)

        # Fresh state for this recording.
        self.calibration_dir = calib_dir
        self.calibration_frames = []
        self.calibration_samples = []
        self.baseline_distance_m = None

        # Emitter MUST be ON while we capture per-pixel depth.
        self._set_emitter(True)

        print(f"[CALIB] Capturing {target_frames} (RGB + per-pixel depth) frame pairs "
              f"with emitter ON...")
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

            cx, cy = self.width // 2, self.height // 2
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
                # depth_array_mm: uint16 array, distance in millimeters per pixel.
                # Kept in memory so other code in this program can use it directly.
                "depth_array_mm": depth_matrix.copy(),
                "center_distance_m": distance_m,
            })
            print(f"  pair {idx:>2}/{target_frames}: center={distance_m:.3f} m  -> {os.path.basename(rgb_path)} + depth")

        if self.calibration_samples:
            self.baseline_distance_m = float(np.median(self.calibration_samples))
            print(f"[CALIB] Baseline center distance (median of {len(self.calibration_samples)}): "
                  f"{self.baseline_distance_m:.3f} m")
        else:
            print("[CALIB] WARNING: no valid frame pairs were captured.")

        # JSON index for the calibration set.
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
            print(f"[CALIB] Calibration index saved to {calib_json_path}")
        except Exception as e:
            print(f"[CALIB] Could not write calibration file: {e}")

        # Calibration done -> emitter OFF for the rest of the recording.
        self._set_emitter(False)

    def load_calibration_depth_meters(self, frame_index=0):
        """Helper: return a calibration depth map as float meters per pixel.

        Use this from anywhere in the program to read the captured per-pixel
        depth for the most recent recording. `frame_index` selects which of
        the captured calibration frames (0..N-1) to load."""
        if not self.calibration_frames:
            return None
        item = self.calibration_frames[frame_index]
        # Prefer the in-memory copy; fall back to reading the PNG.
        depth_mm = item.get("depth_array_mm")
        if depth_mm is None:
            depth_mm = cv2.imread(item["depth_path"], cv2.IMREAD_UNCHANGED)
        if depth_mm is None:
            return None
        return depth_mm.astype(np.float32) * 0.001

    def _video_writer_worker(self, queue, filename_suffix):
        """Background worker: pulls (path, frame) items from the queue and
        writes them to a single VideoWriter for this session."""
        video_writer = None
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        while self.is_running:
            if not queue.empty():
                item = queue.get()
                if item is None:  # shutdown signal
                    break

                filepath, frame = item

                # Defer VideoWriter creation until the first frame, so the
                # session directory has already been chosen.
                if video_writer is None:
                    video_writer = cv2.VideoWriter(filepath, fourcc, self.fps, (self.width, self.height))

                video_writer.write(frame)
                queue.task_done()
            else:
                time.sleep(0.005)  # avoid spinning the CPU

        if video_writer is not None:
            video_writer.release()

    def calculate_orientation(self):
        """Estimate camera pitch and roll from the accelerometer."""
        if not self.has_imu:
            return 0.0, 0.0
        ax, ay, az = self.latest_accel
        pitch = np.degrees(np.arctan2(ax, np.sqrt(ay ** 2 + az ** 2)))
        roll = np.degrees(np.arctan2(ay, az))
        return round(pitch, 2), round(roll, 2)

    def start_recording(self):
        """Initialize a new recording session.

        Each session begins with a 10-frame per-pixel depth calibration capture
        (emitter ON), then the actual video recording starts (emitter OFF)."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.session_dir = os.path.join(script_dir, "yolo_dataset", timestamp)
        os.makedirs(self.session_dir, exist_ok=True)

        # 1. Capture the 10-frame depth-per-pixel set FIRST, before any
        #    rgb.mp4 / ir.mp4 frames are recorded. Emitter on -> off inside.
        self._capture_session_calibration(self.session_dir, target_frames=10)

        # 2. Drop a session-level pointer so per-frame metadata can refer
        #    back to the calibration set.
        session_calib = {
            "timestamp": datetime.now().isoformat(),
            "sample_count": len(self.calibration_samples),
            "samples_meters": [round(s, 4) for s in self.calibration_samples],
            "baseline_distance_meters": round(self.baseline_distance_m, 4)
            if self.baseline_distance_m is not None else None,
            "calibration_dir": self.calibration_dir,
        }
        with open(os.path.join(self.session_dir, "distance_calibration.json"), "w") as f:
            json.dump(session_calib, f, indent=2)

        # 3. Begin the rgb.mp4 / ir.mp4 stream recording with emitter OFF.
        self.frame_count = 0
        self.metadata_log = []
        self.is_recording = True
        print(f"\n[START] Recording started. Output directory: {self.session_dir}")

    def stop_recording(self):
        """Finalize the session and write out the metadata JSON."""
        self.is_recording = False

        meta_filepath = os.path.join(self.session_dir, "frame_metadata.json")
        with open(meta_filepath, "w", encoding="utf-8") as f:
            json.dump(self.metadata_log, f, indent=4, ensure_ascii=False)

        print(f"[STOP] Recording stopped. Metadata for {self.frame_count} frames saved.\n")

    def run(self):
        print("\n" + "=" * 60)
        print("   YOLO Dataset Capture System (RealSense)")
        print("=" * 60)
        print(" Keyboard controls (focus must be on the OpenCV window):")
        print("  [SPACE] : tag the current frame as WRAPPED while held")
        print("  [  A  ] : tag the current frame as APPROACHING while held")
        print("  [  R  ] : toggle recording on / off")
        print("  [  Q  ] : quit")
        print("=" * 60 + "\n")

        try:
            while True:
                # Wait for the next frameset.
                frames = self.pipeline.wait_for_frames()

                # 1. Collect IMU samples (separate from video frames).
                if self.has_imu:
                    for f in frames:
                        if f.is_motion_frame():
                            motion_data = f.as_motion_frame().get_motion_data()
                            if f.get_profile().stream_type() == rs.stream.accel:
                                self.latest_accel = [motion_data.x, motion_data.y, motion_data.z]
                            elif f.get_profile().stream_type() == rs.stream.gyro:
                                self.latest_gyro = [motion_data.x, motion_data.y, motion_data.z]

                # 2. Align IR + depth to the RGB image plane.
                aligned_frames = self.align.process(frames)

                color_frame = aligned_frames.get_color_frame()
                ir_frame = aligned_frames.get_infrared_frame(1)
                depth_frame = aligned_frames.get_depth_frame()

                if not color_frame or not ir_frame or not depth_frame:
                    continue

                # Convert to numpy arrays.
                color_image = np.asanyarray(color_frame.get_data())
                ir_image = np.asanyarray(ir_frame.get_data())

                # Promote IR to 3-channel BGR for display and recording.
                ir_image_bgr = cv2.cvtColor(ir_image, cv2.COLOR_GRAY2BGR)

                # 3. Distance to the target at the center of the frame.
                # We average the central 10x10 patch and drop zero readings.
                cx, cy = self.width // 2, self.height // 2
                depth_matrix = np.asanyarray(depth_frame.get_data())
                center_zone = depth_matrix[cy - 5:cy + 5, cx - 5:cx + 5]
                valid_depths = center_zone[center_zone > 0]
                distance = np.median(valid_depths) * 0.001 if len(valid_depths) > 0 else 0.0

                # Orientation from IMU (if available).
                pitch, roll = self.calculate_orientation()

                # 4. UI overlay
                display_color = color_image.copy()
                display_ir = ir_image_bgr.copy()

                # Center crosshair on both feeds.
                for img in [display_color, display_ir]:
                    cv2.drawMarker(img, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
                    cv2.circle(img, (cx, cy), 10, (0, 255, 255), 1)

                # Read keyboard once per frame.
                key = cv2.waitKey(1) & 0xFF

                # Hold-to-tag behavior.
                if key == ord(" "):
                    self.current_tag = "WRAPPED"
                elif key == ord("a"):
                    self.current_tag = "APPROACHING"
                else:
                    self.current_tag = "NORMAL"

                # Command keys.
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    if not self.is_recording:
                        self.start_recording()
                    else:
                        self.stop_recording()

                # 5. Record (enqueue) + metadata.
                if self.is_recording:
                    self.frame_count += 1

                    rgb_path = os.path.join(self.session_dir, "rgb.mp4")
                    ir_path = os.path.join(self.session_dir, "ir.mp4")

                    # Hand the raw frames off to the writer threads.
                    self.rgb_queue.put((rgb_path, color_image))
                    self.ir_queue.put((ir_path, ir_image_bgr))

                    frame_meta = {
                        "frame_index": self.frame_count,
                        "timestamp": datetime.now().isoformat(),
                        "distance_meters": round(distance, 3),
                        "label_tag": self.current_tag,
                        "camera_pose": {
                            "pitch_deg": pitch,
                            "roll_deg": roll,
                            "raw_accel": self.latest_accel,
                        },
                    }
                    self.metadata_log.append(frame_meta)

                # Overlay text on both views.
                status_text = f"REC: ON (Frames: {self.frame_count})" if self.is_recording else "REC: STANDBY"
                status_color = (0, 0, 255) if self.is_recording else (0, 255, 0)

                tag_color = (
                    (255, 0, 255) if self.current_tag == "WRAPPED" else
                    (255, 255, 0) if self.current_tag == "APPROACHING" else
                    (200, 200, 200)
                )

                baseline_text = (
                    f"BASE: {self.baseline_distance_m:.2f} m"
                    if self.baseline_distance_m is not None else
                    "BASE: n/a"
                )

                for img in [display_color, display_ir]:
                    cv2.putText(img, status_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                    cv2.putText(img, f"TAG: {self.current_tag}", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, tag_color, 2)
                    cv2.putText(img, baseline_text, (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.putText(img, f"DIST: {distance:.2f} m", (15, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    cv2.putText(img, f"PITCH: {pitch} deg  ROLL: {roll} deg", (15, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 100), 1)
                    if distance > 1.5:
                        cv2.putText(img, "TOO FAR", (430, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 150, 255), 2)
                    elif 0.5 <= distance <= 1.5:
                        cv2.putText(img, "IDEAL ZONE", (420, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    elif 0.0 < distance < 0.5:
                        cv2.putText(img, "TOO CLOSE", (450, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 2)

                # Show RGB and IR side-by-side.
                combined_view = np.hstack((display_color, display_ir))
                cv2.imshow("Ultimate YOLO Capture Dashboard", combined_view)

        finally:
            # ----------------------------------------------------------------------
            # 6. Shutdown
            # ----------------------------------------------------------------------
            print("\n[SHUTDOWN] Stopping the system safely...")
            self.is_running = False

            if self.is_recording:
                self.stop_recording()

            # Signal the writer threads to exit.
            self.rgb_queue.put(None)
            self.ir_queue.put(None)
            self.rgb_writer_thread.join()
            self.ir_writer_thread.join()

            self.pipeline.stop()
            cv2.destroyAllWindows()
            print("[DONE] All hardware and threads released.\n")


if __name__ == "__main__":
    recorder = UltimateRealSenseRecorder()
    recorder.run()
