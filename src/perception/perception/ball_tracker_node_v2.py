#!/usr/bin/env python3
"""
ROS 2 node that streams RealSense RGB-D frames, detects a yellow ball,
and publishes its pose/twist in the Kinova base_link frame.

V2: Uses DUAL ArUco markers (ID 7 and ID 6) for improved calibration accuracy.
    Markers have known physical displacement for cross-validation and averaging.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Deque, Optional, Tuple, Dict

import numpy as np
import cv2

try:
    import pyrealsense2 as rs
except ImportError as exc:
    raise RuntimeError(
        "pyrealsense2 is required for ball_tracker_node. "
        "Install the Intel RealSense SDK Python bindings first."
    ) from exc

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TwistStamped
from scipy.spatial.transform import Rotation as R


class BallTrackerNodeV2(Node):
    """
    V2: Dual ArUco marker calibration for improved accuracy.
    
    Uses two markers (ID 7 = primary, ID 6 = secondary) with known displacement.
    Both markers should have the same rotation, only X displacement.
    """

    def __init__(self) -> None:
        super().__init__("ball_tracker_node_v2")

        # -------- Parameters (declare before use) --------
        self.declare_parameter("serial", "")
        self.declare_parameter("frame_id", "base_link")
        self.declare_parameter("color_width", 640)
        self.declare_parameter("color_height", 480)
        self.declare_parameter("fps", 60)
        self.declare_parameter("max_depth_m", 4.5)
        self.declare_parameter("min_radius_px", 3.0)
        self.declare_parameter("publish_rate_hz", 60.0)
        self.declare_parameter("use_manual_extrinsics", False)
        self.declare_parameter("camera_translation_xyz", [0.0, 0.0, 0.0])
        self.declare_parameter("camera_quaternion_xyzw", [0.0, 0.0, 0.0, 1.0])
        
        # Dual ArUco marker parameters
        self.declare_parameter("aruco_marker_id_primary", 7)    # Primary marker (origin)
        self.declare_parameter("aruco_marker_id_secondary", 6)  # Secondary marker
        self.declare_parameter("aruco_marker_length_m", 0.10)   # 10cm markers
        # Displacement from primary to secondary marker (in primary marker's frame)
        # e.g., [0.10, 0.0, 0.0] means secondary is 10cm in +X direction from primary
        self.declare_parameter("marker_displacement_xyz", [0.10, 0.0, 0.0])
        
        self.declare_parameter("calibration_frames", 60)
        self.declare_parameter("yellow_lower_hsv", [28, 69, 75])
        self.declare_parameter("yellow_upper_hsv", [74, 255, 255])
        self.declare_parameter("velocity_window", 5)
        self.declare_parameter("show_visualization", True)
        self.declare_parameter("trail_buffer_size", 64)

        # -------- Publishers --------
        self.pose_pub = self.create_publisher(PoseStamped, "/kinova/ball/init_pose", 10)
        self.twist_pub = self.create_publisher(TwistStamped, "/kinova/ball/init_twist", 10)
        
        # Pre-allocate messages to reduce allocation overhead
        self._pose_msg = PoseStamped()
        self._pose_msg.pose.orientation.w = 1.0
        self._twist_msg = TwistStamped()

        # -------- Camera setup --------
        self.pipeline = rs.pipeline()
        self.align = rs.align(rs.stream.color)
        self.profile = self._start_pipeline()
        self.color_intr = self._get_intrinsics()
        self.color_matrix = self._build_intrinsic_matrix(self.color_intr)

        # ArUco setup (7x7x250 dictionary)
        self.aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_7X7_250)
        self.aruco_params = cv2.aruco.DetectorParameters_create()
        self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        # Dual marker IDs and displacement
        self.marker_id_primary = int(self.get_parameter("aruco_marker_id_primary").value)
        self.marker_id_secondary = int(self.get_parameter("aruco_marker_id_secondary").value)
        self.aruco_marker_length = float(self.get_parameter("aruco_marker_length_m").value)
        self.marker_displacement = np.array(
            self.get_parameter("marker_displacement_xyz").value, dtype=np.float64
        ).reshape(3, 1)

        # Calibration state
        self.use_manual = bool(self.get_parameter("use_manual_extrinsics").value)
        self.world_calibrated = self.use_manual
        
        # Separate calibration buffers for each marker
        self.calib_data_primary: list[Tuple[np.ndarray, np.ndarray]] = []   # (rvec, tvec)
        self.calib_data_secondary: list[Tuple[np.ndarray, np.ndarray]] = []
        
        self.fixed_R_cm: Optional[np.ndarray] = None
        self.fixed_t_cm: Optional[np.ndarray] = None

        if self.use_manual:
            self.R_bc, self.t_bc = self._load_camera_extrinsics()
            self.get_logger().info("Using manual camera extrinsics")
        else:
            self.get_logger().info(
                f"Dual ArUco calibration mode: waiting for markers ID={self.marker_id_primary} "
                f"and ID={self.marker_id_secondary}..."
            )

        # Runtime buffers
        self.max_depth_m = float(self.get_parameter("max_depth_m").value)
        self.min_radius_px = float(self.get_parameter("min_radius_px").value)
        self.frame_id = self.get_parameter("frame_id").value
        self.publish_period = 1.0 / float(max(1e-3, self.get_parameter("publish_rate_hz").value))
        self.yellow_lower = np.array(self.get_parameter("yellow_lower_hsv").value, dtype=np.uint8)
        self.yellow_upper = np.array(self.get_parameter("yellow_upper_hsv").value, dtype=np.uint8)
        self.velocity_window = int(self.get_parameter("velocity_window").value)
        self.samples: Deque[Tuple[rclpy.time.Time, np.ndarray]] = deque(maxlen=self.velocity_window)

        self.calibration_frames = int(self.get_parameter("calibration_frames").value)

        # Visualization params
        self.show_visualization = bool(self.get_parameter("show_visualization").value)
        trail_size = int(self.get_parameter("trail_buffer_size").value)
        self.trail_pts: Deque[Optional[Tuple[int, int]]] = deque(maxlen=trail_size)
        self.fixed_rvec: Optional[np.ndarray] = None
        self.fixed_tvec: Optional[np.ndarray] = None
        self.miss_count = 0
        self.MISS_FRAMES_KEEP = 25
        
        # Get camera info for display
        dev = self.profile.get_device()
        self.camera_name = dev.get_info(rs.camera_info.name)
        self.camera_serial = dev.get_info(rs.camera_info.serial_number)

        # Log info
        self.get_logger().info(f"ArUco K (intrinsic matrix):\n{self.color_matrix}")
        self.get_logger().info(
            f"Primary marker ID: {self.marker_id_primary}, "
            f"Secondary marker ID: {self.marker_id_secondary}, "
            f"size: {self.aruco_marker_length}m"
        )
        self.get_logger().info(
            f"Marker displacement (primary→secondary): {self.marker_displacement.flatten()} m"
        )
        if self.show_visualization:
            self.get_logger().info("Visualization enabled - press 'q' to quit, 'c' to recalibrate")
        
        # Async acquisition loop
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        self.get_logger().info("RealSense ball tracker V2 (dual marker) started.")

    # ------------------------------------------------------------------ #
    # Camera helpers
    # ------------------------------------------------------------------ #
    def _start_pipeline(self) -> rs.pipeline_profile:
        cfg = rs.config()
        serial = self.get_parameter("serial").value
        if serial:
            cfg.enable_device(serial)
        width = int(self.get_parameter("color_width").value)
        height = int(self.get_parameter("color_height").value)
        fps = int(self.get_parameter("fps").value)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        try:
            profile = self.pipeline.start(cfg)
        except RuntimeError as exc:
            self.get_logger().error("Unable to start RealSense pipeline. Check the USB connection.")
            raise
        return profile

    def _get_intrinsics(self) -> rs.intrinsics:
        stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        return stream.get_intrinsics()

    def _build_intrinsic_matrix(self, intr: rs.intrinsics) -> np.ndarray:
        return np.array([
            [intr.fx, 0, intr.ppx],
            [0, intr.fy, intr.ppy],
            [0, 0, 1]
        ], dtype=np.float32)

    def _load_camera_extrinsics(self) -> Tuple[np.ndarray, np.ndarray]:
        trans = np.array(self.get_parameter("camera_translation_xyz").value, dtype=np.float64).reshape(3, 1)
        quat_xyzw = np.array(self.get_parameter("camera_quaternion_xyzw").value, dtype=np.float64)
        if quat_xyzw.shape[0] != 4:
            raise ValueError("camera_quaternion_xyzw must have 4 elements [x,y,z,w].")
        rotation = R.from_quat(quat_xyzw).as_matrix()
        return rotation, trans

    # ------------------------------------------------------------------ #
    # Dual ArUco calibration
    # ------------------------------------------------------------------ #
    def _detect_markers(self, frame: np.ndarray) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """
        Detect ArUco markers and return poses for markers of interest.
        Returns dict: {marker_id: (rvec, tvec)}
        """
        corners, ids, _ = cv2.aruco.detectMarkers(frame, self.aruco_dict, parameters=self.aruco_params)
        
        if ids is None or len(ids) == 0:
            return {}
        
        dist_coeffs = np.array(self.color_intr.coeffs, dtype=np.float32).reshape(-1, 1)
        poses = {}
        
        for i, m_id in enumerate(ids.flatten()):
            if m_id in [self.marker_id_primary, self.marker_id_secondary]:
                rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                    corners[i], self.aruco_marker_length, self.color_matrix, dist_coeffs
                )
                poses[m_id] = (rvecs[0, 0, :], tvecs[0, 0, :])
        
        return poses

    def _calibrate_with_dual_aruco(self, frame: np.ndarray, display_frame: Optional[np.ndarray] = None) -> bool:
        """
        Calibrate using dual ArUco markers.
        Collects samples from both markers and averages them (with displacement correction).
        """
        corners, ids, _ = cv2.aruco.detectMarkers(frame, self.aruco_dict, parameters=self.aruco_params)
        
        if ids is None or len(ids) == 0:
            return False
        
        dist_coeffs = np.array(self.color_intr.coeffs, dtype=np.float32).reshape(-1, 1)
        found_any = False
        
        for i, m_id in enumerate(ids.flatten()):
            if m_id == self.marker_id_primary:
                rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                    corners[i], self.aruco_marker_length, self.color_matrix, dist_coeffs
                )
                rvec = rvecs[0, 0, :]
                tvec = tvecs[0, 0, :]
                self.calib_data_primary.append((rvec.copy(), tvec.copy()))
                found_any = True
                
                if display_frame is not None:
                    cv2.aruco.drawDetectedMarkers(display_frame, [corners[i]], np.array([[m_id]]))
                    cv2.drawFrameAxes(display_frame, self.color_matrix, dist_coeffs,
                                     rvec, tvec, self.aruco_marker_length * 1.5)
                    # Label primary marker
                    cv2.putText(display_frame, "PRIMARY", 
                               (int(corners[i][0][0][0]), int(corners[i][0][0][1]) - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                               
            elif m_id == self.marker_id_secondary:
                rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                    corners[i], self.aruco_marker_length, self.color_matrix, dist_coeffs
                )
                rvec = rvecs[0, 0, :]
                tvec = tvecs[0, 0, :]
                self.calib_data_secondary.append((rvec.copy(), tvec.copy()))
                found_any = True
                
                if display_frame is not None:
                    cv2.aruco.drawDetectedMarkers(display_frame, [corners[i]], np.array([[m_id]]))
                    cv2.drawFrameAxes(display_frame, self.color_matrix, dist_coeffs,
                                     rvec, tvec, self.aruco_marker_length * 1.5)
                    # Label secondary marker
                    cv2.putText(display_frame, "SECONDARY", 
                               (int(corners[i][0][0][0]), int(corners[i][0][0][1]) - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)
        
        return found_any

    def _finish_calibration(self) -> None:
        """
        Average calibration samples from both markers.
        Transform secondary marker pose to primary marker frame using known displacement.
        """
        total_samples = len(self.calib_data_primary) + len(self.calib_data_secondary)
        if total_samples < self.calibration_frames:
            return
        
        # Collect all poses transformed to primary marker frame
        all_rvecs = []
        all_tvecs = []
        
        # Add primary marker samples directly
        for rvec, tvec in self.calib_data_primary:
            all_rvecs.append(rvec)
            all_tvecs.append(tvec)
        
        # Transform secondary marker samples to primary frame
        for rvec_sec, tvec_sec in self.calib_data_secondary:
            R_sec, _ = cv2.Rodrigues(rvec_sec)
            tvec_sec = tvec_sec.reshape(3, 1)
            
            # Secondary marker pose in camera frame: T_cam_secondary
            # Primary marker is at: T_cam_primary = T_cam_secondary * T_secondary_primary
            # Since markers have same rotation, T_secondary_primary = [I, -displacement]
            # So: t_primary = t_secondary - R_secondary @ displacement
            tvec_primary_est = tvec_sec - R_sec @ self.marker_displacement
            
            # Rotation is the same (markers have same orientation)
            all_rvecs.append(rvec_sec)
            all_tvecs.append(tvec_primary_est.flatten())
        
        if len(all_rvecs) == 0:
            self.get_logger().error("No calibration samples collected!")
            return
        
        # Average the poses
        avg_rvec = np.mean(all_rvecs, axis=0)
        avg_tvec = np.mean(all_tvecs, axis=0)
        
        self.fixed_R_cm, _ = cv2.Rodrigues(avg_rvec)
        self.fixed_t_cm = avg_tvec.reshape(3, 1)
        
        # Store for visualization
        self.fixed_rvec = avg_rvec
        self.fixed_tvec = avg_tvec
        
        # Camera to base transform
        self.R_bc = self.fixed_R_cm.T
        self.t_bc = -self.fixed_R_cm.T @ self.fixed_t_cm
        
        self.world_calibrated = True
        
        self.get_logger().info(
            f"Dual ArUco calibration complete!\n"
            f"  Primary samples: {len(self.calib_data_primary)}\n"
            f"  Secondary samples: {len(self.calib_data_secondary)}\n"
            f"  Total samples: {total_samples}\n"
            f"  Fixed transform: t={self.fixed_t_cm.flatten()}"
        )

    # ------------------------------------------------------------------ #
    # Processing loop
    # ------------------------------------------------------------------ #
    def _capture_loop(self) -> None:
        while rclpy.ok() and not self._stop_evt.is_set():
            try:
                frames = self.pipeline.wait_for_frames()
                aligned = self.align.process(frames)
                color_frame = aligned.get_color_frame()
                depth_frame = aligned.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue
                bgr = np.asanyarray(color_frame.get_data())
            except RuntimeError as exc:
                self.get_logger().error(f"RealSense stream error: {exc}")
                continue

            display_frame = bgr.copy() if self.show_visualization else None

            # Calibration phase
            if not self.world_calibrated:
                if self._calibrate_with_dual_aruco(bgr, display_frame):
                    total = len(self.calib_data_primary) + len(self.calib_data_secondary)
                    if total % 10 == 0:
                        self.get_logger().info(
                            f"Calibrating: {total}/{self.calibration_frames} samples "
                            f"(primary={len(self.calib_data_primary)}, secondary={len(self.calib_data_secondary)})"
                        )
                    self._finish_calibration()
                else:
                    if not hasattr(self, '_no_marker_count'):
                        self._no_marker_count = 0
                    self._no_marker_count += 1
                    if self._no_marker_count % 60 == 1:
                        self.get_logger().info(
                            f"Waiting for ArUco markers (ID={self.marker_id_primary} or ID={self.marker_id_secondary})..."
                        )
                
                if self.show_visualization and display_frame is not None:
                    self._draw_calibration_progress(display_frame)
                    self._show_frame(display_frame)
                continue

            # Ball detection
            detection, ball_info = self._detect_ball_with_info(bgr, depth_frame)
            
            if detection is None:
                self.samples.clear()
                self.miss_count += 1
                if self.miss_count > self.MISS_FRAMES_KEEP:
                    self.trail_pts.appendleft(None)
                if self.show_visualization:
                    self._draw_tracking_overlay(display_frame, None, None)
                    self._show_frame(display_frame)
                continue

            self.miss_count = 0
            point_cam = detection
            point_base = self.R_bc @ point_cam.reshape(3, 1) + self.t_bc
            pos = point_base.reshape(3)
            now = self.get_clock().now()
            vel = self._estimate_velocity(now, pos)
            self._publish(now, pos, vel)
            
            if self.show_visualization and display_frame is not None:
                self._draw_tracking_overlay(display_frame, ball_info, pos)
                self._show_frame(display_frame)

    def _detect_ball_with_info(self, bgr: np.ndarray, depth: rs.depth_frame) -> Tuple[Optional[np.ndarray], Optional[dict]]:
        blurred = cv2.GaussianBlur(bgr, (11, 11), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, None)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None

        contour = max(contours, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if radius < self.min_radius_px:
            return None, None

        M = cv2.moments(contour)
        if M["m00"] == 0:
            return None, None
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        depth_m = depth.get_distance(cx, cy)
        if depth_m <= 0 or depth_m > self.max_depth_m:
            return None, None

        point_cam = np.array(
            rs.rs2_deproject_pixel_to_point(self.color_intr, [cx, cy], depth_m),
            dtype=np.float64
        )
        
        ball_info = {
            'center': (cx, cy),
            'circle_center': (int(x), int(y)),
            'radius': int(radius),
        }
        return point_cam, ball_info

    # ------------------------------------------------------------------ #
    # Visualization helpers
    # ------------------------------------------------------------------ #
    def _draw_calibration_progress(self, frame: np.ndarray) -> None:
        total_samples = len(self.calib_data_primary) + len(self.calib_data_secondary)
        progress = total_samples / self.calibration_frames
        
        bar_x, bar_y, bar_w, bar_h = 160, 240, 320, 30
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (255, 255, 255), 2)
        cv2.rectangle(frame, (bar_x + 5, bar_y + 5), 
                     (bar_x + 5 + int((bar_w - 10) * progress), bar_y + bar_h - 5), 
                     (0, 255, 0), -1)
        
        status_text = f"DUAL MARKER CALIB: {total_samples}/{self.calibration_frames}"
        cv2.putText(frame, status_text, (bar_x, bar_y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show individual marker counts
        cv2.putText(frame, f"Primary (ID {self.marker_id_primary}): {len(self.calib_data_primary)}", 
                   (bar_x, bar_y + bar_h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.putText(frame, f"Secondary (ID {self.marker_id_secondary}): {len(self.calib_data_secondary)}", 
                   (bar_x, bar_y + bar_h + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)
        
        cv2.putText(frame, f"{self.camera_name} | S/N: {self.camera_serial}", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    def _draw_tracking_overlay(self, frame: np.ndarray, ball_info: Optional[dict], 
                               pos_world: Optional[np.ndarray]) -> None:
        dist_coeffs = np.array(self.color_intr.coeffs, dtype=np.float32).reshape(-1, 1)
        
        if self.fixed_rvec is not None and self.fixed_tvec is not None:
            try:
                cv2.drawFrameAxes(frame, self.color_matrix, dist_coeffs,
                                 self.fixed_rvec, self.fixed_tvec, self.aruco_marker_length * 1.5)
                cv2.putText(frame, "WORLD LOCKED (DUAL)", (400, 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            except Exception:
                pass
        
        if ball_info is not None:
            cx, cy = ball_info['center']
            circle_x, circle_y = ball_info['circle_center']
            radius = ball_info['radius']
            
            cv2.circle(frame, (circle_x, circle_y), radius, (0, 255, 255), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            self.trail_pts.appendleft((cx, cy))
            
            if pos_world is not None:
                txt = f"World: {pos_world[0]:.3f}, {pos_world[1]:.3f}, {pos_world[2]:.3f} m"
                cv2.putText(frame, txt, (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        for i in range(1, len(self.trail_pts)):
            if self.trail_pts[i - 1] is None or self.trail_pts[i] is None:
                continue
            thickness = int(np.sqrt(self.trail_pts.maxlen / float(i + 1)) * 2.5)
            cv2.line(frame, self.trail_pts[i - 1], self.trail_pts[i], (0, 0, 255), thickness)
        
        cv2.putText(frame, f"{self.camera_name} | S/N: {self.camera_serial}", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    def _show_frame(self, frame: np.ndarray) -> None:
        cv2.imshow("Ball Tracker V2 (Dual Marker)", frame)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            self.get_logger().info("Quit requested via visualization window")
            self._stop_evt.set()
            rclpy.shutdown()
        elif key == ord('c'):
            self.world_calibrated = False
            self.calib_data_primary = []
            self.calib_data_secondary = []
            self.fixed_rvec = None
            self.fixed_tvec = None
            self.trail_pts.clear()
            self.get_logger().info("Recalibration requested...")

    def _estimate_velocity(self, stamp: rclpy.time.Time, pos: np.ndarray) -> np.ndarray:
        self.samples.append((stamp, pos.copy()))
        if len(self.samples) < 2:
            return np.zeros(3, dtype=np.float64)
        t_prev, p_prev = self.samples[-2]
        dt = (stamp - t_prev).nanoseconds / 1e9
        if dt <= 0:
            return np.zeros(3, dtype=np.float64)
        return (pos - p_prev) / dt

    def _publish(self, stamp: rclpy.time.Time, pos: np.ndarray, vel: np.ndarray) -> None:
        stamp_msg = stamp.to_msg()
        
        self._pose_msg.header.stamp = stamp_msg
        self._pose_msg.header.frame_id = self.frame_id
        self._pose_msg.pose.position.x = pos[0]
        self._pose_msg.pose.position.y = pos[1]
        self._pose_msg.pose.position.z = pos[2]
        self.pose_pub.publish(self._pose_msg)

        self._twist_msg.header.stamp = stamp_msg
        self._twist_msg.header.frame_id = self.frame_id
        self._twist_msg.twist.linear.x = vel[0]
        self._twist_msg.twist.linear.y = vel[1]
        self._twist_msg.twist.linear.z = vel[2]
        self.twist_pub.publish(self._twist_msg)

    # ------------------------------------------------------------------ #
    # Cleanup
    # ------------------------------------------------------------------ #
    def destroy_node(self) -> bool:
        self._stop_evt.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        try:
            self.pipeline.stop()
        except Exception:
            pass
        if self.show_visualization:
            cv2.destroyAllWindows()
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = BallTrackerNodeV2()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

