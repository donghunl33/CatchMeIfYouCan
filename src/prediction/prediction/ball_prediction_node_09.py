#!/usr/bin/env python3
"""
Ball Prediction Node 09 (ArUco Frame Analysis - Pose Only)
----------------------------------------------------------
Subscribes:
    /kinova/ball/init_pose   (PoseStamped)  - ball position in ArUco frame

This version works entirely in ArUco frame for debugging/analysis:
    - No transformation to robot frame
    - Velocity calculated from consecutive poses
    - ZY plot (Z = depth towards robot, Y = height with gravity)
    - Shows valid points based on velocity filter
"""

import rclpy
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import PoseStamped
import matplotlib.pyplot as plt
from datetime import datetime
import time


class BallPredictionNode(Node):

    def __init__(self):
        super().__init__("ball_prediction_node_09")

        # Subscriber (pose only - velocity calculated from consecutive poses)
        self.pose_sub = self.create_subscription(
            PoseStamped, "/kinova/ball/init_pose", self._pose_cb, 10
        )

        # Publisher for goal pose
        self.goal_pub = self.create_publisher(PoseStamped, "/kinova/goal_pose", 10)

        # Prediction parameters (ArUco frame)
        # Catching plane: robot X_GOAL=0.576m, ArUco is 1.591m in front of robot
        # So in ArUco frame: Z_GOAL = -1.591 + 0.576 = -1.015m
        self.Z_GOAL = -1.015  # Catching plane Z position (ArUco frame)
        self.g = 9.81         # Gravity magnitude (applied in -Y direction in ArUco)
        self.goal_sent = False
        
        # Prediction result storage
        self.prediction = None  # Will store: {'x': x_pred, 'y': y_pred, 't': t_hit, 'pos0': (x0,y0,z0), 'vel': (vx,vy,vz)}
        
        # -----------------------------------------------------
        # ArUco → Robot (base_link) Transform
        # -----------------------------------------------------
        self.t_ar_to_robot = np.array([1.591, -0.28, 0.88], dtype=float)
        # Rotation: robot_x = aruco_z, robot_y = aruco_x, robot_z = aruco_y
        self.R_ar_to_robot = np.array([
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 0]
        ], dtype=float)
        
        # Robot EEF initial position (base_link frame)
        self.EEF_INIT = np.array([0.576, 0.0028, 0.4288], dtype=float)

        # -----------------------------------------------------
        # Valid velocity range filters (ArUco frame)
        # ArUco frame: X=horizontal, Y=vertical(up), Z=depth(towards robot)
        # -----------------------------------------------------
        self.VX_MIN = -3.0   # m/s (horizontal movement)
        self.VX_MAX = 3.0    # m/s
        self.VY_MIN = 1.0    # m/s (ball moving up or coming down with speed)
        self.VY_MAX = 5.0    # m/s
        self.VZ_MIN = -5.0   # m/s (ball moving towards robot = negative Z)
        self.VZ_MAX = -1.0   # m/s

        # -----------------------------------------------------
        # Position filter: 2 consecutive z values must be > Z_MIN
        # -----------------------------------------------------
        self.Z_MIN = 0.3     # meters (ArUco frame Z)

        # State
        self.prev_pos_aruco = None
        self.prev_z = None   # Previous z value for 2-consecutive check
        self.prev_time = None
        self.last_time = None
        self.RESET_TIMEOUT = 1.0

        # -----------------------------------------------------
        # Debug: Recording for visualization
        # -----------------------------------------------------
        self.debug_enabled = True
        
        # Position history: list of (timestamp, x, y, z) in ArUco frame
        self.pos_history = []
        
        # Velocity history: list of (timestamp, vx, vy, vz, is_valid) - calculated from poses
        self.vel_history = []
        
        # Timing
        self.first_valid_vel_time = None
        self.first_valid_vel_ros_time = None
        self.first_invalid_vel_ros_time = None
        self.invalid_vel_count = 0
        self.total_vel_count = 0
        
        # For delayed figure display
        self.SAMPLES_AFTER_VALID = 60
        self.samples_after_valid_count = 0
        self.figure_shown = False
        self.first_valid_detected = False

        # Timer to check for trajectory end (when no new messages arrive)
        self.timeout_timer = self.create_timer(0.5, self._check_timeout)

        self.get_logger().info(
            f"Ball Prediction Node 09 (ArUco Frame - Pose Only) started.\n"
            f"  Working in ArUco frame (no transform)\n"
            f"  Velocity calculated from consecutive poses\n"
            f"  Catching plane: z = {self.Z_GOAL:.3f}m (robot X_GOAL=0.576)\n"
            f"  Gravity: g = {self.g} m/s² in -Y direction\n"
            f"  VALID condition: 2 consecutive z > {self.Z_MIN}m AND velocity in range\n"
            f"  Velocity filters (ArUco frame):\n"
            f"    vx: ({self.VX_MIN}, {self.VX_MAX}) m/s\n"
            f"    vy: ({self.VY_MIN}, {self.VY_MAX}) m/s\n"
            f"    vz: ({self.VZ_MIN}, {self.VZ_MAX}) m/s"
        )

    # ---------------------------------------------------------
    # Validate velocity is within acceptable range (ArUco frame)
    # ---------------------------------------------------------
    def _is_valid_velocity(self, vel_aruco):
        """Check if velocity is within valid range."""
        vx, vy, vz = vel_aruco[0], vel_aruco[1], vel_aruco[2]
        
        if not (self.VX_MIN < vx < self.VX_MAX):
            return False, f"vx={vx:.3f} out of range ({self.VX_MIN}, {self.VX_MAX})"
        
        if not (self.VY_MIN < vy < self.VY_MAX):
            return False, f"vy={vy:.3f} out of range ({self.VY_MIN}, {self.VY_MAX})"
        
        if not (self.VZ_MIN < vz < self.VZ_MAX):
            return False, f"vz={vz:.3f} out of range ({self.VZ_MIN}, {self.VZ_MAX})"
        
        return True, ""

    # ---------------------------------------------------------
    # Convert ArUco frame to Robot base_link frame
    # ---------------------------------------------------------
    def _aruco_to_robot(self, pos_aruco):
        """
        Convert position from ArUco frame to Robot base_link frame.
        
        ArUco frame: X=horizontal, Y=vertical(up), Z=depth(towards robot)
        Robot frame: X=forward, Y=left, Z=up
        
        Transform: p_robot = R @ p_aruco + t
        Where R maps: robot_x=aruco_z, robot_y=aruco_x, robot_z=aruco_y
        """
        p_ar = np.array(pos_aruco, dtype=float).reshape(3, 1)
        p_robot = self.R_ar_to_robot @ p_ar + self.t_ar_to_robot.reshape(3, 1)
        return p_robot.flatten()

    # ---------------------------------------------------------
    # Predict ball position at catching plane (ArUco frame)
    # ---------------------------------------------------------
    def _predict_at_plane(self, pos_aruco, vel_aruco):
        """
        Predict where the ball will be when it reaches Z_GOAL plane.
        
        ArUco frame:
            X = horizontal (left/right)
            Y = vertical (up, gravity in -Y)
            Z = depth (towards robot, negative when closer)
        
        Physics:
            x(t) = x0 + vx * t
            y(t) = y0 + vy * t - 0.5 * g * t^2  (gravity in -Y)
            z(t) = z0 + vz * t
        
        Find t when z(t) = Z_GOAL:
            t_hit = (Z_GOAL - z0) / vz
        """
        x0, y0, z0 = pos_aruco[0], pos_aruco[1], pos_aruco[2]
        vx, vy, vz = vel_aruco[0], vel_aruco[1], vel_aruco[2]
        
        # Time to reach catching plane
        if abs(vz) < 0.01:
            self.get_logger().warn("vz too small, cannot predict")
            return None
        
        t_hit = (self.Z_GOAL - z0) / vz
        
        if t_hit < 0:
            self.get_logger().warn(f"t_hit={t_hit:.3f}s is negative, ball moving away from plane")
            return None
        
        # Predicted position at catching plane (ArUco frame)
        x_pred = x0 + vx * t_hit
        y_pred = y0 + vy * t_hit - 0.5 * self.g * t_hit * t_hit  # gravity in -Y
        z_pred = self.Z_GOAL  # By definition
        
        # Convert to robot base_link frame
        pos_pred_aruco = np.array([x_pred, y_pred, z_pred])
        pos_pred_robot = self._aruco_to_robot(pos_pred_aruco)
        
        self.get_logger().info(
            f"PREDICTION:\n"
            f"  ArUco frame: x={x_pred:.3f}, y={y_pred:.3f}, z={z_pred:.3f}\n"
            f"  Robot frame: X={pos_pred_robot[0]:.3f}, Y={pos_pred_robot[1]:.3f}, Z={pos_pred_robot[2]:.3f}\n"
            f"  EEF init:    X={self.EEF_INIT[0]:.3f}, Y={self.EEF_INIT[1]:.3f}, Z={self.EEF_INIT[2]:.3f}\n"
            f"  Time to hit: {t_hit:.3f}s"
        )
        
        return {
            'x': x_pred,
            'y': y_pred,
            'z': z_pred,
            't': t_hit,
            'pos0': (x0, y0, z0),
            'vel': (vx, vy, vz),
            # Robot frame
            'robot_x': pos_pred_robot[0],
            'robot_y': pos_pred_robot[1],
            'robot_z': pos_pred_robot[2],
        }

    # ---------------------------------------------------------
    # Pose callback (ArUco frame)
    # ---------------------------------------------------------
    def _pose_cb(self, msg: PoseStamped):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        
        # Reset check - also show figure if trajectory ended before collecting enough samples
        if self.last_time is not None and t - self.last_time > self.RESET_TIMEOUT:
            # Trajectory ended (gap in data)
            if not self.figure_shown and self.first_valid_detected and len(self.pos_history) > 0:
                # Show figure with whatever samples we have
                self.get_logger().info(f"Trajectory ended with {self.samples_after_valid_count} samples (< {self.SAMPLES_AFTER_VALID}), showing figure...")
                self._show_debug_plot()
                self.figure_shown = True
            if self.figure_shown:
                self._reset()
        self.last_time = t

        # Extract position in ArUco frame (no transform!)
        pos_aruco = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z
        ], dtype=float)

        # Record position
        if self.debug_enabled and not self.figure_shown:
            self.pos_history.append((t, pos_aruco[0], pos_aruco[1], pos_aruco[2]))

        # Current z value
        z_curr = pos_aruco[2]

        # Calculate velocity from consecutive poses
        if self.prev_pos_aruco is not None and self.prev_time is not None:
            dt = t - self.prev_time
            if dt > 0:
                vel_aruco = (pos_aruco - self.prev_pos_aruco) / dt
                self.total_vel_count += 1
                
                # =====================================================
                # VALIDITY CHECK: 2 consecutive z > Z_MIN AND velocity in range
                # =====================================================
                z_prev = self.prev_z if self.prev_z is not None else 0
                
                # Check position: 2 consecutive z values > Z_MIN
                z_valid = (z_prev > self.Z_MIN) and (z_curr > self.Z_MIN)
                
                # Check velocity ranges
                vel_valid, vel_reason = self._is_valid_velocity(vel_aruco)
                
                # Combined validity
                is_valid = z_valid and vel_valid
                
                # Build reason string
                if not z_valid:
                    reason = f"z check failed: z_prev={z_prev:.3f}, z_curr={z_curr:.3f} (need both > {self.Z_MIN})"
                elif not vel_valid:
                    reason = vel_reason
                else:
                    reason = ""
                
                # Record velocity with validity
                if self.debug_enabled and not self.figure_shown:
                    self.vel_history.append((
                        t,
                        vel_aruco[0],
                        vel_aruco[1],
                        vel_aruco[2],
                        is_valid
                    ))

                if not is_valid:
                    if not self.first_valid_detected:
                        self.invalid_vel_count += 1
                        if self.first_invalid_vel_ros_time is None:
                            self.first_invalid_vel_ros_time = t
                    # Log every 5th invalid to reduce spam but see what's happening
                    if self.total_vel_count <= 10 or self.total_vel_count % 5 == 0:
                        self.get_logger().info(f"Invalid #{self.total_vel_count}: z_prev={z_prev:.3f}, z_curr={z_curr:.3f}, vel=({vel_aruco[0]:.2f}, {vel_aruco[1]:.2f}, {vel_aruco[2]:.2f}) | {reason}")
                else:
                    # First valid detected (both z check AND velocity check passed)
                    if not self.first_valid_detected:
                        self.first_valid_detected = True
                        self.first_valid_vel_time = time.perf_counter()
                        self.first_valid_vel_ros_time = t
                        self.get_logger().info(
                            f"First VALID (after {self.invalid_vel_count} invalid):\n"
                            f"  z_prev={z_prev:.3f}, z_curr={z_curr:.3f} (both > {self.Z_MIN}) ✓\n"
                            f"  vel=({vel_aruco[0]:.3f}, {vel_aruco[1]:.3f}, {vel_aruco[2]:.3f}) ✓"
                        )
                        
                        # Make prediction at first valid point
                        self.prediction = self._predict_at_plane(pos_aruco, vel_aruco)

                # Count samples after first valid
                if self.first_valid_detected:
                    self.samples_after_valid_count += 1
                    
                    # Show figure after collecting enough samples
                    if self.samples_after_valid_count >= self.SAMPLES_AFTER_VALID and not self.figure_shown:
                        self._show_debug_plot()
                        self.figure_shown = True

        # Store for next iteration
        self.prev_pos_aruco = pos_aruco.copy()
        self.prev_z = z_curr
        self.prev_time = t

    # ---------------------------------------------------------
    # Reset state
    # ---------------------------------------------------------
    def _reset(self):
        self.prev_pos_aruco = None
        self.prev_z = None
        self.prev_time = None
        self.goal_sent = False
        self.prediction = None
        
        self.pos_history = []
        self.vel_history = []
        self.first_valid_vel_time = None
        self.first_valid_vel_ros_time = None
        self.first_invalid_vel_ros_time = None
        self.invalid_vel_count = 0
        self.total_vel_count = 0
        self.samples_after_valid_count = 0
        self.figure_shown = False
        self.first_valid_detected = False
        
        self.get_logger().info("State reset for next trajectory.")

    # ---------------------------------------------------------
    # Timer callback: Check for trajectory timeout
    # ---------------------------------------------------------
    def _check_timeout(self):
        """Periodically check if trajectory has ended and we should show figure."""
        if self.figure_shown:
            return
        
        if self.last_time is None:
            return
        
        # Get current ROS time
        current_time = self.get_clock().now().nanoseconds * 1e-9
        
        # Check if enough time has passed since last message
        time_since_last = current_time - self.last_time
        
        if time_since_last > self.RESET_TIMEOUT:
            if self.first_valid_detected and len(self.pos_history) > 0:
                self.get_logger().info(
                    f"Trajectory ended (no data for {time_since_last:.2f}s). "
                    f"Collected {self.samples_after_valid_count} samples after first valid. Showing figure..."
                )
                self._show_debug_plot()
                self.figure_shown = True

    # ---------------------------------------------------------
    # Debug: Show visualization plot (ArUco frame)
    # ---------------------------------------------------------
    def _show_debug_plot(self):
        """Display debug visualization in ArUco frame."""
        if not self.pos_history:
            return

        # Get rosbag timestamp from first position
        rosbag_timestamp = self.pos_history[0][0]  # First element's timestamp
        rosbag_time_str = datetime.fromtimestamp(rosbag_timestamp).strftime('%Y-%m-%d %H:%M:%S')
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f"Ball Trajectory Analysis - Rosbag: {rosbag_time_str}", 
                    fontsize=14, fontweight='bold')

        # ----- Plot 1: ZY Position (ArUco frame) -----
        # Z = depth (horizontal axis), Y = height (vertical axis)
        ax1 = axes[0, 0]
        ax1.set_title("Ball Trajectory ZY (ArUco Frame)", fontsize=12)
        
        pos_arr = np.array(self.pos_history)
        z_vals = pos_arr[:, 3]  # ArUco Z (depth)
        y_vals = pos_arr[:, 2]  # ArUco Y (height)
        
        # Color by time
        colors = plt.cm.viridis(np.linspace(0, 1, len(z_vals)))
        ax1.scatter(z_vals, y_vals, c=colors, s=30, label='Trajectory')
        
        # Mark start and end
        ax1.scatter([z_vals[0]], [y_vals[0]], s=200, c='green', marker='o', 
                   label=f'Start', zorder=5, edgecolors='darkgreen', linewidths=2)
        ax1.scatter([z_vals[-1]], [y_vals[-1]], s=200, c='red', marker='s', 
                   label=f'End', zorder=5, edgecolors='darkred', linewidths=2)
        
        # Mark first valid velocity point
        first_valid_idx = None
        if self.first_valid_vel_ros_time is not None:
            for i, (pt, px, py, pz) in enumerate(self.pos_history):
                if pt >= self.first_valid_vel_ros_time:
                    ax1.scatter([pz], [py], s=300, c='magenta', marker='*', 
                               label='First Valid', zorder=6, edgecolors='purple', linewidths=2)
                    first_valid_idx = i
                    break
        
        # Draw Z_MIN threshold line (vertical line since Z is on x-axis)
        ax1.axvline(x=self.Z_MIN, color='orange', linestyle='--', linewidth=2, 
                   label=f'Z_MIN={self.Z_MIN}m')
        
        # Draw catching plane (Z_GOAL)
        ax1.axvline(x=self.Z_GOAL, color='cyan', linestyle='-', linewidth=3, 
                   label=f'Catch plane z={self.Z_GOAL:.2f}m')
        
        # Show prediction point if available (no trajectory line - just the point)
        if self.prediction is not None:
            pred = self.prediction
            y_pred = pred['y']
            
            # Draw predicted point at catching plane
            ax1.scatter([self.Z_GOAL], [y_pred], s=400, c='cyan', marker='D', 
                       label=f'Predicted (y={y_pred:.3f})', zorder=7, 
                       edgecolors='darkblue', linewidths=2)
        
        ax1.set_xlabel('Z (depth towards robot) [m]', fontsize=11)
        ax1.set_ylabel('Y (height) [m]', fontsize=11)
        ax1.legend(loc='upper right', fontsize=7)
        ax1.grid(True, alpha=0.3)
        ax1.invert_xaxis()  # Invert so closer to robot is on the right

        # ----- Plot 2: Velocity History (calculated from poses) -----
        ax2 = axes[0, 1]
        ax2.set_title("Velocity History (from Pose Diff)", fontsize=12)
        
        if self.vel_history:
            vel_arr = np.array([(t, vx, vy, vz, int(v)) for t, vx, vy, vz, v in self.vel_history])
            t0 = vel_arr[0, 0]
            t_vel = vel_arr[:, 0] - t0
            
            ax2.plot(t_vel, vel_arr[:, 1], 'r-', label='Vx', linewidth=2)
            ax2.plot(t_vel, vel_arr[:, 2], 'g-', label='Vy', linewidth=2)
            ax2.plot(t_vel, vel_arr[:, 3], 'b-', label='Vz', linewidth=2)
            
            # Draw velocity filter ranges
            ax2.axhspan(self.VX_MIN, self.VX_MAX, alpha=0.1, color='red')
            ax2.axhline(y=self.VX_MIN, color='red', linestyle='--', alpha=0.5, linewidth=1)
            ax2.axhline(y=self.VX_MAX, color='red', linestyle='--', alpha=0.5, linewidth=1)
            
            ax2.axhspan(self.VY_MIN, self.VY_MAX, alpha=0.1, color='green')
            ax2.axhline(y=self.VY_MIN, color='green', linestyle='--', alpha=0.5, linewidth=1)
            ax2.axhline(y=self.VY_MAX, color='green', linestyle='--', alpha=0.5, linewidth=1)
            
            ax2.axhspan(self.VZ_MIN, self.VZ_MAX, alpha=0.1, color='blue')
            ax2.axhline(y=self.VZ_MIN, color='blue', linestyle='--', alpha=0.5, linewidth=1)
            ax2.axhline(y=self.VZ_MAX, color='blue', linestyle='--', alpha=0.5, linewidth=1)
            
            # Mark first valid velocity
            for i, (tt, vx, vy, vz, valid) in enumerate(self.vel_history):
                if valid:
                    ax2.axvline(x=t_vel[i], color='magenta', linestyle='-', linewidth=2, 
                               label='1st valid')
                    break
            
            # Mark valid points with green dots
            for i, (tt, vx, vy, vz, valid) in enumerate(self.vel_history):
                if valid:
                    ax2.scatter([t_vel[i]], [vy], c='lime', s=50, zorder=5, marker='o')
        
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Velocity (m/s)')
        ax2.legend(loc='upper right', fontsize=8)
        ax2.grid(True, alpha=0.3)

        # ----- Plot 3: XYZ Position over time -----
        ax3 = axes[1, 0]
        ax3.set_title("Position vs Time (ArUco Frame)", fontsize=12)
        
        t0 = pos_arr[0, 0]
        t_pos = pos_arr[:, 0] - t0
        
        ax3.plot(t_pos, pos_arr[:, 1], 'r-', label='X', linewidth=2)
        ax3.plot(t_pos, pos_arr[:, 2], 'g-', label='Y (height)', linewidth=2)
        ax3.plot(t_pos, pos_arr[:, 3], 'b-', label='Z (depth)', linewidth=2)
        
        # Draw Z_MIN threshold line
        ax3.axhline(y=self.Z_MIN, color='orange', linestyle='--', linewidth=2, 
                   label=f'Z_MIN={self.Z_MIN}m')
        
        # Draw Z_GOAL (catching plane) line
        ax3.axhline(y=self.Z_GOAL, color='cyan', linestyle='-', linewidth=2, 
                   label=f'Z_GOAL={self.Z_GOAL:.2f}m')
        
        # Mark first valid velocity time
        first_valid_t_rel = None
        if self.first_valid_vel_ros_time is not None:
            for i, (pt, px, py, pz) in enumerate(self.pos_history):
                if pt >= self.first_valid_vel_ros_time:
                    first_valid_t_rel = t_pos[i]
                    ax3.axvline(x=first_valid_t_rel, color='magenta', linestyle='-', linewidth=2, 
                               label='1st valid')
                    break
        
        # Store actual values at predicted time for summary
        self._actual_at_pred_time = None
        
        # Mark predicted arrival time and compare with actual
        if self.prediction is not None and first_valid_t_rel is not None:
            pred = self.prediction
            t_hit = pred['t']
            x_pred, y_pred = pred['x'], pred['y']
            
            # Predicted arrival time (relative to t0)
            pred_arrival_t = first_valid_t_rel + t_hit
            
            # Draw vertical line at predicted arrival time
            ax3.axvline(x=pred_arrival_t, color='cyan', linestyle='--', linewidth=3, 
                       label=f't_arrive={pred_arrival_t:.3f}s')
            
            # Find actual position at predicted arrival time (interpolate)
            actual_x, actual_y, actual_z = None, None, None
            for i in range(len(t_pos) - 1):
                if t_pos[i] <= pred_arrival_t <= t_pos[i+1]:
                    # Linear interpolation
                    alpha = (pred_arrival_t - t_pos[i]) / (t_pos[i+1] - t_pos[i])
                    actual_x = pos_arr[i, 1] + alpha * (pos_arr[i+1, 1] - pos_arr[i, 1])
                    actual_y = pos_arr[i, 2] + alpha * (pos_arr[i+1, 2] - pos_arr[i, 2])
                    actual_z = pos_arr[i, 3] + alpha * (pos_arr[i+1, 3] - pos_arr[i, 3])
                    break
            
            # If pred_arrival_t is beyond data, use last point
            if actual_x is None and pred_arrival_t > t_pos[-1]:
                actual_x, actual_y, actual_z = pos_arr[-1, 1], pos_arr[-1, 2], pos_arr[-1, 3]
                ax3.text(pred_arrival_t, 0, '(beyond data)', fontsize=8, ha='center')
            
            if actual_x is not None:
                # Mark actual X, Y, Z at predicted arrival time
                ax3.scatter([pred_arrival_t], [actual_x], s=150, c='red', marker='o', zorder=6, edgecolors='darkred', linewidths=2)
                ax3.scatter([pred_arrival_t], [actual_y], s=150, c='green', marker='o', zorder=6, edgecolors='darkgreen', linewidths=2)
                ax3.scatter([pred_arrival_t], [actual_z], s=150, c='blue', marker='o', zorder=6, edgecolors='darkblue', linewidths=2)
                
                # Mark predicted X, Y, Z at predicted arrival time
                ax3.scatter([pred_arrival_t], [x_pred], s=150, c='red', marker='D', zorder=7, edgecolors='black', linewidths=1)
                ax3.scatter([pred_arrival_t], [y_pred], s=150, c='green', marker='D', zorder=7, edgecolors='black', linewidths=1)
                ax3.scatter([pred_arrival_t], [self.Z_GOAL], s=150, c='blue', marker='D', zorder=7, edgecolors='black', linewidths=1)
                
                # Store for summary
                self._actual_at_pred_time = {
                    'x': actual_x, 'y': actual_y, 'z': actual_z,
                    'x_pred': x_pred, 'y_pred': y_pred, 'z_pred': self.Z_GOAL,
                    't': pred_arrival_t
                }
                
                # Add text annotation for errors
                x_err = x_pred - actual_x
                y_err = y_pred - actual_y
                z_err = self.Z_GOAL - actual_z
                ax3.text(0.02, 0.98, 
                        f'At t={pred_arrival_t:.3f}s:\n'
                        f'  Pred: X={x_pred:.3f}, Y={y_pred:.3f}, Z={self.Z_GOAL:.3f}\n'
                        f'  Real: X={actual_x:.3f}, Y={actual_y:.3f}, Z={actual_z:.3f}\n'
                        f'  Err:  ΔX={x_err:.3f}, ΔY={y_err:.3f}, ΔZ={z_err:.3f}',
                        transform=ax3.transAxes, fontsize=9, verticalalignment='top',
                        fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
        
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Position (m)')
        ax3.legend(loc='upper right', fontsize=7)
        ax3.grid(True, alpha=0.3)

        # ----- Plot 4: Summary Info -----
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        # Calculate timing
        time_invalid_to_valid_ms = 0.0
        if self.first_invalid_vel_ros_time and self.first_valid_vel_ros_time:
            time_invalid_to_valid_ms = (self.first_valid_vel_ros_time - self.first_invalid_vel_ros_time) * 1000.0
        
        # Get first valid velocity
        first_valid_vel = "N/A"
        for t, vx, vy, vz, valid in self.vel_history:
            if valid:
                first_valid_vel = f"({vx:.3f}, {vy:.3f}, {vz:.3f})"
                break
        
        # Get prediction info (using time-based comparison)
        pred_info = "No prediction made"
        actual_info = "N/A"
        error_info = "N/A"
        if self.prediction is not None:
            pred = self.prediction
            t_hit = pred['t']
            x_pred, y_pred = pred['x'], pred['y']
            pred_info = f"x={x_pred:.3f}, y={y_pred:.3f}, z={self.Z_GOAL:.3f} (t_hit={t_hit:.3f}s)"
            
            # Use actual values at predicted time (computed in Position vs Time plot)
            if hasattr(self, '_actual_at_pred_time') and self._actual_at_pred_time is not None:
                actual = self._actual_at_pred_time
                actual_info = f"x={actual['x']:.3f}, y={actual['y']:.3f}, z={actual['z']:.3f} (at t={actual['t']:.3f}s)"
                
                x_error = x_pred - actual['x']
                y_error = y_pred - actual['y']
                z_error = self.Z_GOAL - actual['z']
                error_info = f"Δx={x_error:.3f}, Δy={y_error:.3f}, Δz={z_error:.3f}"
        
        # Get robot frame prediction info
        robot_pred_info = "N/A"
        if self.prediction is not None:
            pred = self.prediction
            robot_pred_info = f"X={pred['robot_x']:.3f}, Y={pred['robot_y']:.3f}, Z={pred['robot_z']:.3f}"
        
        summary_lines = [
            "━━━━━━━━ ARUCO FRAME ━━━━━━━━",
            f"Predicted: {pred_info}",
            f"Actual:    {actual_info}",
            f"Error:     {error_info}",
            "",
            f"━━━━━━━━ ROBOT FRAME ━━━━━━━━",
            f"Predicted goal: {robot_pred_info}",
            f"EEF init:  X={self.EEF_INIT[0]:.3f}, Y={self.EEF_INIT[1]:.3f}, Z={self.EEF_INIT[2]:.3f}",
            "",
            f"━━━━━━━━ STATS ━━━━━━━━",
            f"Invalid before valid: {self.invalid_vel_count}",
            f"First valid vel: {first_valid_vel}",
        ]
        
        summary_text = '\n'.join(summary_lines)
        ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

        # ----- Plot 5: Robot Frame YZ (Goal vs EEF) -----
        ax5 = axes[0, 2]
        ax5.set_title("Goal Position YZ (Robot Frame)", fontsize=12)
        
        # Plot EEF initial position
        ax5.scatter([self.EEF_INIT[1]], [self.EEF_INIT[2]], s=400, c='blue', marker='o',
                   label=f'EEF Init (Y={self.EEF_INIT[1]:.3f}, Z={self.EEF_INIT[2]:.3f})',
                   zorder=5, edgecolors='darkblue', linewidths=2)
        
        # Plot predicted goal position in robot frame
        if self.prediction is not None:
            pred = self.prediction
            ax5.scatter([pred['robot_y']], [pred['robot_z']], s=400, c='red', marker='*',
                       label=f'Goal (Y={pred["robot_y"]:.3f}, Z={pred["robot_z"]:.3f})',
                       zorder=6, edgecolors='darkred', linewidths=2)
            
            # Draw line from EEF to goal
            ax5.plot([self.EEF_INIT[1], pred['robot_y']], 
                    [self.EEF_INIT[2], pred['robot_z']], 
                    'g--', linewidth=2, alpha=0.7, label='Movement')
            
            # Calculate distance
            dy = pred['robot_y'] - self.EEF_INIT[1]
            dz = pred['robot_z'] - self.EEF_INIT[2]
            dist = np.sqrt(dy**2 + dz**2)
            ax5.text(0.02, 0.98, 
                    f'ΔY={dy:.3f}m, ΔZ={dz:.3f}m\nDist={dist:.3f}m',
                    transform=ax5.transAxes, fontsize=10, verticalalignment='top',
                    fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9))
        
        ax5.set_xlabel('Y (robot left/right) [m]', fontsize=11)
        ax5.set_ylabel('Z (robot up) [m]', fontsize=11)
        ax5.legend(loc='upper right', fontsize=8)
        ax5.grid(True, alpha=0.3)
        ax5.set_aspect('equal', adjustable='box')
        
        # ----- Plot 6: Empty or additional info -----
        ax6 = axes[1, 2]
        ax6.axis('off')
        
        # Show coordinate transform info
        transform_info = [
            "━━━━ COORDINATE TRANSFORM ━━━━",
            "",
            "ArUco → Robot:",
            "  robot_X = aruco_Z + 1.591",
            "  robot_Y = aruco_X - 0.28",
            "  robot_Z = aruco_Y + 0.88",
            "",
            "━━━━ VALIDITY FILTERS ━━━━",
            f"Z pos: 2 consecutive > {self.Z_MIN}m",
            f"Vx: ({self.VX_MIN}, {self.VX_MAX}) m/s",
            f"Vy: ({self.VY_MIN}, {self.VY_MAX}) m/s",
            f"Vz: ({self.VZ_MIN}, {self.VZ_MAX}) m/s",
        ]
        ax6.text(0.05, 0.95, '\n'.join(transform_info), transform=ax6.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.9))

        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)

        self.get_logger().info("Debug plot displayed.")


def main(args=None):
    rclpy.init(args=args)
    node = BallPredictionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
