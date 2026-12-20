#!/usr/bin/env python3
"""
Ball Prediction Node 11 (ArUco Frame - Continuous Publishing)
-------------------------------------------------------------
Subscribes:
    /kinova/ball/init_pose   (PoseStamped)  - ball position in ArUco frame

This version continuously publishes goal_pose until ball reaches robot x < 0.7:
    - Y: Quadratic fit (parabola) - gravity in -Y direction
    - X, Z: Linear fit (1st order)
    - Requires 6 consecutive valid points (z > Z_MIN)
    - CONTINUOUS publishing until ball robot_x < 0.7
"""

import rclpy
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import PoseStamped
import matplotlib.pyplot as plt
from datetime import datetime


class BallPredictionNode(Node):

    def __init__(self):
        super().__init__("ball_prediction_node_11")

        # Subscriber
        self.pose_sub = self.create_subscription(
            PoseStamped, "/kinova/ball/init_pose", self._pose_cb, 10
        )

        # Publisher for goal pose
        self.goal_pub = self.create_publisher(PoseStamped, "/kinova/goal_pose", 10)

        # -----------------------------------------------------
        # Fitting parameters
        # -----------------------------------------------------
        Z_offset = 0.10
        self.Z_MIN = 0.5          # meters - valid point threshold
        self.N_FIT_POINTS = 7     # Number of consecutive valid points for fitting
        self.Z_GOAL = -1.015 + Z_offset    # Catching plane Z position (ArUco frame)
        self.GRAVITY_COEFF = -4.9 # Fixed ay = -g/2 for Y quadratic fit

        # Stop publishing when ball robot_x is less than this value
        self.ROBOT_X_STOP_THRESHOLD = 0.7

        # -----------------------------------------------------
        # ArUco → Robot (base_link) Transform
        # -----------------------------------------------------
        self.t_ar_to_robot = np.array([1.591, -0.28, 0.88], dtype=float)
        self.R_ar_to_robot = np.array([
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 0]
        ], dtype=float)

        # Robot EEF initial position (base_link frame)
        self.EEF_INIT = np.array([0.576, 0.0028, 0.4288], dtype=float)

        # -----------------------------------------------------
        # State
        # -----------------------------------------------------
        self.valid_points = []    # List of (t, x, y, z) for consecutive valid points
        self.all_points = []      # All received points for visualization
        self.last_time = None
        self.RESET_TIMEOUT = 1.0
        self.fit_done = False
        self.prediction = None
        self.fit_coeffs = None    # Will store {'x': [a, b], 'y': [a, b, c], 'z': [a, b]}
        self.figure_shown = False
        self.publishing_active = False  # Flag for continuous publishing

        # Timer for timeout check
        self.timeout_timer = self.create_timer(0.5, self._check_timeout)
        
        # Timer for continuous goal publishing (30 Hz)
        self.publish_timer = self.create_timer(1.0/30.0, self._publish_goal_timer_cb)

        self.get_logger().info(
            f"Ball Prediction Node 11 (Continuous Publishing) started.\n"
            f"  Working in ArUco frame\n"
            f"  Fitting: Y=quadratic (ay={self.GRAVITY_COEFF} fixed), X/Z=linear\n"
            f"  Requires {self.N_FIT_POINTS} consecutive points with z > {self.Z_MIN}m\n"
            f"  Catching plane: z = {self.Z_GOAL}m\n"
            f"  CONTINUOUS publishing until robot_x < {self.ROBOT_X_STOP_THRESHOLD}m"
        )

    # ---------------------------------------------------------
    # Convert ArUco frame to Robot base_link frame
    # ---------------------------------------------------------
    def _aruco_to_robot(self, pos_aruco):
        p_ar = np.array(pos_aruco, dtype=float).reshape(3, 1)
        p_robot = self.R_ar_to_robot @ p_ar + self.t_ar_to_robot.reshape(3, 1)
        return p_robot.flatten()

    # ---------------------------------------------------------
    # Pose callback
    # ---------------------------------------------------------
    def _pose_cb(self, msg: PoseStamped):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        # Reset check
        if self.last_time is not None and t - self.last_time > self.RESET_TIMEOUT:
            if self.figure_shown:
                self._reset()
        self.last_time = t

        # Extract position
        x = msg.pose.position.x
        y = msg.pose.position.y
        z = msg.pose.position.z

        # Convert current ball position to robot frame for threshold check
        current_robot_pos = self._aruco_to_robot([x, y, z])
        current_robot_x = current_robot_pos[0]

        # Check if ball has passed the threshold (stop publishing)
        if self.publishing_active and current_robot_x < self.ROBOT_X_STOP_THRESHOLD:
            self.get_logger().info(
                f"Ball passed threshold! robot_x={current_robot_x:.3f} < {self.ROBOT_X_STOP_THRESHOLD}. Stopping publishing."
            )
            self.publishing_active = False

        # Record all points for visualization
        if not self.figure_shown:
            self.all_points.append((t, x, y, z))

        # Check if this is a valid point (z > Z_MIN)
        is_valid = z > self.Z_MIN

        if not self.fit_done:
            if is_valid:
                self.valid_points.append((t, x, y, z))
                self.get_logger().debug(f"Valid point #{len(self.valid_points)}: z={z:.3f}")

                # Check if we have enough consecutive valid points
                if len(self.valid_points) >= self.N_FIT_POINTS:
                    self._do_fitting()
            else:
                # Reset valid points if we get an invalid point before collecting enough
                if len(self.valid_points) > 0:
                    self.get_logger().info(
                        f"Invalid point (z={z:.3f}), resetting. Had {len(self.valid_points)} valid points."
                    )
                self.valid_points = []

    # ---------------------------------------------------------
    # Timer callback for continuous goal publishing
    # ---------------------------------------------------------
    def _publish_goal_timer_cb(self):
        """Continuously publish goal pose at 30Hz while publishing is active."""
        if not self.publishing_active or self.prediction is None:
            return
        
        self._publish_goal_pose(self.prediction)

    # ---------------------------------------------------------
    # Perform curve fitting
    # ---------------------------------------------------------
    def _do_fitting(self):
        """Fit curves to the first N_FIT_POINTS valid points."""
        points = np.array(self.valid_points[:self.N_FIT_POINTS])
        t_vals = points[:, 0]
        x_vals = points[:, 1]
        y_vals = points[:, 2]
        z_vals = points[:, 3]

        # Normalize time to start from 0
        t0 = t_vals[0]
        t_norm = t_vals - t0

        # Fit X: linear (1st order) - x = ax*t + bx
        coeff_x = np.polyfit(t_norm, x_vals, 1)

        # Fit Y: quadratic with FIXED ay = -4.9 (gravity)
        # Y(t) = ay*t² + by*t + cy  where ay = -4.9 is fixed
        # Rearrange: Y - ay*t² = by*t + cy
        # So we fit linear to (Y - ay*t²) vs t
        ay = self.GRAVITY_COEFF  # Fixed at -4.9
        y_adjusted = y_vals - ay * t_norm * t_norm  # Y - ay*t²
        coeff_y_linear = np.polyfit(t_norm, y_adjusted, 1)  # [by, cy]
        by, cy = coeff_y_linear[0], coeff_y_linear[1]
        coeff_y = np.array([ay, by, cy])

        # Fit Z: linear (1st order) - z = az*t + bz
        coeff_z = np.polyfit(t_norm, z_vals, 1)

        self.fit_coeffs = {
            'x': coeff_x,  # [ax, bx]
            'y': coeff_y,  # [ay, by, cy] where ay is fixed
            'z': coeff_z,  # [az, bz]
            't0': t0
        }

        self.get_logger().info(
            f"Curve fitting done with {self.N_FIT_POINTS} points:\n"
            f"  X(t) = {coeff_x[0]:.4f}*t + {coeff_x[1]:.4f}\n"
            f"  Y(t) = {ay:.4f}*t² + {by:.4f}*t + {cy:.4f}  (ay fixed = -g/2)\n"
            f"  Z(t) = {coeff_z[0]:.4f}*t + {coeff_z[1]:.4f}"
        )

        # Calculate intersection with catching plane
        self._calculate_intersection()
        self.fit_done = True
        
        # Start continuous publishing
        self.publishing_active = True
        self.get_logger().info("Started CONTINUOUS goal publishing...")

    # ---------------------------------------------------------
    # Calculate intersection with a plane at given Z
    # ---------------------------------------------------------
    def _calculate_plane_intersection(self, z_plane):
        """Find where the fitted trajectory intersects a plane at z_plane."""
        if self.fit_coeffs is None:
            return None

        az, bz = self.fit_coeffs['z']
        ax, bx = self.fit_coeffs['x']
        ay, by, cy = self.fit_coeffs['y']

        # Solve Z(t) = z_plane  =>  az*t + bz = z_plane  =>  t = (z_plane - bz) / az
        if abs(az) < 1e-6:
            self.get_logger().warn("Z slope too small, cannot calculate intersection")
            return None

        t_hit = (z_plane - bz) / az

        # Calculate X and Y at t_hit
        x_pred = ax * t_hit + bx
        y_pred = ay * t_hit * t_hit + by * t_hit + cy

        # Convert to robot frame
        pos_robot = self._aruco_to_robot([x_pred, y_pred, z_plane])

        return {
            'x': x_pred,
            'y': y_pred,
            'z': z_plane,
            't': t_hit,
            'robot_x': pos_robot[0],
            'robot_y': pos_robot[1],
            'robot_z': pos_robot[2],
        }

    # ---------------------------------------------------------
    # Calculate intersection with catching plane
    # ---------------------------------------------------------
    def _calculate_intersection(self):
        """Find where the fitted trajectory intersects Z_GOAL."""
        if self.fit_coeffs is None:
            return

        # Calculate intersection at catching plane (Z_GOAL)
        self.prediction = self._calculate_plane_intersection(self.Z_GOAL)
        
        if self.prediction is not None:
            t_hit = self.prediction['t']
            if t_hit < 0:
                self.get_logger().warn(f"t_hit={t_hit:.3f}s is negative (ball moving away from catching plane)")
            
            self.get_logger().info(
                f"PREDICTION at CATCHING PLANE (z={self.Z_GOAL}):\n"
                f"  ArUco frame: x={self.prediction['x']:.3f}, y={self.prediction['y']:.3f}, z={self.Z_GOAL:.3f}\n"
                f"  Robot frame: X={self.prediction['robot_x']:.3f}, Y={self.prediction['robot_y']:.3f}, Z={self.prediction['robot_z']:.3f}\n"
                f"  Time to hit: {t_hit:.3f}s"
            )

    # ---------------------------------------------------------
    # Publish goal pose to /kinova/goal_pose
    # ---------------------------------------------------------
    def _publish_goal_pose(self, prediction):
        """Publish the predicted catching position as goal pose."""
        if prediction is None:
            return
        
        goal_msg = PoseStamped()
        # header.stamp = predicted arrival time t_hit (absolute, camera clock), so the
        # MPC knows its time-to-go. Falls back to "now" if the fit is unavailable.
        goal_msg.header.stamp = self.get_clock().now().to_msg()
        if self.fit_coeffs is not None and prediction.get('t') is not None:
            t_abs = float(self.fit_coeffs['t0']) + float(prediction['t'])
            if t_abs > 0.0:
                goal_msg.header.stamp.sec = int(t_abs)
                goal_msg.header.stamp.nanosec = int(round((t_abs - int(t_abs)) * 1e9)) % 1000000000
        goal_msg.header.frame_id = "base_link"
        
        # Use robot frame coordinates (X fixed to EEF init position)
        goal_msg.pose.position.x = self.EEF_INIT[0]  # Keep X fixed
        goal_msg.pose.position.y = prediction['robot_y']
        goal_msg.pose.position.z = prediction['robot_z']
        
        # Default orientation (identity quaternion)
        goal_msg.pose.orientation.w = 1.0
        goal_msg.pose.orientation.x = 0.0
        goal_msg.pose.orientation.y = 0.0
        goal_msg.pose.orientation.z = 0.0
        
        self.goal_pub.publish(goal_msg)
        self.get_logger().debug(
            f"Published goal pose: ({self.EEF_INIT[0]:.3f}, {prediction['robot_y']:.3f}, {prediction['robot_z']:.3f})"
        )

    # ---------------------------------------------------------
    # Reset state
    # ---------------------------------------------------------
    def _reset(self):
        self.valid_points = []
        self.all_points = []
        self.fit_done = False
        self.prediction = None
        self.fit_coeffs = None
        self.figure_shown = False
        self.publishing_active = False
        self.get_logger().info("State reset for next trajectory.")

    # ---------------------------------------------------------
    # Timer callback: Check for trajectory timeout
    # ---------------------------------------------------------
    def _check_timeout(self):
        if self.figure_shown:
            return

        if self.last_time is None:
            return

        current_time = self.get_clock().now().nanoseconds * 1e-9
        time_since_last = current_time - self.last_time

        if time_since_last > self.RESET_TIMEOUT:
            # Stop publishing when trajectory ends
            if self.publishing_active:
                self.publishing_active = False
                self.get_logger().info("Trajectory timeout - stopped publishing.")
            
            if self.fit_done and len(self.all_points) > 0:
                self.get_logger().info(
                    f"Trajectory ended. Showing figure with {len(self.all_points)} points..."
                )
                self._show_debug_plot()
                self.figure_shown = True

    # ---------------------------------------------------------
    # Debug: Show visualization plot
    # ---------------------------------------------------------
    def _show_debug_plot(self):
        if not self.all_points or self.fit_coeffs is None:
            return

        # Get rosbag timestamp
        rosbag_timestamp = self.all_points[0][0]
        rosbag_time_str = datetime.fromtimestamp(rosbag_timestamp).strftime('%Y-%m-%d %H:%M:%S')

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Ball Trajectory Fitting (Node 11) - Rosbag: {rosbag_time_str}", fontsize=14, fontweight='bold')
        axes = axes.flatten()  # Flatten for easy indexing

        # Convert to arrays
        all_arr = np.array(self.all_points)
        t0 = self.fit_coeffs['t0']
        t_all = all_arr[:, 0] - t0
        x_all = all_arr[:, 1]
        y_all = all_arr[:, 2]
        z_all = all_arr[:, 3]

        # Get fit points
        fit_arr = np.array(self.valid_points[:self.N_FIT_POINTS])
        t_fit = fit_arr[:, 0] - t0

        # Create fitted curves
        t_curve = np.linspace(t_all.min(), t_all.max(), 100)
        ax_c, bx_c = self.fit_coeffs['x']
        ay_c, by_c, cy_c = self.fit_coeffs['y']
        az_c, bz_c = self.fit_coeffs['z']

        x_curve = ax_c * t_curve + bx_c
        y_curve = ay_c * t_curve**2 + by_c * t_curve + cy_c
        z_curve = az_c * t_curve + bz_c

        # ----- Plot 1: Time vs X -----
        ax1 = axes[0]
        ax1.set_title("Time vs X (Linear Fit)", fontsize=12)
        ax1.scatter(t_all, x_all, c='red', s=20, alpha=0.6, label='Actual')
        ax1.scatter(t_fit, fit_arr[:, 1], c='red', s=100, marker='*', 
                   edgecolors='black', linewidths=1, label=f'Fit points ({self.N_FIT_POINTS})', zorder=5)
        ax1.plot(t_curve, x_curve, 'r--', linewidth=2, label=f'Fit: {ax_c:.3f}t + {bx_c:.3f}')
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('X (m)')
        ax1.legend(loc='best', fontsize=8)
        ax1.grid(True, alpha=0.3)

        # ----- Plot 2: Time vs Y (Quadratic) -----
        ax2 = axes[1]
        ax2.set_title(f"Time vs Y (Quadratic, ay={ay_c:.1f} fixed)", fontsize=12)
        ax2.scatter(t_all, y_all, c='green', s=20, alpha=0.6, label='Actual')
        ax2.scatter(t_fit, fit_arr[:, 2], c='green', s=100, marker='*',
                   edgecolors='black', linewidths=1, label=f'Fit points ({self.N_FIT_POINTS})', zorder=5)
        ax2.plot(t_curve, y_curve, 'g--', linewidth=2, 
                label=f'Fit: {ay_c:.1f}t² + {by_c:.2f}t + {cy_c:.2f}')
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Y (m)')
        ax2.legend(loc='best', fontsize=8)
        ax2.grid(True, alpha=0.3)

        # ----- Plot 3: Time vs Z (Linear) -----
        ax3 = axes[2]
        ax3.set_title("Time vs Z (Linear Fit)", fontsize=12)
        ax3.scatter(t_all, z_all, c='blue', s=20, alpha=0.6, label='Actual')
        ax3.scatter(t_fit, fit_arr[:, 3], c='blue', s=100, marker='*',
                   edgecolors='black', linewidths=1, label=f'Fit points ({self.N_FIT_POINTS})', zorder=5)
        ax3.plot(t_curve, z_curve, 'b--', linewidth=2, label=f'Fit: {az_c:.3f}t + {bz_c:.3f}')
        
        # Draw Z_MIN line
        ax3.axhline(y=self.Z_MIN, color='orange', linestyle='--', linewidth=2, label=f'Z_MIN={self.Z_MIN}')
        
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Z (m)')
        ax3.legend(loc='best', fontsize=7)
        ax3.grid(True, alpha=0.3)

        # ----- Plot 4: Robot Frame YZ (comparing with EEF init) -----
        ax4 = axes[3]
        ax4.set_title("Robot Frame YZ (base_link)", fontsize=12)
        
        # Plot EEF initial position
        eef_y, eef_z = self.EEF_INIT[1], self.EEF_INIT[2]
        ax4.scatter(eef_y, eef_z, c='blue', s=200, marker='s', 
                   edgecolors='black', linewidths=2, label=f'EEF Init ({eef_y:.4f}, {eef_z:.4f})', zorder=10)
        
        # Plot predicted intersection point
        if self.prediction is not None:
            pred_y = self.prediction['robot_y']
            pred_z = self.prediction['robot_z']
            ax4.scatter(pred_y, pred_z, c='red', s=200, marker='*',
                       edgecolors='black', linewidths=2, label=f'Prediction ({pred_y:.4f}, {pred_z:.4f})', zorder=10)
            
            # Draw line between EEF init and prediction
            ax4.plot([eef_y, pred_y], [eef_z, pred_z], 'g--', linewidth=2, alpha=0.7, label='Distance')
            
            # Calculate and display distance
            dist_y = pred_y - eef_y
            dist_z = pred_z - eef_z
            dist_total = np.sqrt(dist_y**2 + dist_z**2)
            ax4.annotate(f'Δy={dist_y:.3f}m\nΔz={dist_z:.3f}m\ndist={dist_total:.3f}m',
                        xy=((eef_y + pred_y)/2, (eef_z + pred_z)/2),
                        fontsize=9, ha='center', va='bottom',
                        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        ax4.set_xlabel('Y (m) - Robot Frame')
        ax4.set_ylabel('Z (m) - Robot Frame')
        ax4.legend(loc='best', fontsize=8)
        ax4.grid(True, alpha=0.3)
        ax4.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
        ax4.axvline(x=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
        
        # Center the plot on EEF init position
        if self.prediction is not None:
            pred_y = self.prediction['robot_y']
            pred_z = self.prediction['robot_z']
            # Calculate max distance from EEF init to prediction
            max_dist = max(abs(pred_y - eef_y), abs(pred_z - eef_z), 0.1) * 1.3  # Add 30% margin
        else:
            max_dist = 0.2  # Default range if no prediction

        ax4.set_xlim(eef_y - max_dist, eef_y + max_dist)
        ax4.set_ylim(eef_z - max_dist, eef_z + max_dist)
        ax4.set_aspect('equal')

        plt.tight_layout()
        
        # Add intersection coordinates as text annotations
        text_lines = []
        if self.prediction is not None:
            text_lines.append(f"Catching Plane (z={self.Z_GOAL}m):")
            text_lines.append(f"  ArUco: ({self.prediction['x']:.3f}, {self.prediction['y']:.3f}, {self.prediction['z']:.3f})")
            text_lines.append(f"  Robot: ({self.prediction['robot_x']:.3f}, {self.prediction['robot_y']:.3f}, {self.prediction['robot_z']:.3f})")
            text_lines.append(f"  Time: {self.prediction['t']:.3f}s")
            text_lines.append(f"  Stop threshold: robot_x < {self.ROBOT_X_STOP_THRESHOLD}m")
        
        if text_lines:
            text_str = "\n".join(text_lines)
            fig.text(0.02, 0.02, text_str, fontsize=9, family='monospace',
                    verticalalignment='bottom', horizontalalignment='left',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Adjust layout to make room for text
        plt.subplots_adjust(bottom=0.25)
        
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

