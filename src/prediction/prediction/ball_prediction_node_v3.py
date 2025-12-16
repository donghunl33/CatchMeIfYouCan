#!/usr/bin/env python3
"""
Ball Prediction Node v3 (Simple Parabola Fitting)
--------------------------------------------------
- Subscribe to /kinova/ball/init_pose
- Fit parabola to trajectory
- Predict where ball crosses X_GOAL plane
- Publish goal_pose
"""

import rclpy
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import PoseStamped


class BallPredictionNode(Node):

    def __init__(self):
        super().__init__("ball_prediction_node_v3")

        self.pose_sub = self.create_subscription(
            PoseStamped, "/kinova/ball/init_pose", self._pose_cb, 10
        )

        self.goal_pub = self.create_publisher(PoseStamped, "/kinova/goal_pose", 10)

        # Constants
        self.g = -9.81
        self.X_GOAL = 0.576

        # Workspace limits
        self.MIN_Z = 0.10
        self.MAX_Z = 0.75
        self.MIN_Y = -0.5
        self.MAX_Y = 0.5

        # Buffers
        self.MIN_SAMPLES = 3
        self.WINDOW = 6
        self.pos_buffer = []
        self.t_buffer = []
        self.goal_sent = False
        self.last_time = None
        self.RESET_TIMEOUT = 1.0

        self.get_logger().info("Ball Prediction v3 (Parabola fitting) started.")

    def _pose_cb(self, msg):
        if self.goal_sent:
            return

        # Position in robot frame
        p = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z
        ], float)

        # Time
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        # Reset buffers if timeout (new throw)
        if self.last_time is not None and t - self.last_time > self.RESET_TIMEOUT:
            self.reset_buffers()
        self.last_time = t

        # Add to sliding window
        self.pos_buffer.append(p)
        self.t_buffer.append(t)

        if len(self.pos_buffer) > self.WINDOW:
            self.pos_buffer.pop(0)
            self.t_buffer.pop(0)

        # Predict when we have enough samples
        if len(self.pos_buffer) >= self.MIN_SAMPLES:
            self.predict()

    def reset_buffers(self):
        self.pos_buffer = []
        self.t_buffer = []
        self.goal_sent = False
        self.get_logger().info("Buffers reset.")

    def predict(self):
        pos = np.array(self.pos_buffer)
        t = np.array(self.t_buffer)

        # Normalize time
        t0 = t[0]
        t = t - t0

        dt = t[-1] - t[0]
        if dt < 1e-6:
            return

        x = pos[:, 0]
        y = pos[:, 1]
        z = pos[:, 2]

        # Fit x(t) = x0 + vx*t  (linear)
        # Using least squares: [1, t] @ [x0, vx]^T = x
        A_x = np.vstack([np.ones_like(t), t]).T
        params_x, _, _, _ = np.linalg.lstsq(A_x, x, rcond=None)
        x0, vx = params_x

        # Fit y(t) = y0 + vy*t  (linear)
        params_y, _, _, _ = np.linalg.lstsq(A_x, y, rcond=None)
        y0, vy = params_y

        # Fit z(t) = z0 + vz*t + 0.5*g*t^2  (quadratic, physics model)
        A_z = np.vstack([np.ones_like(t), t, 0.5 * t**2]).T
        params_z, _, _, _ = np.linalg.lstsq(A_z, z, rcond=None)
        z0, vz, g_fit = params_z

        # Log fitted parameters
        self.get_logger().info(
            f"Fit: x0={x0:.3f}, vx={vx:.3f}, y0={y0:.3f}, vy={vy:.3f}, "
            f"z0={z0:.3f}, vz={vz:.3f}, g_fit={g_fit:.2f}"
        )

        # Solve for t_hit when x(t) = X_GOAL
        # x0 + vx*t_hit = X_GOAL
        if abs(vx) < 1e-6:
            self.get_logger().warn("vx ≈ 0, cannot predict")
            return

        t_hit = (self.X_GOAL - x0) / vx

        if t_hit < 0:
            self.get_logger().warn(f"t_hit={t_hit:.3f} < 0, ball already passed")
            return

        # Predict y, z at t_hit
        y_hit = y0 + vy * t_hit
        z_hit = z0 + vz * t_hit + 0.5 * self.g * t_hit**2

        # Clamp to workspace
        y_hit = float(np.clip(y_hit, self.MIN_Y, self.MAX_Y))
        z_hit = float(np.clip(z_hit, self.MIN_Z, self.MAX_Z))

        self.publish_goal(y_hit, z_hit, t_hit)
        self.goal_sent = True

    def publish_goal(self, y, z, t_hit):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.pose.position.x = float(self.X_GOAL)
        msg.pose.position.y = float(y)
        msg.pose.position.z = float(z)
        msg.pose.orientation.w = 1.0

        self.goal_pub.publish(msg)

        self.get_logger().info(
            f"[GOAL] x={self.X_GOAL:.3f}, y={y:.3f}, z={z:.3f}, t_hit={t_hit:.3f}s"
        )


def main(args=None):
    rclpy.init(args=args)
    node = BallPredictionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
