#!/usr/bin/env python3
"""
Ball Prediction Node
--------------------
Subscribes:
    /kinova/ball/init_pose   (PoseStamped)
    /kinova/ball/init_twist  (TwistStamped)

Publishes:
    /kinova/goal_pose        (PoseStamped)
    
Function:
    - Each time pose/twist arrives, update the latest measurement
    - Predict the future interception point (simple ballistic / linear)
    - Publish a goal pose for Kinova end-effector
"""

import rclpy
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import PoseStamped, TwistStamped


class BallPredictionNode(Node):

    def __init__(self):
        super().__init__("ball_prediction_node")

        # Subscribers
        self.pose_sub = self.create_subscription(
            PoseStamped, "/kinova/ball/init_pose", self._pose_cb, 10
        )
        self.twist_sub = self.create_subscription(
            TwistStamped, "/kinova/ball/init_twist", self._twist_cb, 10
        )

        # Publisher to Kinova Controller
        self.goal_pub = self.create_publisher(
            PoseStamped, "/kinova/goal_pose", 10
        )
        
        # Publisher for ball position in ROBOT frame (transformed from camera/ArUco)
        self.ball_robot_frame_pub = self.create_publisher(
            PoseStamped, "/kinova/ball/robot_frame_pose", 10
        )

        # Store latest measurements
        self.latest_pos = None   # np.array([x,y,z])
        self.latest_vel = None   # np.array([vx,vy,vz])

        # Ballistic constants
        self.gravity = -9.81  # m/s^2

        # -----------------------------------------------------
        # ArUco(world) → Robot(base_link) Transform
        # -----------------------------------------------------

        # Translation (meters)
        z_offset = 0.07
        x_offset = 0.07
        # self.t_ar_to_robot = np.array([
        #     0.31,
        #     -0.89,
        #     -1.45 - z_offset
        # ], dtype=float).reshape(3, 1)

        self.t_ar_to_robot = np.array([
            1.45 + x_offset,
            0,
            -1.45 - z_offset
        ], dtype=float).reshape(3, 1)

        # Rotation (robot x = aruco z, robot y = aruco x, robot z = aruco y)
        self.R_ar_to_robot = np.array([
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 0]
        ], dtype=float)

        # Fixed catching plane (x stays constant)
        self.FIXED_X = 0.576

        self.get_logger().info("Ball Prediction Node started.")


    # ------------------------------------------------------------------ #
    # Callbacks
    # ------------------------------------------------------------------ #
    def _pose_cb(self, msg: PoseStamped):
        # Receive pose in ArUco/Camera frame
        pos_aruco = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z
        ], dtype=float)

        # Transform to robot base frame
        self.latest_pos = self._transform_to_robot_frame(pos_aruco)
        
        # Publish ball position in robot frame
        self._publish_ball_robot_frame(self.latest_pos, msg.header.stamp)
        
        self._try_predict()

    def _twist_cb(self, msg: TwistStamped):
        # Receive velocity in ArUco frame
        vel_aruco = np.array([
            msg.twist.linear.x,
            msg.twist.linear.y,
            msg.twist.linear.z
        ], dtype=float).reshape(3, 1)

        # Rotate-only for velocity
        self.latest_vel = (self.R_ar_to_robot @ vel_aruco).flatten()
        self._try_predict()


    # ------------------------------------------------------------------ #
    # Transformation logic
    # ------------------------------------------------------------------ #
    def _transform_to_robot_frame(self, pos_aruco):
        pa = pos_aruco.reshape(3, 1)
        pr = self.R_ar_to_robot @ pa + self.t_ar_to_robot
        return pr.flatten()

    # ------------------------------------------------------------------ #
    # Publish ball position in robot frame
    # ------------------------------------------------------------------ #
    def _publish_ball_robot_frame(self, pos_robot, stamp):
        """Publish ball position transformed to robot base_link frame."""
        ball_msg = PoseStamped()
        ball_msg.header.stamp = stamp
        ball_msg.header.frame_id = "base_link"
        
        ball_msg.pose.position.x = float(pos_robot[0])
        ball_msg.pose.position.y = float(pos_robot[1])
        ball_msg.pose.position.z = float(pos_robot[2])
        
        # Orientation not tracked for ball
        ball_msg.pose.orientation.w = 1.0
        
        self.ball_robot_frame_pub.publish(ball_msg)
        
        # Log for debugging
        self.get_logger().info(
            f"[Ball Robot Frame] x={pos_robot[0]:.3f}, y={pos_robot[1]:.3f}, z={pos_robot[2]:.3f}"
        )


    # ------------------------------------------------------------------ #
    # Prediction logic
    # ------------------------------------------------------------------ #
    def _try_predict(self):
        """If we have both pose and twist, predict interception point."""
        if self.latest_pos is None or self.latest_vel is None:
            return

        pos = self.latest_pos
        vel = self.latest_vel

        # Simple interception heuristic: predict 0.2 seconds ahead
        t_future = 0.2  

        pred = np.zeros(3)

        # -------------------------------------------------
        # X is fixed — ignore predicted X
        # -------------------------------------------------
        pred[0] = self.FIXED_X

        # Predict Y, Z only
        pred[1] = pos[1] + vel[1] * t_future
        pred[2] = pos[2] + vel[2] * t_future + 0.5 * self.gravity * t_future**2

        # Safety: don't go below table height
        pred[2] = max(pred[2], 0.10)

        self.get_logger().info(
            f"Predicted catch point: x={pred[0]:.3f}, y={pred[1]:.3f}, z={pred[2]:.3f}"
        )

        self._publish_goal(pred)


    # ------------------------------------------------------------------ #
    # Publish goal pose to Kinova
    # ------------------------------------------------------------------ #
    def _publish_goal(self, pred_xyz):
        goal = PoseStamped()
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.header.frame_id = "base_link"
        
        # Fixed X-plane
        goal.pose.position.x = self.FIXED_X
        goal.pose.position.y = float(pred_xyz[1])
        goal.pose.position.z = float(pred_xyz[2])

        # Keep end-effector orientation fixed
        goal.pose.orientation.w = 1.0

        self.goal_pub.publish(goal)


def main(args=None):
    rclpy.init(args=args)
    node = BallPredictionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
