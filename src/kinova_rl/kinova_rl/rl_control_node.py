#!/usr/bin/env python3
"""
RL Control Node - Real-time RL-based ball tracking control
-----------------------------------------------------------
Subscribes:
    /kinova/ball/init_pose   (PoseStamped) - ball position in base_link frame
    /kinova/joint_states     (JointState)  - current joint states (optional, for observation)

Publishes:
    /kinova/goal_pose        (PoseStamped) - target EEF pose from RL action
    /kinova/rl/action        (Float64MultiArray) - raw RL action (for debugging)

Pipeline:
    1. Receive ball pose from init_pose
    2. Get current joint states (from topic or robot)
    3. Construct observation: [joint_pos(7), joint_vel(7), ball_pos_curr(3), ball_pos_prev(3)]
    4. RL model predicts action (joint position deltas)
    5. Convert action to goal pose or joint commands
    6. Publish control commands
"""

import rclpy
from rclpy.node import Node
import numpy as np
from pathlib import Path
from typing import Optional
import threading
import time

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

# RL imports
from stable_baselines3 import PPO
from .mujoco_env import KinovaBallCatchMuJoCoEnv

# Robot connection (optional, for direct control)
# Note: kinova_helper is in control.control package, not directly accessible
# For now, we'll only use goal_pose publisher (controller node will handle robot control)
ROBOT_AVAILABLE = False


class RLControlNode(Node):
    """
    RL-based real-time ball tracking control node.
    Uses trained RL model to control robot based on ball position.
    """
    
    def __init__(self):
        super().__init__("rl_control_node")
        
        # Parameters
        self.declare_parameter("model_path", "")
        self.declare_parameter("use_robot", False)
        self.declare_parameter("control_rate_hz", 30.0)
        self.declare_parameter("robot_ip", "192.168.1.10")
        self.declare_parameter("robot_username", "admin")
        self.declare_parameter("robot_password", "admin")
        
        model_path = self.get_parameter("model_path").value
        if not model_path:
            raise ValueError("model_path parameter is required")
        
        # Load RL model
        self.get_logger().info(f"Loading RL model from {model_path}...")
        try:
            # Create dummy env for model loading
            dummy_env = KinovaBallCatchMuJoCoEnv(render_mode=None, stage="tracking")
            self.model = PPO.load(model_path, env=dummy_env)
            self.get_logger().info("RL model loaded successfully!")
        except Exception as e:
            self.get_logger().error(f"Failed to load RL model: {e}")
            raise
        
        # Store env for observation space info
        self.env = dummy_env
        self.observation_space = self.env.observation_space
        
        # Robot connection (optional)
        # For now, we only publish goal_pose and let controller node handle robot control
        self.use_robot = False  # Disabled for now - use goal_pose publisher instead
        self.helper = None  # Not used - controller node handles robot control
        
        # ArUco → Robot (base_link) Transform
        self.t_ar_to_robot = np.array([1.591, -0.28, 0.88], dtype=float)
        self.R_ar_to_robot = np.array([
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 0]
        ], dtype=float)
        
        # Robot EEF initial position (base_link frame)
        self.EEF_INIT = np.array([0.576, 0.0028, 0.4288], dtype=float)
        
        # State
        self.latest_ball_pose: Optional[PoseStamped] = None
        self.latest_joint_states: Optional[JointState] = None
        self.ball_pos_prev = np.zeros(3)
        self.ball_pos_curr = np.zeros(3)
        self.joint_positions = np.zeros(7)
        self.joint_velocities = np.zeros(7)
        self.state_lock = threading.Lock()
        
        # Timeout for ball pose (return to home if no ball detected)
        self.ball_pose_timeout = 5.0  # seconds
        self.last_ball_pose_time: Optional[float] = None
        
        # Control rate
        self.control_rate_hz = self.get_parameter("control_rate_hz").value
        self.control_period = 1.0 / self.control_rate_hz
        
        # Subscribers
        self.pose_sub = self.create_subscription(
            PoseStamped,
            "/kinova/ball/init_pose",
            self._ball_pose_cb,
            10
        )
        
        self.joint_states_sub = self.create_subscription(
            JointState,
            "/kinova/joint_states",
            self._joint_states_cb,
            10
        )
        
        # Publishers
        self.goal_pose_pub = self.create_publisher(
            PoseStamped,
            "/kinova/goal_pose",
            10
        )
        
        self.action_pub = self.create_publisher(
            Float64MultiArray,
            "/kinova/rl/action",
            10
        )
        
        # Control timer
        self.control_timer = self.create_timer(
            self.control_period,
            self._control_callback
        )
        
        self.get_logger().info("RL Control Node started!")
        self.get_logger().info(f"  Control rate: {self.control_rate_hz} Hz")
        self.get_logger().info(f"  Model: {model_path}")
        self.get_logger().info(f"  Use robot: {self.use_robot}")
    
    def _transform_aruco_to_base_link(self, pos_aruco: np.ndarray) -> np.ndarray:
        """Transform position from ArUco frame to robot base_link frame."""
        return self.R_ar_to_robot @ pos_aruco + self.t_ar_to_robot
    
    def _ball_pose_cb(self, msg: PoseStamped):
        """Callback for ball pose updates (in ArUco frame)."""
        with self.state_lock:
            # Update timestamp
            self.last_ball_pose_time = time.time()
            
            # Update previous position
            if self.latest_ball_pose is not None:
                self.ball_pos_prev = self.ball_pos_curr.copy()
            
            # Get position in ArUco frame
            pos_aruco = np.array([
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z
            ])
            
            # Transform to base_link frame
            self.ball_pos_curr = self._transform_aruco_to_base_link(pos_aruco)
            
            # If first message, set prev = curr
            if self.latest_ball_pose is None:
                self.ball_pos_prev = self.ball_pos_curr.copy()
            
            self.latest_ball_pose = msg
    
    def _joint_states_cb(self, msg: JointState):
        """Callback for joint state updates."""
        with self.state_lock:
            if len(msg.position) >= 7:
                self.joint_positions = np.array(msg.position[:7])
            if len(msg.velocity) >= 7:
                self.joint_velocities = np.array(msg.velocity[:7])
            self.latest_joint_states = msg
    
    def _get_observation(self) -> Optional[np.ndarray]:
        """
        Construct observation from current state.
        Observation: [joint_pos(7), joint_vel(7), ball_pos_curr(3), ball_pos_prev(3)] = 20D
        """
        with self.state_lock:
            if self.latest_ball_pose is None:
                return None
            
            # Construct observation
            obs = np.concatenate([
                self.joint_positions,
                self.joint_velocities,
                self.ball_pos_curr,
                self.ball_pos_prev,
            ])
            
            return obs.astype(np.float32)
    
    def _action_to_goal_pose(self, action: np.ndarray, current_joint_pos: np.ndarray) -> PoseStamped:
        """
        Convert RL action (joint position deltas) to goal pose.
        
        Strategy:
        1. Apply action as joint position deltas to get new joint positions
        2. If robot helper available, use move_joint_angles() for direct control
        3. Otherwise, get current EEF pose and apply small adjustments based on action magnitude
        """
        # Apply action as joint position deltas (action is in radians)
        new_joint_pos = current_joint_pos + action
        
        # Clamp joint positions to reasonable limits (optional safety)
        joint_limits = np.array([
            [-np.pi, np.pi],      # joint_1
            [-2.24, 2.24],        # joint_2
            [-np.pi, np.pi],      # joint_3
            [-2.57, 2.57],        # joint_4
            [-np.pi, np.pi],      # joint_5
            [-2.09, 2.09],        # joint_6
            [-np.pi, np.pi],      # joint_7
        ])
        new_joint_pos = np.clip(new_joint_pos, joint_limits[:, 0], joint_limits[:, 1])
        
        # Publish goal pose (controller node will handle robot control)
        # The RL model outputs joint deltas - we need to convert to EEF goal
        # Strategy: Use ball position as target, with action modulating the approach
        goal_msg = PoseStamped()
        goal_msg.header.stamp = self.get_clock().now().to_msg()
        goal_msg.header.frame_id = "base_link"
        
        # Get current ball position (already transformed to base_link)
        with self.state_lock:
            ball_pos = self.ball_pos_curr.copy()
        
        # Action magnitude determines how aggressively to move toward ball
        # action[0:3] modulates the interpolation between EEF_INIT and ball
        action_magnitude = np.clip(np.mean(np.abs(action[:3])), 0.0, 1.0)
        alpha = 0.3 + 0.5 * action_magnitude  # Blend factor [0.3, 0.8]
        
        # Goal = blend between current EEF init and ball position
        # This creates a smooth tracking behavior
        goal_x = self.EEF_INIT[0] * (1 - alpha) + ball_pos[0] * alpha
        goal_y = self.EEF_INIT[1] * (1 - alpha) + ball_pos[1] * alpha  
        goal_z = self.EEF_INIT[2] * (1 - alpha) + ball_pos[2] * alpha
        
        # Clamp to reachable workspace
        # Fix x at 0.56 (catching plane), only vary y and z to track ball
        goal_msg.pose.position.x = 0.56
        goal_msg.pose.position.y = float(np.clip(goal_y, -0.5, 0.5))
        goal_msg.pose.position.z = float(np.clip(goal_z, 0.1, 0.7))
        
        # Default orientation (pointing in +x direction)
        goal_msg.pose.orientation.w = 1.0
        goal_msg.pose.orientation.x = 0.0
        goal_msg.pose.orientation.y = 0.0
        goal_msg.pose.orientation.z = 0.0
        
        return goal_msg
    
    def _publish_home_pose(self):
        """Publish EEF_INIT as goal pose (return to home)."""
        goal_msg = PoseStamped()
        goal_msg.header.stamp = self.get_clock().now().to_msg()
        goal_msg.header.frame_id = "base_link"
        goal_msg.pose.position.x = float(self.EEF_INIT[0])
        goal_msg.pose.position.y = float(self.EEF_INIT[1])
        goal_msg.pose.position.z = float(self.EEF_INIT[2])
        goal_msg.pose.orientation.w = 1.0
        goal_msg.pose.orientation.x = 0.0
        goal_msg.pose.orientation.y = 0.0
        goal_msg.pose.orientation.z = 0.0
        self.goal_pose_pub.publish(goal_msg)
        return goal_msg
    
    def _control_callback(self):
        """Main control loop - called at control_rate_hz."""
        # Check for ball pose timeout - return to home if no ball detected for 5 seconds
        with self.state_lock:
            last_time = self.last_ball_pose_time
        
        if last_time is None or (time.time() - last_time) > self.ball_pose_timeout:
            goal_msg = self._publish_home_pose()
            self.get_logger().info(
                f"No ball - Home: [{goal_msg.pose.position.x:.2f}, {goal_msg.pose.position.y:.2f}, {goal_msg.pose.position.z:.2f}]",
                throttle_duration_sec=2.0
            )
            return
        
        # Get observation
        obs = self._get_observation()
        if obs is None:
            self.get_logger().debug("Waiting for ball pose...", throttle_duration_sec=2.0)
            return  # Wait for ball pose
        
        self.get_logger().info(f"Ball: [{self.ball_pos_curr[0]:.2f}, {self.ball_pos_curr[1]:.2f}, {self.ball_pos_curr[2]:.2f}]", throttle_duration_sec=0.5)
        
        # Predict action using RL model
        try:
            action, _ = self.model.predict(obs, deterministic=True)
            action = np.array(action)
        except Exception as e:
            self.get_logger().error(f"RL prediction failed: {e}")
            return
        
        # Publish raw action (for debugging)
        action_msg = Float64MultiArray()
        action_msg.data = action.tolist()
        self.action_pub.publish(action_msg)
        
        # Convert action to goal pose
        with self.state_lock:
            current_joint_pos = self.joint_positions.copy()
        
        goal_msg = self._action_to_goal_pose(action, current_joint_pos)
        self.goal_pose_pub.publish(goal_msg)
        
        self.get_logger().info(
            f"Goal: [{goal_msg.pose.position.x:.2f}, {goal_msg.pose.position.y:.2f}, {goal_msg.pose.position.z:.2f}]",
            throttle_duration_sec=0.5
        )


def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = RLControlNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

