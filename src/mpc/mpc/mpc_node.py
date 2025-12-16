#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPC-based Cartesian catch controller for Kinova Gen3 (joint-velocity version).

- Ball prediction: /kinova/goal_pose (PoseStamped, p_hit + t_hit)
- Current EEF state: /kinova/eef_pose, /kinova/eef/vel
- Current joint state: joint_state_topic (JointState)

Outputs:
- joint_cmd_topic : std_msgs/Float64MultiArray (joint velocity command)
- (optional) eef_twist_topic : geometry_msgs/Twist (debug)

All tuning parameters/topic names are managed in config/mpc_config.yaml.
"""

import os
from pathlib import Path

import numpy as np
# Fix for numpy compatibility with transforms3d (np.float removed in numpy 1.24+)
if not hasattr(np, "float"):
    np.float = float

import yaml
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Pose, PoseStamped, Twist
from builtin_interfaces.msg import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

import transforms3d.quaternions as tq 

# Drake imports for kinematics
from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.parsing import Parser
from pydrake.systems.framework import Context
from pydrake.multibody.tree import JacobianWrtVariable

# Adjust this import to match your actual package structure
from mpc.cartesian_mpc import CartesianCatchMPC


def ros_time_to_sec(t: Time) -> float:
    """Convert ROS Time to float seconds."""
    return float(t.sec) + float(t.nanosec) * 1e-9


class MPCCatchNode(Node):
    def __init__(self):
        super().__init__("mpc_catch_node")

        # ------------------------------------------------------
        # 1) Load YAML config
        # ------------------------------------------------------
        # config_file parameter (default: "mpc_config.yaml")
        self.declare_parameter("config_file", "mpc_config.yaml")
        config_file = self.get_parameter("config_file").get_parameter_value().string_value

        # Resolve the YAML relative to the config directory next to this file
        current_dir = Path(__file__).resolve().parent
        config_path = current_dir / "config" / config_file

        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        self.get_logger().info(f"Loading config from: {config_path}")
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

        # ------------------------------------------------------
        # 2) Extract config sections
        # ------------------------------------------------------
        cfg_control = cfg.get("control", {})
        cfg_mpc = cfg.get("mpc", {})
        cfg_topics = cfg.get("topics", {})
        cfg_robot = cfg.get("robot", {})
        cfg_debug = cfg.get("debug", {})

        # Control
        self.control_dt = float(cfg_control.get("control_dt", 0.01))

        # MPC parameters (tuned for fast ball catching)
        a_max = float(cfg_mpc.get("a_max", 5.0))
        dt_nominal = float(cfg_mpc.get("dt_nominal", 0.02))
        N_max = int(cfg_mpc.get("N_max", 40))
        w_terminal = float(cfg_mpc.get("w_terminal", 200.0))
        w_control = float(cfg_mpc.get("w_control", 0.1))
        w_pos_base = float(cfg_mpc.get("w_pos_base", 50.0))
        w_vel_base = float(cfg_mpc.get("w_vel_base", 5.0))
        min_T = float(cfg_mpc.get("min_T", 0.25))
        max_T = float(cfg_mpc.get("max_T", 1.0))

        # Topics
        self.topic_eef_pose = cfg_topics.get("eef_pose", "/kinova/eef_pose")
        self.topic_eef_vel = cfg_topics.get("eef_vel", "/kinova/eef/vel")
        self.topic_goal_pose = cfg_topics.get("goal_pose", "/kinova/goal_pose")
        self.topic_joint_state = cfg_topics.get("joint_state", "/kinova/joint_states")
        self.topic_joint_cmd = cfg_topics.get("joint_cmd", "/kinova/joint_vel_cmd")
        self.topic_eef_twist = cfg_topics.get("eef_twist_cmd", "/kinova/eef_twist_cmd")

        # Robot / IK
        urdf_path_raw = cfg_robot.get("urdf_path", "")
        # Resolve URDF path relative to the config directory
        if urdf_path_raw and not os.path.isabs(urdf_path_raw):
            self.urdf_path = str(current_dir / urdf_path_raw)
        else:
            self.urdf_path = str(urdf_path_raw)
        self.joint_names = list(cfg_robot.get("joint_names", []))
        self.lam = float(cfg_robot.get("jacobian_damping_lambda", 1e-4))
        self.ik_joint_weight = float(cfg_robot.get("ik_joint_weight", 0.5))
        self.v_max = float(cfg_robot.get("v_max", 1.5))
        self.pos_kp = float(cfg_robot.get("pos_kp", 5.0))  # Position tracking gain
        self.ang_kp = float(cfg_robot.get("ang_kp", 0.5))
        self.ang_w_max = float(cfg_robot.get("ang_w_max", 0.5))
        self.qdot_max = float(cfg_robot.get("qdot_max", 1.57))  # Max joint velocity [rad/s] (~90 deg/s)
        # Per-joint velocity limits - INCREASED for faster motion
        # Kinova Gen3 hardware max: ~100 deg/s for base joints, ~130 deg/s for wrist
        DEG2RAD = np.pi / 180.0
        self.qdot_limits = np.array([
            90.0 * DEG2RAD,  # joint 1: 1.57 rad/s (was 70)
            90.0 * DEG2RAD,  # joint 2: 1.57 rad/s (was 70)
            90.0 * DEG2RAD,  # joint 3: 1.57 rad/s (was 70)
            90.0 * DEG2RAD,  # joint 4: 1.57 rad/s (was 70)
            100.0 * DEG2RAD, # joint 5: 1.75 rad/s (was 60)
            100.0 * DEG2RAD, # joint 6: 1.75 rad/s (was 60)
            100.0 * DEG2RAD, # joint 7: 1.75 rad/s (was 60)
        ])
        self.disable_orientation_control = bool(cfg_robot.get("disable_orientation_control", False))
        self.fixed_orientation = bool(cfg_robot.get("fixed_orientation", True))  # Maintain fixed orientation
        self.goal_timeout = float(cfg_robot.get("goal_timeout", 0.5))  # Stop if no new goal for this long
        
        # Fixed orientation: tilt angle in degrees (0 = horizontal, 45 = tilted 45° upward)
        self.fixed_orientation_tilt_deg = float(cfg_robot.get("fixed_orientation_tilt_deg", 45.0))
        
        # Compute fixed orientation quaternion (tilt around Y-axis for upward pitch)
        tilt_rad = np.radians(self.fixed_orientation_tilt_deg)
        # Quaternion for rotation around Y-axis: [sin(θ/2)*0, sin(θ/2)*1, sin(θ/2)*0, cos(θ/2)]
        self.fixed_q_des = np.array([
            0.0,                      # x
            np.sin(tilt_rad / 2.0),   # y  
            0.0,                      # z
            np.cos(tilt_rad / 2.0)    # w
        ])
        
        if self.fixed_orientation:
            self.get_logger().info(f"Fixed orientation mode: {self.fixed_orientation_tilt_deg}° upward tilt")
        elif self.disable_orientation_control:
            self.get_logger().info("Orientation control disabled (may drift)")
        
        # Fixed X position for EEF (set to None to use goal X, or a value to fix X)
        fixed_x_cfg = cfg_robot.get("fixed_eef_x", 0.576)
        self.fixed_eef_x = float(fixed_x_cfg) if fixed_x_cfg is not None else None
        if self.fixed_eef_x is not None:
            self.get_logger().info(f"EEF X position fixed at {self.fixed_eef_x}m")
        
        # Tool offset: accounts for difference between URDF end_effector and actual tool
        # If gripper (15cm) was removed and plate added, set this to compensate
        # Positive Z = tool extends further from bracelet (in EEF frame)
        tool_offset_cfg = cfg_robot.get("tool_offset", [0.0, 0.0, 0.0])
        self.tool_offset = np.array(tool_offset_cfg, dtype=float)

        # Debug / behavior
        self.debug = bool(cfg_debug.get("enable", True))
        self.debug_every = int(cfg_debug.get("debug_every", 20))
        self.publish_cartesian_twist = bool(cfg_debug.get("publish_cartesian_twist", False))

        # ------------------------------------------------------
        # 3) MPC object (tuned for fast, efficient ball catching)
        # ------------------------------------------------------
        self.mpc = CartesianCatchMPC(
            dt_sim=self.control_dt,
            N_max=N_max,
            a_max=a_max,
            w_terminal=w_terminal,
            w_control=w_control,
            dt_nominal=dt_nominal,
            min_T=min_T,
            max_T=max_T,
            w_pos_base=w_pos_base,
            w_vel_base=w_vel_base,
        )

        # ------------------------------------------------------
        # 4) States & flags
        # ------------------------------------------------------
        self.have_eef_pose = False
        self.have_eef_vel = False
        self.have_goal = False
        self.have_joint_state = False

        # EEF state
        self.p_eef = np.zeros(3)
        self.v_eef = np.zeros(3)
        self.q_eef = np.array([0.0, 0.0, 0.0, 1.0])  # [x, y, z, w]

        # Ball target
        self.p_hit = np.zeros(3)
        self.goal_active = False  # whether goal_pose has been received (for publishing control)
        self.last_goal_time = None  # Timestamp of last goal received
        
        # Distance/velocity-based stopping conditions
        self.distance_threshold = 0.05  # stop when within 5 cm
        self.velocity_threshold = 0.05  # stop when moving slower than 5 cm/s

        # Joint state
        self.q = None  # np array (n_joints,)
        self.joint_name_to_idx = {}

        # Debug counter
        self.debug_counter = 0

        # ------------------------------------------------------
        # 5) Drake Kinematics setup
        # ------------------------------------------------------
        self.plant = MultibodyPlant(time_step=0.0) # time_step=0.0 for kinematics only
        self.parser = Parser(self.plant)
        
        if not self.urdf_path or not os.path.exists(self.urdf_path):
            raise FileNotFoundError(
                f"URDF file not found at path specified in config: {self.urdf_path}"
            )
        
        self.get_logger().info(f"Loading URDF from {self.urdf_path}")
        self.robot_model_instance = self.parser.AddModels(self.urdf_path)[0]
        
        # Weld the robot base to the world frame (prevents floating base issues)
        base_frame = self.plant.GetFrameByName("base_link", self.robot_model_instance)
        self.plant.WeldFrames(self.plant.world_frame(), base_frame)
        self.get_logger().info("Welded base_link to world frame")
        
        self.plant.Finalize()

        # Create a context for calculations
        self.plant_context: Context = self.plant.CreateDefaultContext()

        # Get the end-effector frame
        eef_link_name = "end_effector_link" 
        self.eef_frame = self.plant.GetFrameByName(eef_link_name)
        self.world_frame = self.plant.world_frame()
        
        # Get expected number of joints from Drake URDF model
        self.n_drake_positions = self.plant.num_positions(self.robot_model_instance)
        self.n_drake_velocities = self.plant.num_velocities(self.robot_model_instance)
        self.get_logger().info(f"Drake model: {self.n_drake_positions} positions, {self.n_drake_velocities} velocities")
        
        # Check if there's a floating base (would have quaternion DOF)
        if self.n_drake_positions != self.n_drake_velocities:
            self.get_logger().warn(
                f"Position/velocity mismatch! Likely floating base. "
                f"Positions={self.n_drake_positions}, Velocities={self.n_drake_velocities}"
            )
        
        # DEBUG: Print Drake's position names to understand internal ordering
        self.get_logger().info("Drake position names (internal ordering):")
        pos_names = self.plant.GetPositionNames(self.robot_model_instance)
        for i, name in enumerate(pos_names):
            self.get_logger().info(f"  Position[{i}]: {name}")
        
        # Build mapping from our joint names to Drake position indices
        self.joint_to_drake_idx = {}
        for i, name in enumerate(pos_names):
            # Drake position names include model prefix, e.g., "gen3::joint_1_q"
            for j, our_name in enumerate(self.joint_names):
                if our_name in name:
                    self.joint_to_drake_idx[our_name] = i
                    self.get_logger().info(f"  Mapped {our_name} -> Drake position {i}")
                    break

        # ------------------------------------------------------
        # 5) ROS interfaces
        # ------------------------------------------------------
        # Subscribers
        self.sub_eef_pose = self.create_subscription(
            Pose,
            self.topic_eef_pose,
            self.cb_eef_pose,
            10,
        )
        self.sub_eef_vel = self.create_subscription(
            Twist,
            self.topic_eef_vel,
            self.cb_eef_vel,
            10,
        )
        self.sub_goal = self.create_subscription(
            PoseStamped,
            self.topic_goal_pose,
            self.cb_goal_pose,
            10,
        )
        self.sub_joint_state = self.create_subscription(
            JointState,
            self.topic_joint_state,
            self.cb_joint_state,
            10,
        )

        # Publishers
        self.pub_joint_cmd = self.create_publisher(
            Float64MultiArray,
            self.topic_joint_cmd,
            10,
        )
        self.pub_eef_cmd = self.create_publisher(  # optional (debug)
            Twist,
            self.topic_eef_twist,
            10,
        )

        # Timer
        self.timer = self.create_timer(self.control_dt, self.control_loop)
        
        # Debug status timer (print subscription status every 1 second)
        self.status_timer = self.create_timer(1.0, self.print_subscription_status)
        self.status_print_count = 0

        # Log basic info
        self.get_logger().info(
            f"MPC Catch Node started. YAML config: {config_path}"
        )
        self.get_logger().info(
            f"Publishing joint velocities to [{self.topic_joint_cmd}]"
        )
        if self.publish_cartesian_twist:
            self.get_logger().info(
                f"Also publishing EEF Twist to [{self.topic_eef_twist}]"
            )
        if self.debug:
            self.get_logger().info(
                f"Debug enabled, debug_every = {self.debug_every} steps"
            )

    # ==================== Callbacks ====================

    def cb_eef_pose(self, msg: Pose):
        self.p_eef[:] = [msg.position.x, msg.position.y, msg.position.z]
        self.q_eef[:] = [
            msg.orientation.x,
            msg.orientation.y,
            msg.orientation.z,
            msg.orientation.w,
        ]
        self.have_eef_pose = True

    def cb_eef_vel(self, msg: Twist):
        self.v_eef[:] = [msg.linear.x, msg.linear.y, msg.linear.z]
        self.have_eef_vel = True

    def cb_goal_pose(self, msg: PoseStamped):
        self.p_hit[:] = [
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z,
        ]
        self.goal_active = True  # new goal received → enable control
        self.have_goal = True
        self.last_goal_time = self.get_clock().now()  # Track timestamp

    def cb_joint_state(self, msg: JointState):
        """
        If joint_names is empty, grab msg.name on the first callback.
        Otherwise fill q following the config joint_names order.
        """
        if self.q is None:
            if self.joint_names:
                self.joint_name_to_idx = {
                    name: i for i, name in enumerate(self.joint_names)
                }
                self.q = np.zeros(len(self.joint_names), dtype=float)
            else:
                # Fall back to JointState.name if joint_names missing in the config
                self.joint_names = list(msg.name)
                self.joint_name_to_idx = {
                    name: i for i, name in enumerate(self.joint_names)
                }
                self.q = np.zeros(len(self.joint_names), dtype=float)
                self.get_logger().warn(
                    "Config 'robot.joint_names' empty. Using JointState.name as joint set."
                )

        name_to_pos = {n: p for n, p in zip(msg.name, msg.position)}
        for name, idx in self.joint_name_to_idx.items():
            if name in name_to_pos:
                self.q[idx] = name_to_pos[name]

        self.have_joint_state = True

    # ==================== Debug Status ====================

    def print_subscription_status(self):
        """Print debug status comparing Drake FK vs actual robot."""
        self.status_print_count += 1
        
        # Compact status: P=pose, V=vel, G=goal, J=joint
        p = "P" if self.have_eef_pose else "p"
        v = "V" if self.have_eef_vel else "v"
        g = "G" if self.have_goal else "g"
        j = "J" if self.have_joint_state else "j"
        
        # Distance to target
        if self.have_eef_pose and self.have_goal:
            dist = np.linalg.norm(self.p_hit - self.p_eef)
            dist_str = f"d={dist:.3f}m"
        else:
            dist_str = "d=--"
        
        # Status message
        all_ready = self.have_eef_pose and self.have_eef_vel and self.have_goal and self.have_joint_state
        if all_ready:
            if dist < self.distance_threshold:
                status = "AT_GOAL"
            else:
                status = "ACTIVE"
        else:
            missing = []
            if not self.have_eef_pose: missing.append("pose")
            if not self.have_eef_vel: missing.append("vel")
            if not self.have_goal: missing.append("goal")
            if not self.have_joint_state: missing.append("joint")
            status = f"WAIT:{','.join(missing)}"
        
        # Compare Drake FK with actual robot pose (KEY DEBUG INFO)
        fk_str = ""
        if self.have_joint_state and self.q is not None:
            try:
                p_drake = self.compute_fk_position(self.q)
                fk_error = np.linalg.norm(p_drake - self.p_eef)
                fk_str = f" | FK_err={fk_error:.3f}m drake=[{p_drake[0]:.2f},{p_drake[1]:.2f},{p_drake[2]:.2f}]"
            except Exception as e:
                fk_str = f" | FK_err=FAIL:{e}"
        
        # ALWAYS print joint values separately for debugging
        if self.have_joint_state and self.q is not None:
            q_deg = self.q * 180.0 / np.pi
            self.get_logger().info(
                f"[JOINTS] q_rad=[{self.q[0]:.3f},{self.q[1]:.3f},{self.q[2]:.3f},{self.q[3]:.3f},{self.q[4]:.3f},{self.q[5]:.3f},{self.q[6]:.3f}]"
            )
            self.get_logger().info(
                f"[JOINTS] q_deg=[{q_deg[0]:.1f},{q_deg[1]:.1f},{q_deg[2]:.1f},{q_deg[3]:.1f},{q_deg[4]:.1f},{q_deg[5]:.1f},{q_deg[6]:.1f}]"
            )
        
        self.get_logger().info(
            f"[MPC] [{p}{v}{g}{j}] {status} | {dist_str} | "
            f"eef=[{self.p_eef[0]:.2f},{self.p_eef[1]:.2f},{self.p_eef[2]:.2f}] "
            f"goal=[{self.p_hit[0]:.2f},{self.p_hit[1]:.2f},{self.p_hit[2]:.2f}]"
            f"{fk_str}"
        )

    # ==================== Orientation helpers ====================

    def compute_desired_orientation(self) -> np.ndarray:
        """
        Keep the catching plane vertical (palm stays upright) and aim the EEF
        z-axis horizontally toward the ball.
        
        - z_des: horizontal direction toward the ball (XY plane only, Z=0)
        - y_des: always up (0, 0, 1) → keeps the plane perpendicular to the floor
        - x_des: completed via cross product for a right-handed frame
        
        Returns: [x, y, z, w] quaternion
        """
        # Direction to ball in XY plane only (horizontal)
        dir_vec = self.p_hit - self.p_eef
        dir_xy = np.array([dir_vec[0], dir_vec[1], 0.0])  # Only XY, Z=0
        norm_xy = np.linalg.norm(dir_xy)
        
        if norm_xy < 1e-6:
            # Ball is directly above/below, default to +X direction
            z_des = np.array([1.0, 0.0, 0.0])
        else:
            z_des = dir_xy / norm_xy  # Horizontal direction toward ball
        
        # Y-axis always points UP → keeps catching plane vertical (perpendicular to floor)
        y_des = np.array([0.0, 0.0, 1.0])
        
        # X-axis completes the right-handed frame
        x_des = np.cross(y_des, z_des)
        x_norm = np.linalg.norm(x_des)
        if x_norm < 1e-6:
            # Fallback if y_des and z_des are parallel (shouldn't happen with z_des horizontal)
            x_des = np.array([0.0, 1.0, 0.0])
        else:
            x_des = x_des / x_norm

        R = np.column_stack((x_des, y_des, z_des))
        q_wxyz = tq.mat2quat(R)
        q_des = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
        return q_des

    def compute_angular_velocity(self, q_des: np.ndarray) -> np.ndarray:
        """
        Compute the angular velocity w_cmd needed to rotate the current q_eef to q_des.
        """
        q_curr_wxyz = np.array(
            [self.q_eef[3], self.q_eef[0], self.q_eef[1], self.q_eef[2]]
        )
        q_des_wxyz = np.array(
            [q_des[3], q_des[0], q_des[1], q_des[2]]
        )

        q_curr_inv = tq.qconjugate(q_curr_wxyz)
        q_err = tq.qmult(q_des_wxyz, q_curr_inv)

        angle = 2.0 * np.arccos(np.clip(q_err[0], -1.0, 1.0))
        if angle < 1e-4:
            return np.zeros(3)

        axis = q_err[1:4] / np.sin(angle / 2.0)
        w_cmd = self.ang_kp * angle * axis

        norm_w = np.linalg.norm(w_cmd)
        if norm_w > self.ang_w_max:
            w_cmd *= self.ang_w_max / (norm_w + 1e-8)

        return w_cmd

    # ==================== Jacobian-based IK ====================

    def _reset_drake_context(self):
        """Reset Drake context to default state if it gets corrupted."""
        self.plant_context = self.plant.CreateDefaultContext()
        
    def _set_drake_positions(self, q: np.ndarray):
        """Set Drake joint positions using proper mapping."""
        # Validate input
        if not np.all(np.isfinite(q)):
            raise ValueError(f"Invalid joint positions (non-finite): {q}")
        
        q_drake = np.zeros(self.n_drake_positions)
        
        if hasattr(self, 'joint_to_drake_idx') and self.joint_to_drake_idx:
            for i, name in enumerate(self.joint_names):
                if name in self.joint_to_drake_idx and i < len(q):
                    drake_idx = self.joint_to_drake_idx[name]
                    q_drake[drake_idx] = q[i]
        else:
            q_drake[:min(len(q), self.n_drake_positions)] = q[:min(len(q), self.n_drake_positions)]
        
        # Validate mapped positions
        if not np.all(np.isfinite(q_drake)):
            raise ValueError(f"Invalid Drake positions (non-finite): {q_drake}")
        
        self.plant.SetPositions(self.plant_context, self.robot_model_instance, q_drake)
        return q_drake

    def compute_fk_position(self, q: np.ndarray) -> np.ndarray:
        """
        Compute forward kinematics to get EEF position from joint angles.
        Used for debugging to compare Drake's model with actual robot.
        """
        try:
            self._set_drake_positions(q)
            
            # Get EEF pose in world frame
            eef_pose = self.plant.CalcRelativeTransform(
                self.plant_context,
                self.world_frame,
                self.eef_frame
            )
            return eef_pose.translation()
        except Exception as e:
            # Reset context if it got corrupted
            self._reset_drake_context()
            raise e

    def compute_jacobian(self, q: np.ndarray) -> np.ndarray:
        """
        Computes the 6 x n Jacobian J(q) such that [w; v] = J(q) * qdot.
        This uses the pydrake library for high-performance computation.
        
        Note: Returns Jacobian for first 7 joints (arm only), ignoring gripper joints.
        The tool_offset is used to compute Jacobian at the actual tool tip,
        not just the URDF end_effector_link.
        """
        # Set joint positions using proper mapping
        self._set_drake_positions(q)

        # Calculate the spatial velocity Jacobian using JacobianWrtVariable.kV
        # Returns 6 x n_velocities matrix (rows 0-2: angular, rows 3-5: linear)
        J_full = self.plant.CalcJacobianSpatialVelocity(
            self.plant_context,
            with_respect_to=JacobianWrtVariable.kV,
            frame_B=self.eef_frame,
            p_BoBp_B=np.zeros(3),  # Jacobian at EEF frame origin (ignore tool_offset for now)
            frame_A=self.world_frame,
            frame_E=self.world_frame
        )
        
        # Select Jacobian columns for our arm joints using the Drake index mapping
        # Drake velocity indices match position indices for single-DOF revolute joints
        if hasattr(self, 'joint_to_drake_idx') and self.joint_to_drake_idx:
            # Get columns in our joint order
            col_indices = [self.joint_to_drake_idx[name] for name in self.joint_names 
                          if name in self.joint_to_drake_idx]
            J = J_full[:, col_indices]
        else:
            # Fallback: first 7 columns
            n_arm_joints = min(7, J_full.shape[1])
            J = J_full[:, :n_arm_joints]
        
        return J

    def compute_qdot_from_twist(self, v_des: np.ndarray, w_cmd: np.ndarray):
        """
        Task-priority IK with fixed X constraint.
        
        If fixed_eef_x is set:
          - Primary task: X velocity = correction to maintain X = fixed_eef_x
          - Secondary task: Y, Z, orientation in null-space of X
        
        Otherwise: Standard damped least-squares IK.
        
        IMPORTANT: Drake's spatial velocity Jacobian is ordered as [angular, linear],
        so v6 must be [w_cmd, v_des] to match!
        """
        if self.q is None or not self.have_joint_state:
            return None

        try:
            J = self.compute_jacobian(self.q)  # (6, 7) for arm joints only
        except Exception as e:
            self.get_logger().error(f"Jacobian failed: {e}")
            self._reset_drake_context()
            return None

        n_joints = J.shape[1]  # Should be 7 for Kinova arm
        
        if J.shape[0] != 6:
            self.get_logger().error(f"Jacobian must be 6 x n, got {J.shape}.")
            return None

        # --- Task-priority IK for fixed X plane ---
        if self.fixed_eef_x is not None:
            # Extract X row from Jacobian (linear X is row 3 in Drake order: [ang, lin])
            J_x = J[3:4, :]  # (1, 7) - Jacobian for X velocity only
            
            # Primary task: X velocity to correct any drift from fixed_eef_x
            x_error = self.fixed_eef_x - self.p_eef[0]
            # Use high gain to quickly correct X drift, but zero if already on plane
            if abs(x_error) < 0.002:  # Within 2mm - on the plane
                vx_correction = 0.0
            else:
                vx_correction = 50.0 * x_error  # Very high gain for X correction
                vx_correction = np.clip(vx_correction, -0.5, 0.5)  # Limit correction speed
            
            # Compute qdot for primary task (X correction)
            J_x_pinv = J_x.T @ np.linalg.inv(J_x @ J_x.T + self.lam * np.eye(1))
            qdot_primary = J_x_pinv.flatten() * vx_correction
            
            # Null-space projector: N = I - J_x^+ @ J_x
            N = np.eye(n_joints) - J_x_pinv @ J_x
            
            # Secondary task: Y, Z, and orientation (in null-space of X)
            # Build secondary task Jacobian (exclude X row)
            J_secondary = np.vstack([J[0:3, :], J[4:6, :]])  # [ang_x, ang_y, ang_z, lin_y, lin_z]
            v_secondary = np.array([w_cmd[0], w_cmd[1], w_cmd[2], v_des[1], v_des[2]])
            
            if not np.all(np.isfinite(v_secondary)):
                return None
            
            # Solve secondary task in null-space
            J_sec_N = J_secondary @ N  # Project Jacobian into null-space
            JJt_sec = J_sec_N @ J_sec_N.T
            A_sec = JJt_sec + self.lam * np.eye(5)
            
            cond_A = np.linalg.cond(A_sec)
            if cond_A > 1e12:
                self.get_logger().warn(f"Secondary Jacobian near singular, cond={cond_A:.2e}")
                # Fall back to just primary task
                qdot = qdot_primary
            else:
                qdot_secondary = N @ J_sec_N.T @ np.linalg.solve(A_sec, v_secondary)
                qdot = qdot_primary + qdot_secondary
        else:
            # --- Standard damped least-squares (no X constraint) ---
            v6 = np.concatenate([w_cmd.reshape(3,), v_des.reshape(3,)], axis=0)
            if not np.all(np.isfinite(v6)):
                return None

            JJt = J @ J.T
            A = JJt + self.lam * np.eye(6)

            cond_A = np.linalg.cond(A)
            if cond_A > 1e12:
                self.get_logger().warn(f"Jacobian near singular, cond={cond_A:.2e}")
                return None

            qdot = J.T @ np.linalg.solve(A, v6)
        
        # Ensure output matches joint_state size (should be 7)
        n_actual = len(self.q)
        if len(qdot) < n_actual:
            qdot_out = np.zeros(n_actual)
            qdot_out[:len(qdot)] = qdot
            return qdot_out
        
        return qdot[:n_actual]

    # ==================== Main control loop ====================

    def control_loop(self):
        # Only publish when ALL required topics are received
        if not (self.have_eef_pose and self.have_eef_vel and self.have_goal and self.have_joint_state):
            return  # Do nothing - don't publish zero_cmd
        
        # --- Goal timeout check: if no new goal for goal_timeout seconds, stop ---
        if self.last_goal_time is not None:
            time_since_goal = (self.get_clock().now() - self.last_goal_time).nanoseconds * 1e-9
            if time_since_goal > self.goal_timeout:
                # Goal is stale - ball probably caught/missed
                if self.goal_active:
                    # Send one stop command
                    if self.q is not None:
                        zero_msg = Float64MultiArray()
                        zero_msg.data = [0.0] * len(self.joint_names)
                        self.pub_joint_cmd.publish(zero_msg)
                    
                    self.get_logger().info(
                        f"[CTRL] Goal timeout ({time_since_goal:.2f}s > {self.goal_timeout}s) → STOP, waiting for next ball"
                    )
                    
                    # Reset state
                    self.goal_active = False
                    self.have_goal = False
                    self.p_hit = np.zeros(3)
                return  # Don't control with stale goal

        # --- Distance/speed-based stop check ---
        # If X is fixed, only compute distance in Y-Z plane
        if self.fixed_eef_x is not None:
            # Distance in Y-Z plane only (X is constrained to fixed plane)
            yz_error = self.p_hit[1:3] - self.p_eef[1:3]
            dist_to_target = np.linalg.norm(yz_error)
        else:
            dist_to_target = np.linalg.norm(self.p_hit - self.p_eef)
        vel_magnitude = np.linalg.norm(self.v_eef)
        
        # Stop once close enough to the target
        if dist_to_target < self.distance_threshold:
            # Only publish stop command ONCE when transitioning to goal_reached
            if self.goal_active:
                if self.q is not None:
                    zero_msg = Float64MultiArray()
                    zero_msg.data = [0.0] * len(self.joint_names)
                    self.pub_joint_cmd.publish(zero_msg)

                if self.publish_cartesian_twist:
                    stop = Twist()
                    self.pub_eef_cmd.publish(stop)

                if self.debug:
                    self.get_logger().info(
                        f"[CTRL] Goal reached! d={dist_to_target:.4f}m → STOP, waiting for next goal"
                    )
                
                # Reset state - ready for next goal
                self.goal_active = False
                self.have_goal = False  # Reset to waiting state
                self.p_hit = np.zeros(3)  # Clear old goal
            return  # Don't keep publishing after goal reached

        # --- 1) Compute desired velocity using CONSTANT SPEED (not proportional) ---
        # Move at v_max toward goal, only slow down when very close
        
        p_goal = self.p_hit.copy()
        pos_error = p_goal - self.p_eef
        
        # If X is fixed, only consider Y-Z error for direction
        if self.fixed_eef_x is not None:
            pos_error[0] = 0.0  # X handled by null-space IK
        
        error_norm = np.linalg.norm(pos_error)
        
        if error_norm < 1e-6:
            v_des = np.zeros(3)
        else:
            # Direction to goal (unit vector)
            direction = pos_error / error_norm
            
            # CONSTANT SPEED: always move at v_max
            # Only slow down in final 5cm to avoid overshoot
            slowdown_dist = 0.05  # 5cm
            if error_norm < slowdown_dist:
                # Linear slowdown in final approach
                speed = self.v_max * (error_norm / slowdown_dist)
                speed = max(speed, 0.1)  # Minimum 10 cm/s
            else:
                speed = self.v_max  # Full speed
            
            v_des = direction * speed
        
        # MPC feedforward (optional, small contribution for smoothness)
        a_cmd, _ = self.mpc.solve(
            p_hit=p_goal,
            p_eef=self.p_eef,
            v_eef=self.v_eef,
            p_ref=None,
        )
        v_des = v_des + 0.05 * a_cmd * self.control_dt

        # --- 3) Desired orientation control ---
        if self.disable_orientation_control:
            w_cmd = np.zeros(3)  # No orientation control → faster, but orientation may drift
        elif self.fixed_orientation:
            # Maintain fixed orientation (tilted upward by fixed_orientation_tilt_deg)
            w_cmd = self.compute_angular_velocity(self.fixed_q_des)
        else:
            # Dynamic orientation - face toward the ball
            q_des = self.compute_desired_orientation()
            w_cmd = self.compute_angular_velocity(q_des)

        # --- 4) IK: Cartesian twist → joint velocity ---
        qdot_cmd = self.compute_qdot_from_twist(v_des, w_cmd)
        
        # --- 5) Apply per-joint velocity limits (matches kinova_helper.py) ---
        # Scale uniformly to preserve direction while respecting ALL joint limits
        if qdot_cmd is not None:
            # Calculate how much each joint exceeds its limit
            limit_ratios = np.abs(qdot_cmd) / self.qdot_limits[:len(qdot_cmd)]
            max_ratio = np.max(limit_ratios)
            if max_ratio > 1.0:
                # Scale all joints uniformly to preserve Cartesian direction
                qdot_cmd = qdot_cmd / max_ratio

        # Debug print with predicted EEF pose
        if self.debug:
            self.debug_counter += 1
            if (self.debug_counter % max(self.debug_every, 1) == 0):
                qdot_max_actual = np.max(np.abs(qdot_cmd)) if qdot_cmd is not None else 0.0
                
                # Predict EEF position after applying joint velocities for 1 timestep
                pred_str = ""
                if qdot_cmd is not None and self.q is not None:
                    try:
                        # Predict joint positions after dt
                        q_next = self.q + qdot_cmd * self.control_dt
                        # Compute FK at predicted joint positions
                        p_pred = self.compute_fk_position(q_next)
                        # Also get current FK for comparison
                        p_curr_fk = self.compute_fk_position(self.q)
                        # Distance from predicted to goal
                        d_pred = np.linalg.norm(self.p_hit - p_pred)
                        pred_str = (
                            f"\n[PRED] curr_FK=[{p_curr_fk[0]:.3f},{p_curr_fk[1]:.3f},{p_curr_fk[2]:.3f}] "
                            f"pred_FK=[{p_pred[0]:.3f},{p_pred[1]:.3f},{p_pred[2]:.3f}] "
                            f"goal=[{self.p_hit[0]:.3f},{self.p_hit[1]:.3f},{self.p_hit[2]:.3f}] "
                            f"d_pred={d_pred:.3f}m"
                        )
                    except Exception as e:
                        pred_str = f"\n[PRED] FK failed: {e}"
                
                self.get_logger().info(
                    f"[CTRL] d={dist_to_target:.3f}m | "
                    f"v_des=[{v_des[0]:.2f},{v_des[1]:.2f},{v_des[2]:.2f}] | "
                    f"qdot_max={qdot_max_actual:.3f}"
                    f"{pred_str}"
                )

        # --- 6) Publish joint velocity command ---
        if qdot_cmd is not None:
            msg = Float64MultiArray()
            msg.data = qdot_cmd.tolist()
            self.pub_joint_cmd.publish(msg)

        # Optional: Publish EEF Twist for logging/debugging
        if self.publish_cartesian_twist:
            cmd_twist = Twist()
            cmd_twist.linear.x = float(v_des[0])
            cmd_twist.linear.y = float(v_des[1])
            cmd_twist.linear.z = float(v_des[2])
            cmd_twist.angular.x = float(w_cmd[0])
            cmd_twist.angular.y = float(w_cmd[1])
            cmd_twist.angular.z = float(w_cmd[2])
            self.pub_eef_cmd.publish(cmd_twist)


def main(args=None):
    rclpy.init(args=args)
    node = MPCCatchNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
