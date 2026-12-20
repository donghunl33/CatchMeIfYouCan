#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPC-based Cartesian catch controller for Kinova Gen3 (joint-velocity version).

Pipeline (every control_dt):
  1. Time-to-go T = t_hit - now   (t_hit from goal header.stamp, see cb_goal_pose)
  2. Time-to-go MPC (cartesian_mpc.py) plans accelerations over the horizon under
     accel / velocity / workspace limits and returns a velocity plan.
  3. Commanded EEF linear velocity = planned velocity one MPC step ahead.
  4. Orientation: hold the start orientation; tilt the pad upward shortly before the catch.
  5. Task-priority IK: keep the catch plane (x) as primary task, Y/Z + orientation
     in its null space. Jacobian is evaluated at the tool tip (tool_offset).

- Ball prediction: /kinova/goal_pose (PoseStamped, p_hit; header.stamp = t_hit)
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

        # MPC parameters
        mpc_dt = float(cfg_mpc.get("dt", 0.02))
        horizon_N = int(cfg_mpc.get("horizon_N", 30))
        a_max = float(cfg_mpc.get("a_max", 8.0))
        mpc_v_max = float(cfg_mpc.get("v_max", 1.2))
        w_stage = float(cfg_mpc.get("w_stage", 20.0))
        w_terminal = float(cfg_mpc.get("w_terminal", 2000.0))
        w_vel_terminal = float(cfg_mpc.get("w_vel_terminal", 20.0))
        w_control = float(cfg_mpc.get("w_control", 0.02))
        w_jerk = float(cfg_mpc.get("w_jerk", 0.002))
        ws_min = cfg_mpc.get("workspace_min", None)   # [x, y, z] or null
        ws_max = cfg_mpc.get("workspace_max", None)
        # Time-to-go handling
        self.default_T = float(cfg_mpc.get("default_T", 0.45))   # used if goal has no t_hit
        self.max_T = float(cfg_mpc.get("max_T", 1.5))             # ignore t_hit further away
        self.hold_after_hit = float(cfg_mpc.get("hold_after_hit", 0.3))
        # State used as the MPC initial condition
        self.v0_cmd_blend = float(cfg_mpc.get("v0_cmd_blend", 0.7))  # 1 = last command, 0 = measured
        self.latency_comp = float(cfg_mpc.get("latency_comp", 0.03)) # [s] look-ahead for p0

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
        self.v_max = float(cfg_robot.get("v_max", 1.5))   # final |v| clamp after MPC
        self.ang_kp = float(cfg_robot.get("ang_kp", 0.5))
        self.ang_w_max = float(cfg_robot.get("ang_w_max", 0.5))
        self.qdot_max = float(cfg_robot.get("qdot_max", 1.57))  # Max joint velocity [rad/s] (~90 deg/s)
        # Per-joint velocity limits - INCREASED for faster motion
        # Kinova Gen3 hardware max: ~100 deg/s for base joints, ~130 deg/s for wrist
        DEG2RAD = np.pi / 180.0
        self.qdot_limits = np.array([75.0]*4 + [65.0]*3) * DEG2RAD   # = kinova_helper.py (Gen3 spec 79.64 / 69.91 deg/s)
        self.qddot_limits = np.asarray(cfg_robot.get("qddot_limits", [5.2]*4 + [10.0]*3), float)  # [rad/s^2] Gen3 hard limits
        self.qdot_prev = np.zeros(7)
        self.joint_accel_mode = str(cfg_robot.get("joint_accel_mode", "none"))
        self.disable_orientation_control = bool(cfg_robot.get("disable_orientation_control", False))
        # "headroom": orientation uses only the joint speed left after positioning (fast)
        # "strict":   orientation is a full IK task (old behaviour, wrist-limited)
        self.orientation_mode = str(cfg_robot.get("orientation_mode", "headroom"))
        # In headroom mode, fall back to strict orientation while the orientation error
        # is above this angle (limits how far the pad can tilt during fast moves).
        self.orientation_max_err_deg = float(cfg_robot.get("orientation_max_err_deg", 25.0))
        self._ori_err_deg = 0.0
        # "mpc" (default) or "constant_speed" (previous version's law, for comparison)
        self.velocity_law = str(cfg_mpc.get("velocity_law", "mpc"))
        self.fixed_orientation = bool(cfg_robot.get("fixed_orientation", True))  # Hold start orientation (+ catch tilt)
        self.goal_timeout = float(cfg_robot.get("goal_timeout", 0.5))  # Stop if no new goal for this long

        # Catch tilt: the pad normal is tilted UP by catch_tilt_deg, starting when
        # time-to-go < tilt_start_T. The tilt is applied relative to the orientation the
        # EEF had when the node first received a pose (the home pose), so roll is kept.
        self.catch_tilt_deg = float(cfg_robot.get("catch_tilt_deg", 15.0))
        self.tilt_start_T = float(cfg_robot.get("tilt_start_T", 0.3))
        self.q_home = None  # [x, y, z, w], captured from the first eef_pose

        if self.fixed_orientation:
            self.get_logger().info(
                f"Fixed orientation mode: hold start pose, tilt {self.catch_tilt_deg}° up when T < {self.tilt_start_T}s")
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
        # In fixed-X mode the MPC plans Y and Z only (X is held by the primary IK task).
        self.mpc_axes = [1, 2] if self.fixed_eef_x is not None else [0, 1, 2]
        sel = self.mpc_axes
        self.mpc = CartesianCatchMPC(
            dt=mpc_dt,
            N=horizon_N,
            a_max=a_max,
            v_max=mpc_v_max,
            w_stage=w_stage,
            w_terminal=w_terminal,
            w_vel_terminal=w_vel_terminal,
            w_control=w_control,
            w_jerk=w_jerk,
            p_min=None if ws_min is None else np.asarray(ws_min, float)[sel],
            p_max=None if ws_max is None else np.asarray(ws_max, float)[sel],
            n_axes=len(sel),
        )
        self.v_cmd_prev = np.zeros(3)   # last commanded EEF linear velocity
        self._last_qdot_scale = 1.0
        self.a_cmd_prev = np.zeros(3)   # last planned acceleration (jerk term)
        self.last_plan = None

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
        self.t_hit = None           # absolute ball arrival time [s, ROS clock]
        self.t_hit_from_stamp = False

        # Only used for the status print (the MPC itself does not stop early)
        self.distance_threshold = 0.05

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
        if self.q_home is None:
            self.q_home = self.q_eef.copy()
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
        now = self.get_clock().now()
        now_s = now.nanoseconds * 1e-9
        stamp_s = ros_time_to_sec(msg.header.stamp)

        # header.stamp = predicted arrival time (t_hit). Older prediction nodes stamp with
        # "now"; in that case (stamp not in the future) assume default_T from the first goal.
        if self.max_T > stamp_s - now_s > 0.02:
            self.t_hit = stamp_s
            self.t_hit_from_stamp = True
        elif not self.goal_active or self.t_hit is None:
            self.t_hit = now_s + self.default_T
            self.t_hit_from_stamp = False

        if not self.goal_active:
            # new ball: reset the command memory
            self.v_cmd_prev = self.v_eef.copy()
            self.a_cmd_prev = np.zeros(3)
        self.goal_active = True  # new goal received → enable control
        self.have_goal = True
        self.last_goal_time = now  # Track timestamp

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

    def compute_catch_orientation(self, T_go: float) -> np.ndarray:
        """
        Start (home) orientation, with the pad normal (EEF z-axis) tilted UP, ramping
        from 0 at time-to-go = tilt_start_T to catch_tilt_deg at the catch. Returns [x, y, z, w].
        """
        q0 = self.q_home if self.q_home is not None else self.q_eef
        if self.catch_tilt_deg == 0.0 or T_go is None or T_go > self.tilt_start_T:
            return q0.copy()
        # ramp the tilt in over tilt_start_T (no step change of the target)
        frac = float(np.clip(1.0 - T_go / max(self.tilt_start_T, 1e-3), 0.0, 1.0))
        q0_wxyz = np.array([q0[3], q0[0], q0[1], q0[2]])
        n0 = tq.quat2mat(q0_wxyz)[:, 2]          # pad normal
        axis = np.cross(n0, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(axis) < 1e-6:
            return q0.copy()
        axis /= np.linalg.norm(axis)
        q_tilt = tq.axangle2quat(axis, np.radians(self.catch_tilt_deg * frac))
        q_wxyz = tq.qmult(q_tilt, q0_wxyz)       # rotate about a world axis
        return np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])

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
        if q_err[0] < 0.0:      # take the short way around
            q_err = -q_err

        angle = 2.0 * np.arccos(np.clip(q_err[0], -1.0, 1.0))
        self._ori_err_deg = float(np.degrees(angle))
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
            return eef_pose.multiply(self.tool_offset)  # tool tip, like Kortex reports
        except Exception as e:
            # Reset context if it got corrupted
            self._reset_drake_context()
            raise e

    def compute_jacobian(self, q: np.ndarray) -> np.ndarray:
        """
        Computes the 6 x n Jacobian J(q) such that [w; v] = J(q) * qdot.
        This uses the pydrake library for high-performance computation.
        
        Note: Returns Jacobian for first 7 joints (arm only), ignoring gripper joints.
        It is evaluated at the tool tip (tool_offset, in the end_effector_link frame),
        the same point Kortex reports as the EEF pose.
        """
        # Set joint positions using proper mapping
        self._set_drake_positions(q)

        # Calculate the spatial velocity Jacobian using JacobianWrtVariable.kV
        # Returns 6 x n_velocities matrix (rows 0-2: angular, rows 3-5: linear)
        J_full = self.plant.CalcJacobianSpatialVelocity(
            self.plant_context,
            with_respect_to=JacobianWrtVariable.kV,
            frame_B=self.eef_frame,
            p_BoBp_B=self.tool_offset,  # Jacobian at the tool tip (where /kinova/eef_pose is)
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
        Task-priority IK (recursive null-space projection, damped least squares).

          1. X velocity that keeps the EEF on the catch plane (if fixed_eef_x is set)
          2. Linear velocity from the MPC (Y, Z)
          3. Angular velocity (orientation / catch tilt), in the null space of 1-2
        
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
        self._last_qdot_scale = 1.0
        
        if J.shape[0] != 6:
            self.get_logger().error(f"Jacobian must be 6 x n, got {J.shape}.")
            return None

        # --- Task-priority IK ---
        # Drake rows: J[0:3] angular, J[3:6] linear (x, y, z).
        # Priority 1: catch plane (linear X), if fixed_eef_x is set
        # Priority 2: linear velocity (Y, Z; or X, Y, Z without a fixed plane)
        # Priority 3: orientation (angular), only in the null space of 1 and 2,
        #             so tilting the pad never slows down the positioning.
        tasks = []
        if self.fixed_eef_x is not None:
            x_error = self.fixed_eef_x - self.p_eef[0]
            if abs(x_error) < 0.002:  # Within 2mm - on the plane
                vx_correction = 0.0
            else:
                vx_correction = float(np.clip(50.0 * x_error, -0.5, 0.5))
            tasks.append((J[3:4, :], np.array([vx_correction])))
            tasks.append((J[4:6, :], v_des[1:3].reshape(2)))
        else:
            tasks.append((J[3:6, :], v_des.reshape(3)))
        tasks.append((J[0:3, :], w_cmd.reshape(3)))

        qdot = np.zeros(n_joints)
        N = np.eye(n_joints)
        lim = self.qdot_limits[:n_joints]
        n_pos_levels = len(tasks) - 1
        for level, (Ji, vi) in enumerate(tasks):
            if not np.all(np.isfinite(vi)):
                return None
            JN = Ji @ N
            A = JN @ JN.T + self.lam * np.eye(Ji.shape[0])
            if np.linalg.cond(A) > 1e12:
                self.get_logger().warn(f"IK level {level} near singular; skipping it")
                continue
            JN_pinv = JN.T @ np.linalg.inv(A)        # damped pseudo-inverse
            dq = JN_pinv @ (vi - Ji @ qdot)

            headroom = (self.orientation_mode == "headroom"
                        and self._ori_err_deg < self.orientation_max_err_deg)
            if level == n_pos_levels and headroom:
                # Orientation only uses the joint-speed headroom left by the position
                # tasks: qdot + alpha*dq within limits, alpha in [0, 1]. Holding the
                # orientation exactly makes the wrist the bottleneck (tool speed ~0.5 m/s
                # instead of ~1.5-2 m/s at the home pose).
                alpha = 1.0
                for j in range(n_joints):
                    if abs(dq[j]) < 1e-12:
                        continue
                    room = (lim[j] - qdot[j]) if dq[j] > 0 else (-lim[j] - qdot[j])
                    alpha = min(alpha, max(0.0, room / dq[j]))
                dq = alpha * dq
            elif level == n_pos_levels - 1 and headroom:
                # Position tasks done: make them feasible first (uniform scaling keeps
                # the Cartesian direction), so orientation can use what is left.
                q_tmp = qdot + dq
                ratio = np.max(np.abs(q_tmp) / lim)
                if ratio > 1.0:
                    q_tmp = q_tmp / ratio
                    self._last_qdot_scale = 1.0 / ratio
                qdot = q_tmp
                N = N - JN_pinv @ JN
                continue
            qdot = qdot + dq
            N = N - JN_pinv @ JN
        
        # Ensure output matches joint_state size (should be 7)
        n_actual = len(self.q)
        if len(qdot) < n_actual:
            qdot_out = np.zeros(n_actual)
            qdot_out[:len(qdot)] = qdot
            return qdot_out
        
        return qdot[:n_actual]

    # ==================== Helpers ====================

    def _publish_stop(self):
        self.qdot_prev = np.zeros(7)
        if self.q is not None:
            zero_msg = Float64MultiArray()
            zero_msg.data = [0.0] * len(self.joint_names)
            self.pub_joint_cmd.publish(zero_msg)
        if self.publish_cartesian_twist:
            self.pub_eef_cmd.publish(Twist())

    def _reset_goal(self):
        self.qdot_prev = np.zeros(7)
        self.goal_active = False
        self.have_goal = False
        self.p_hit = np.zeros(3)
        self.t_hit = None
        self.v_cmd_prev = np.zeros(3)
        self.a_cmd_prev = np.zeros(3)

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
                    self._publish_stop()
                    self.get_logger().info(
                        f"[CTRL] Goal timeout ({time_since_goal:.2f}s > {self.goal_timeout}s) → STOP, waiting for next ball"
                    )
                    self._reset_goal()
                return  # Don't control with stale goal

        now_s = self.get_clock().now().nanoseconds * 1e-9
        T_go = None if self.t_hit is None else self.t_hit - now_s

        # --- Catch finished: hold briefly after the predicted arrival, then stop ---
        if T_go is not None and T_go < -self.hold_after_hit:
            if self.goal_active:
                self._publish_stop()
                self.get_logger().info(
                    f"[CTRL] {self.hold_after_hit:.2f}s after t_hit → STOP, waiting for next ball")
                self._reset_goal()
            return

        # --- 1) MPC: plan accelerations over the horizon (time-to-go aware) ---
        sel = self.mpc_axes
        # Initial condition. The robot follows our velocity command with some lag, so the
        # last command is a better guess of the velocity it is about to have than the
        # (delayed) measurement. p0 is pushed forward by latency_comp.
        v0 = self.v0_cmd_blend * self.v_cmd_prev + (1.0 - self.v0_cmd_blend) * self.v_eef
        p0 = self.p_eef + v0 * self.latency_comp
        T_plan = None if T_go is None else max(T_go - self.latency_comp, 0.0)

        plan = self.mpc.plan(
            p0=p0[sel], v0=v0[sel], p_goal=self.p_hit[sel],
            T_go=T_plan, a_prev=self.a_cmd_prev[sel],
        )
        self.last_plan = plan

        # --- 2) Commanded linear velocity = planned velocity one MPC step ahead ---
        v_des = np.zeros(3)
        v_des[sel] = plan["v"][1]
        a_cmd = np.zeros(3)
        a_cmd[sel] = plan["a"][0]
        if self.velocity_law == "constant_speed":
            # Legacy law (previous version), kept for comparison: full speed toward the
            # goal, linear slow-down in the last 5 cm.
            err = self.p_hit - self.p_eef
            if self.fixed_eef_x is not None:
                err[0] = 0.0
            en = np.linalg.norm(err)
            speed = self.v_max if en >= 0.05 else max(self.v_max * en / 0.05, 0.1)
            v_des = np.zeros(3) if en < 1e-6 else err / en * speed
            a_cmd = np.zeros(3)
        v_norm = np.linalg.norm(v_des)
        if v_norm > self.v_max:
            v_des *= self.v_max / v_norm
        # (X velocity in fixed-X mode is produced by the primary IK task.)

        # Distance used for logging only
        if self.fixed_eef_x is not None:
            dist_to_target = np.linalg.norm(self.p_hit[1:3] - self.p_eef[1:3])
        else:
            dist_to_target = np.linalg.norm(self.p_hit - self.p_eef)

        # --- 3) Desired orientation control ---
        if self.disable_orientation_control:
            w_cmd = np.zeros(3)  # No orientation control → faster, but orientation may drift
        elif self.fixed_orientation:
            # Hold the start orientation; tilt the pad up shortly before the catch
            w_cmd = self.compute_angular_velocity(self.compute_catch_orientation(T_go))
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
                self._last_qdot_scale *= 1.0 / max_ratio

            # --- 5b) Joint acceleration limits (Gen3 hard limits), optional ---
            if self.joint_accel_mode != "none":
                prev = self.qdot_prev[:len(qdot_cmd)]
                step = self.qddot_limits[:len(qdot_cmd)] * self.control_dt
                dq = qdot_cmd - prev
                if self.joint_accel_mode == "per_joint":
                    qdot_cmd = prev + np.clip(dq, -step, step)
                else:  # "uniform"
                    r = np.max(np.abs(dq) / step)
                    if r > 1.0:
                        qdot_cmd = prev + dq / r
                        self._last_qdot_scale *= 1.0 / r
            self.qdot_prev = qdot_cmd.copy()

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
            # Remember what we asked for (initial condition of the next MPC solve).
            # If joint limits scaled the command, the scaled Cartesian velocity is kept.
            self.v_cmd_prev = v_des * self._last_qdot_scale
            self.a_cmd_prev = a_cmd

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
