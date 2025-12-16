"""
MuJoCo-based Gymnasium environment for Kinova ball catching.
"""

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Optional, Dict, Any
from pathlib import Path


class KinovaBallCatchMuJoCoEnv(gym.Env):
    """
    MuJoCo environment for Kinova Gen3 ball catching task.
    
    Observation space: [joint_pos(7), joint_vel(7), ball_pos_curr(3), ball_pos_prev(3)] = 20D
    Action space: Joint position deltas (7D)
    """
    
    metadata = {"render_modes": ["human", "rgb_array", None], "render_fps": 60}
    
    def __init__(
        self,
        render_mode: Optional[str] = None,
        max_episode_steps: int = 500,
        stage: str = "tracking",
    ):
        """
        Initialize environment.
        
        Args:
            render_mode: "human", "rgb_array", or None
            max_episode_steps: Maximum steps per episode
            stage: "tracking" (Stage 1) or "catching" (Stage 2)
        """
        super().__init__()
        
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.stage = stage
        
        # Load MuJoCo model
        # Try multiple possible paths
        possible_paths = [
            Path(__file__).parent.parent / "assets" / "gen3_ball_catch.xml",
            Path(__file__).parent / "assets" / "gen3_ball_catch.xml",
            Path(__file__).parent.parent.parent / "assets" / "gen3_ball_catch.xml",
        ]
        
        xml_path = None
        for path in possible_paths:
            if path.exists():
                xml_path = path
                break
        
        if xml_path is None:
            # Try to find it in the workspace
            workspace_root = Path(__file__).parent.parent.parent.parent.parent
            xml_path = workspace_root / "mujoco_menagerie" / "kinova_gen3" / "gen3_ball_catch.xml"
            if not xml_path.exists():
                raise FileNotFoundError(f"MuJoCo XML not found. Tried: {possible_paths}")
        
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        
        # Find body and site IDs
        self.ball_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        if self.ball_body_id < 0:
            raise ValueError("Ball body not found in model")
        
        self.eef_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "pinch_site")
        if self.eef_site_id < 0:
            raise ValueError("End-effector site (pinch_site) not found in model")
        
        # Get joint IDs (7 joints for Kinova Gen3)
        self.joint_ids = []
        for i in range(self.model.njnt):
            joint_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if joint_name and "joint" in joint_name and "ball" not in joint_name.lower():
                self.joint_ids.append(i)
        
        if len(self.joint_ids) != 7:
            print(f"Warning: Expected 7 robot joints, found {len(self.joint_ids)}")
        
        # Initial EEF position (will be set in _reset_robot_to_home)
        self.initial_eef_pos = np.zeros(3)
        
        # Target plane x position (EEF x position)
        self.target_plane_x = 0.4561
        
        # Ball initialization ranges
        self.ball_distance_from_eef = 2.0
        self.ball_pos_range_relative = {
            'y': [-0.3, 0.3],
            'z': [-0.3, 0.3],
        }
        
        # Reward parameters
        self.reward_distance_weight = -10.0  # 강화: -1.0 → -10.0
        self.reward_catch_bonus = 100.0
        self.reward_time_penalty = -0.01
        
        # Catching threshold
        self.catch_threshold = 0.15  # 15cm
        
        # EEF plate for catching (15cm diameter)
        self.eef_plate_radius = 0.075
        
        # Observation space: [joint_pos(7), joint_vel(7), ball_pos_curr(3), ball_pos_prev(3)] = 20D
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(20,),
            dtype=np.float32
        )
        
        # Action space: Joint position deltas (7D)
        self.action_space = spaces.Box(
            low=-0.1,
            high=0.1,
            shape=(7,),
            dtype=np.float32
        )
        
        # Track previous ball position for observation
        self.ball_pos_prev = np.zeros(3)
        
        # Step counter
        self.step_count = 0
        
        # Reset robot to home position
        self._reset_robot_to_home()
    
    def _reset_robot_to_home(self):
        """Reset robot to home position with EEF at x=0.4561m plane."""
        home_key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if home_key_id >= 0:
            keyframe_id = self.model.key(home_key_id).id
            self.data.qpos[:self.model.nq] = self.model.key(keyframe_id).qpos[:]
        else:
            # Default home position
            self.data.qpos[:7] = [0, 0.26, 3.14, -2.27, 0, 0.96, 1.57]
        
        self.data.qvel[:7] = 0
        mujoco.mj_forward(self.model, self.data)
        self.initial_eef_pos = self._get_eef_position().copy()
    
    def _sample_ball_initial_state(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample random initial ball position and velocity.
        논문 방식: spawn_pos ~ Uniform(range), v0는 목표 박스를 통과하도록 물리학적으로 계산.
        
        공을 spawn_pos에서 던져서 EEF 주변 박스 (x=0.456, y=0.002±0.3, z=0.434±0.3)를
        통과하도록 초기 속도 v0를 계산.
        
        Returns:
            pos: (3,) initial position [x, y, z]
            vel: (3,) initial velocity [vx, vy, vz]
        """
        # 1) 공 초기 위치 범위 (spawn_pos ~ Uniform)
        spawn_pos_range = {
            'x': [2.0, 2.8],  # EEF로부터 약 1.5~2.3m
            'y': [-0.5, 0.5],
            'z': [0.3, 0.7],
        }
        
        pos = np.array([
            rng.uniform(*spawn_pos_range['x']),
            rng.uniform(*spawn_pos_range['y']),
            rng.uniform(*spawn_pos_range['z']),
        ])
        
        # 2) 목표 박스: EEF 주변 (x=0.456, y=0.002±0.3, z=0.434±0.3)
        target_center = self.initial_eef_pos.copy()  # [0.456, 0.002, 0.434]
        y_radius = 0.3
        z_radius = 0.3
        
        # 목표 박스 안에서 랜덤 점 샘플링
        target_y = target_center[1] + rng.uniform(-y_radius, y_radius)
        target_z = target_center[2] + rng.uniform(-z_radius, z_radius)
        target = np.array([target_center[0], target_y, target_z])
        
        # 3) 비행 시간 샘플링 (0.3~0.6초)
        T = rng.uniform(0.3, 0.6)
        
        # 4) 중력 가속도 벡터 (MuJoCo 중력 사용)
        gravity = self.model.opt.gravity
        gz = gravity[2] if len(gravity) > 2 else -9.81
        a = np.array([0.0, 0.0, gz])  # MuJoCo는 보통 [0, 0, -9.81]
        
        # 5) 투사체 운동 역산: v0 = (p_target - p0 - 0.5 * a * T^2) / T
        vel = (target - pos - 0.5 * a * (T ** 2)) / T
        
        # 6) (선택) 작은 노이즈 추가로 더 robust하게 (ChatGPT 제안)
        v0_noise = rng.normal(scale=0.1, size=3)  # 작은 노이즈 (0.1 m/s)
        vel = vel + v0_noise
        
        return pos, vel
    
    def _get_ball_position(self) -> np.ndarray:
        """Get current ball position in world frame."""
        ball_xpos = self.data.xpos[self.ball_body_id]
        return ball_xpos.copy()
    
    def _get_eef_position(self) -> np.ndarray:
        """Get current end-effector position in world frame."""
        eef_xpos = self.data.site_xpos[self.eef_site_id]
        return eef_xpos.copy()
    
    def _get_eef_orientation(self) -> np.ndarray:
        """Get current end-effector orientation (quaternion) in world frame."""
        eef_xmat = self.data.site_xmat[self.eef_site_id]
        R = eef_xmat.reshape(3, 3)
        trace = np.trace(R)
        if trace > 0:
            s = np.sqrt(trace + 1.0) * 2
            w = 0.25 * s
            x = (R[2, 1] - R[1, 2]) / s
            y = (R[0, 2] - R[2, 0]) / s
            z = (R[1, 0] - R[0, 1]) / s
        else:
            if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
                s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
                w = (R[2, 1] - R[1, 2]) / s
                x = 0.25 * s
                y = (R[0, 1] + R[1, 0]) / s
                z = (R[0, 2] + R[2, 0]) / s
            elif R[1, 1] > R[2, 2]:
                s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
                w = (R[0, 2] - R[2, 0]) / s
                x = (R[0, 1] + R[1, 0]) / s
                y = 0.25 * s
                z = (R[1, 2] + R[2, 1]) / s
            else:
                s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
                w = (R[1, 0] - R[0, 1]) / s
                x = (R[0, 2] + R[2, 0]) / s
                y = (R[1, 2] + R[2, 1]) / s
                z = 0.25 * s
        return np.array([w, x, y, z])
    
    def _get_eef_direction(self) -> np.ndarray:
        """Get EEF direction vector (normal of the plate, pointing in +x direction)."""
        eef_xmat = self.data.site_xmat[self.eef_site_id]
        R = eef_xmat.reshape(3, 3)
        # EEF x-axis direction (first column of rotation matrix)
        direction = R[:, 0]
        return direction
    
    def _get_joint_states(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get current joint positions and velocities."""
        joint_pos = np.array([self.data.qpos[i] for i in self.joint_ids])
        joint_vel = np.array([self.data.qvel[i] for i in self.joint_ids])
        return joint_pos, joint_vel
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        joint_pos, joint_vel = self._get_joint_states()
        ball_pos_curr = self._get_ball_position()
        
        obs = np.concatenate([
            joint_pos,
            joint_vel,
            ball_pos_curr,
            self.ball_pos_prev,
        ])
        
        return obs.astype(np.float32)
    
    def _compute_reward(self) -> Tuple[float, bool]:
        """
        Compute reward based on stage.
        Removed hard constraints, now uses rewards to guide behavior.
        """
        ball_pos = self._get_ball_position()
        eef_pos = self._get_eef_position()
        
        distance = np.linalg.norm(ball_pos - eef_pos)
        
        ball_x_distance_to_target = abs(ball_pos[0] - self.target_plane_x)
        eef_x_distance_to_target = abs(eef_pos[0] - self.target_plane_x)
        
        reward = self.reward_distance_weight * distance
        
        # (1) Ball bonus for being near the plane
        plane_ball_bonus = -10.0 * ball_x_distance_to_target
        
        # (2) EEF reward for being near the plane (감소: 50.0 → 10.0)
        eef_plane_reward = 10.0 / (eef_x_distance_to_target + 0.1)
        
        # (3) Bonus for ball and EEF meeting near the plane
        on_plane_threshold = 0.05
        if ball_x_distance_to_target < on_plane_threshold and eef_x_distance_to_target < on_plane_threshold:
            on_plane_bonus = 20.0 / (distance + 0.1)
        else:
            on_plane_bonus = 0.0
        
        reward += plane_ball_bonus + eef_plane_reward + on_plane_bonus
        
        # EEF direction bonus: +x direction
        eef_direction = self._get_eef_direction()
        desired_direction = np.array([1.0, 0.0, 0.0])
        direction_alignment = np.dot(eef_direction, desired_direction)
        direction_bonus = 5.0 * direction_alignment
        reward += direction_bonus
        
        # Stage-specific rewards
        done = False
        if self.stage == "catching":
            # Catch condition:
            # 1. Ball is near target plane, EEF is near target plane
            # 2. Ball is within EEF plate (15cm diameter)
            # 3. EEF plate normal is in +x direction
            on_target_plane_x = (ball_x_distance_to_target < on_plane_threshold) and \
                                (eef_x_distance_to_target < on_plane_threshold)
            
            eef_direction_aligned = np.dot(eef_direction, desired_direction) > 0.9
            
            ball_yz = ball_pos[[1, 2]]
            eef_yz = eef_pos[[1, 2]]
            distance_yz = np.linalg.norm(ball_yz - eef_yz)
            on_plate = distance_yz < self.eef_plate_radius
            
            if on_target_plane_x and on_plate and eef_direction_aligned:
                reward += self.reward_catch_bonus
                return reward, True
        
        reward += self.reward_time_penalty
        
        # Ball fell to ground
        if ball_pos[2] < 0.1:
            done = True
        
        # Ball passed target plane
        if ball_pos[0] < self.target_plane_x - 0.1:
            done = True
        
        # Max steps reached
        if self.step_count >= self.max_episode_steps:
            done = True
        
        return reward, done
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to initial state."""
        super().reset(seed=seed)
        
        # Reset robot to home
        self._reset_robot_to_home()
        
        # Sample ball initial state
        rng = np.random.default_rng(seed)
        ball_pos, ball_vel = self._sample_ball_initial_state(rng)
        
        # Set ball position and velocity
        ball_qpos_start = 7  # First 7 are robot joints
        ball_qvel_start = 7
        
        self.data.qpos[ball_qpos_start:ball_qpos_start+3] = ball_pos
        self.data.qpos[ball_qpos_start+3:ball_qpos_start+7] = [1, 0, 0, 0]  # Identity quaternion
        
        self.data.qvel[ball_qvel_start:ball_qvel_start+3] = ball_vel
        self.data.qvel[ball_qvel_start+3:ball_qvel_start+6] = [0, 0, 0]  # No angular velocity
        
        # Forward kinematics
        mujoco.mj_forward(self.model, self.data)
        
        # Initialize previous ball position
        self.ball_pos_prev = self._get_ball_position().copy()
        
        # Reset step counter
        self.step_count = 0
        
        obs = self._get_observation()
        info = {
            "ball_pos": self._get_ball_position(),
            "eef_pos": self._get_eef_position(),
            "distance": np.linalg.norm(self._get_ball_position() - self._get_eef_position()),
        }
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Step environment forward."""
        # Apply action as joint position deltas
        for i, joint_id in enumerate(self.joint_ids):
            self.data.ctrl[joint_id] = self.data.qpos[joint_id] + action[i]
        
        # Step simulation
        mujoco.mj_step(self.model, self.data)
        
        # Update previous ball position
        self.ball_pos_prev = self._get_ball_position().copy()
        
        # Increment step counter
        self.step_count += 1
        
        # Compute reward and done
        reward, done = self._compute_reward()
        
        # Get observation
        obs = self._get_observation()
        
        # Info
        info = {
            "ball_pos": self._get_ball_position(),
            "eef_pos": self._get_eef_position(),
            "distance": np.linalg.norm(self._get_ball_position() - self._get_eef_position()),
        }
        
        truncated = False
        
        return obs, reward, done, truncated, info
    
    def render(self):
        """Render environment."""
        if self.render_mode == "human":
            # Use MuJoCo viewer
            import mujoco.viewer
            mujoco.viewer.launch(self.model, self.data)
        elif self.render_mode == "rgb_array":
            # Return RGB array
            renderer = mujoco.Renderer(self.model, height=480, width=640)
            renderer.update_scene(self.data)
            return renderer.render()
    
    def close(self):
        """Close environment."""
        pass
