# MPC Package

Time-to-go Cartesian MPC + task-priority IK for catching a thrown ball with a Kinova Gen3.
The node turns the predicted catch point (and arrival time) into joint-velocity commands.

## Node

```bash
ros2 run mpc mpc_node
```

## Topics

**Subscribes:**
- `/kinova/eef_pose` (`Pose`) — tool-tip pose reported by Kortex
- `/kinova/eef/vel` (`Twist`) — tool-tip velocity
- `/kinova/goal_pose` (`PoseStamped`) — catch point; `header.stamp` = predicted arrival time `t_hit`
- `/kinova/joint_states` (`JointState`) — joint positions

**Publishes:**
- `/kinova/joint_vel_cmd` (`Float64MultiArray`) — joint velocities (rad/s), executed by `control/kinova_mpc_controller`
- `/kinova/eef_twist_cmd` (`Twist`) — commanded tool twist (debug, off by default)

## Algorithm (every 10 ms)

1. **Time-to-go.** `T = t_hit − now`, from the goal's `header.stamp`. If the stamp is not in the
   future (older prediction nodes stamp with "now"), `T` is assumed to be `default_T` after the
   first goal.
2. **Time-to-go MPC** (`cartesian_mpc.py`). Per-axis double-integrator model, horizon
   `horizon_N × dt` (0.6 s). Cost: position error with a low weight before the catch time and a
   high weight from the catch time on, low speed at the catch time, acceleration and
   acceleration-change effort. Constraints: per-axis acceleration, velocity and workspace bounds.
   Solved as a small QP with OSQP (warm-started) and re-solved every tick (receding horizon).
3. **Velocity command.** The commanded tool velocity is the planned velocity one MPC step ahead.
   The MPC's initial state uses the last command blended with the measured velocity
   (`v0_cmd_blend`) and a look-ahead of `latency_comp`, because the robot follows commands
   with a delay.
4. **Orientation.** Hold the start (home) orientation; from `T = tilt_start_T` the pad tilts
   up gradually, reaching `catch_tilt_deg` at the catch.
5. **Task-priority IK** (damped least squares, recursive null-space projection; Jacobian from
   Drake at the tool tip, `tool_offset`):
   1. stay on the catch plane `x = fixed_eef_x`
   2. Y/Z velocity from the MPC
   3. orientation — in `headroom` mode it only uses the joint-speed headroom left by 1–2.
      Holding the orientation strictly makes the wrist (joints 5–6) the bottleneck: at the home
      pose the tool can then move only ~0.4–0.57 m/s instead of ~1.5–2.3 m/s. If the orientation
      error grows above `orientation_max_err_deg`, orientation is enforced strictly again.
6. **Joint limits.** Commands are kept within 75 / 65 °/s (joints 1-4 / 5-7; Gen3 spec 79.64 /
   69.91 °/s, same values as `control/kinova_helper.py`). If a joint exceeds its limit, all joints are scaled
   together so the Cartesian direction is kept.
7. **Stop.** `hold_after_hit` seconds after `t_hit`, or if no goal arrives for `goal_timeout`,
   a zero command is sent and the node waits for the next ball.

## Configuration

`mpc/config/mpc_config.yaml`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `control.control_dt` | 0.01 s | Control loop period (100 Hz) |
| `mpc.dt`, `mpc.horizon_N` | 0.02 s, 30 | MPC step and horizon (0.6 s) |
| `mpc.a_max`, `mpc.v_max` | 8.0 m/s², 1.2 m/s | Per-axis limits in the MPC |
| `mpc.w_stage` / `mpc.w_terminal` | 20 / 2000 | Position weight before / from the catch time |
| `mpc.w_vel_terminal` | 20 | Speed weight from the catch time |
| `mpc.w_control`, `mpc.w_jerk` | 0.02, 0.002 | Acceleration and acceleration-change weights |
| `mpc.workspace_min/max` | [0.3,−0.6,0.12] / [0.9,0.6,1.0] m | Tool position bounds |
| `mpc.default_T` | 0.45 s | Time-to-go when the goal carries no `t_hit` |
| `mpc.v0_cmd_blend`, `mpc.latency_comp` | 0.7, 0.03 s | MPC initial state (see step 3) |
| `mpc.velocity_law` | `mpc` | `constant_speed` = previous law, for comparison |
| `robot.tool_offset` | [0, 0, 0.12] m | Tool tip in `end_effector_link` frame (Kortex reports this point) |
| `robot.fixed_eef_x` | 0.576 m | Catch plane (`null` → the MPC also plans X) |
| `robot.orientation_mode` | `headroom` | `strict` = orientation as a full IK task (previous behaviour) |
| `robot.orientation_max_err_deg` | 25° | Above this error, orientation is enforced strictly |
| `robot.catch_tilt_deg`, `robot.tilt_start_T` | 15°, 0.3 s | Pad tilt just before the catch (0 = off) |
| `robot.ang_kp`, `robot.ang_w_max` | 2.0, 1.0 rad/s | Orientation gain and limit |
| `robot.v_max` | 1.5 m/s | Final clamp on the commanded tool speed |
| `robot.goal_timeout`, `mpc.hold_after_hit` | 0.5 s, 0.3 s | Stop conditions |
| `robot.joint_accel_mode` | `none` | Extra joint acceleration limit in the node: `none` (robot enforces its own), `per_joint`, `uniform` (slows the arm down, not recommended) |
| `robot.qddot_limits` | [5.2×4, 10×3] rad/s² | Joint acceleration limits used by `joint_accel_mode` |

## Simulation

The node can be tested without ROS or the robot: `sim/` replays 123 recorded throws through the
real `mpc_node.py`, in a fast kinematic simulator and in a MuJoCo scene of the setup (Velcro pad
and ball, video and interactive viewer). See [`sim/README.md`](../../sim/README.md).

Simulated result (85 throws where the demo prediction produces a goal; goal = true crossing
point, so only the controller is compared):

| Version | Kinematic (miss < 7.5 cm) | MuJoCo (ball sticks) | Median miss |
|---|---|---|---|
| Previous (constant-speed law + strict orientation) | 49% | 51% | 8.3 cm |
| This version | 64% | 64% | 4.0 cm |

Robot limits in the simulation follow the Gen3 spec (joint speed 79.64 / 69.91 °/s, joint
acceleration 5.2 / 10 rad/s²). With the demo's own prediction the rates are 14–15% → 18–19%:
prediction error (median ~18 cm) dominates there.

## Dependencies

`drake`, `osqp`, `scipy`, `transforms3d`, `numpy`, `pyyaml`
