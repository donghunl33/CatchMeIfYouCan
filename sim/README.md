# Controller simulation

Tests `src/mpc/mpc/mpc_node.py` **as is** (no ROS, no robot) against 123 throws recorded in
`rosbag/`. Use it to compare controller versions and tune `mpc_config.yaml` before trying the robot.

## What is simulated

| Part | How |
|---|---|
| ROS | `rclpy_shim.py`: minimal stand-ins for rclpy and the message types; topics, timers and a simulated clock |
| Ball | Recorded camera samples (`data/throws.json`). The ballistic fit of each throw is the ground truth |
| Prediction | Logic of `prediction/ball_prediction_node_11.py` (demo node): fit the first 7 valid samples once, publish the goal at 30 Hz |
| Robot | Gen3 kinematics (Drake, same URDF). Joint-speed commands as in `kinova_mpc_controller.py` + Kortex: per-joint clamp (90/100 deg/s), command latency (40 ms), joint acceleration limit (10 rad/s²) |
| State | `/kinova/eef_pose` (tool tip, 0.12 m in front of `end_effector_link`, as Kortex reports it), `/kinova/eef/vel`, `/kinova/joint_states` at 100 Hz |
| Score | At the true time the ball crosses x = 0.576 m: distance in the catch plane between the ball and the tool tip. Caught if < 7.5 cm (15 cm pad) |

Goal source:
- `--goal-source node11` — the demo prediction (realistic, but its error dominates)
- `--goal-source oracle` — same timing as node 11, but the goal is the true crossing point
  (optionally `--oracle-noise`). This isolates the controller.

Latency, acceleration limit and pad radius are assumptions (the bags have no data from the final
controller to calibrate them). Compare versions under the same settings rather than trusting
absolute numbers; `--cmd-latency`, `--joint-acc`, `--catch-radius` change them.

## Install

```bash
pip install drake osqp transforms3d pyyaml numpy scipy matplotlib
```

## Run

```bash
# new controller (this repo), goal stamp carries t_hit
python3 sim/catch_sim.py --pkg src/mpc --goal-source oracle --only-predicted --out sim/results/new_oracle.json

# previous controller (e.g. a checkout of the previous commit), goal stamp = now
python3 sim/catch_sim.py --pkg /path/to/previous/src/mpc --stamp now --goal-source oracle --only-predicted --out sim/results/old_oracle.json

# override config values without editing the yaml
python3 sim/catch_sim.py --pkg src/mpc --goal-source oracle --set mpc.w_stage=200 --set robot.catch_tilt_deg=0

# rebuild data/throws.json from the bags
python3 sim/extract_throws.py rosbag sim/data/throws.json

# figure from sim/results/{old,new}_*.json
python3 sim/plot_results.py
```

## Results (85 throws with a demo-prediction goal)

![comparison](results/comparison.png)

| Condition | Previous | New |
|---|---|---|
| Oracle goal | 49% | 72% |
| Oracle goal + 3 cm noise | 47% | 69% |
| Joint accel 5 rad/s² | 51% | 65% |
| Joint accel 20 rad/s² | 49% | 74% |
| Command latency 80 ms | 48% | 67% |
| Demo prediction (node 11) | 14% | 19% |

Ablation (oracle goal):

| Velocity law \ IK | strict orientation | headroom orientation |
|---|---|---|
| constant speed (previous) | 49% | 52% (pad tilts ~32°) |
| time-to-go MPC (new) | 49% | 72% (pad tilts ~16°) |

Both changes are needed: holding the orientation strictly limits the tool to ~0.4–0.57 m/s
(wrist joints saturate), and the constant-speed law cannot use the extra speed without
overshooting.

Compute time of `control_loop` in this sim: median 0.8 ms, p99 3.7 ms (budget 10 ms).

Pad tilt at the catch (angle between pad normal and +x) is reported as `pad_angle`; median
16° with the 15° catch tilt.
