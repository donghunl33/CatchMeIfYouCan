# Simulation

Tests `src/mpc/mpc/mpc_node.py` **as is** (no ROS, no robot) against 123 throws recorded in
`rosbag/`. Two simulators share the same pieces:

| | `catch_sim.py` (kinematic) | `mujoco_catch.py` (MuJoCo) |
|---|---|---|
| Purpose | fast sweeps / tuning | physics check + visualization |
| Robot | Gen3 kinematics (Drake) | Gen3 meshes in MuJoCo, 12 cm tool mount, 15 cm Velcro pad |
| Ball | ground-truth ballistic fit | 6 cm Velcro ball simulated by MuJoCo (gravity, contacts) |
| Catch | miss distance < 7.5 cm at the catch plane | ball touches the pad front with its centre on the pad → sticks (Velcro = weld) |
| Output | JSON, figure | JSON, mp4 video, interactive viewer |

Shared:

| Part | How |
|---|---|
| ROS | `rclpy_shim.py`: minimal stand-ins for rclpy and the message types; topics, timers and a simulated clock |
| Camera samples | the recorded measurements (`data/throws.json`) are replayed into the logic of `prediction/ball_prediction_node_11.py` (demo node): fit the first 7 valid samples once, publish the goal at 30 Hz |
| Robot interface | joint-speed commands as in `kinova_mpc_controller.py` + Kortex, with Gen3 spec limits (User Guide R07): joint speed 79.64 °/s (joints 1-4) / 69.91 °/s (joints 5-7), joint acceleration 5.2 rad/s² (joints 1-4) / 10 rad/s² (joints 5-7); command latency 40 ms (assumed); state published at 100 Hz like `kinova_state_publisher.py` (tool tip pose, tool velocity, joint states) |
| Environment | indoors: no wind, no air drag, no spin |

Goal source:
- `--goal-source node11` — the demo prediction (realistic; its error dominates)
- `--goal-source oracle` — same timing as node 11, but the goal is the true crossing point
  (optionally `--oracle-noise`). This isolates the controller.

Joint speed and acceleration limits follow the Gen3 spec. Command latency, ball mass and the
Velcro rule are assumptions (the bags have no data from the final controller to calibrate them).
Compare versions under the same settings rather than trusting absolute numbers;
`--cmd-latency`, `--joint-acc-large`, `--joint-acc-small` change them.
The User Guide also lists 1.0 rad/s² for joints 1-4 under "angular joystick and joint
trajectory"; whether it applies to joint-speed commands is not confirmed, so
`--joint-acc-large 1.0` is run as a worst case.

## Install

```bash
pip install mujoco drake osqp transforms3d pyyaml numpy scipy matplotlib opencv-python
bash sim/get_menagerie.sh          # Kinova Gen3 meshes -> sim/mujoco_menagerie (or set MENAGERIE_DIR)
```

`ffmpeg` is needed for videos. On a machine without a display, render with `MUJOCO_GL=egl`.
On macOS the interactive viewer must be started with `mjpython` instead of `python3`.

## MuJoCo: watch and test

```bash
# interactive viewer (needs a display): plays throws in 4x slow motion
python3 sim/mujoco_catch.py --pkg src/mpc --index 95 --viewer --goal-source oracle
python3 sim/mujoco_catch.py --pkg src/mpc --viewer                 # all throws, demo prediction

# video of one throw
python3 sim/mujoco_catch.py --pkg src/mpc --index 95 --goal-source oracle --video sim/videos/new_95.mp4

# previous vs new, side by side (previous = a checkout of the previous commit)
python3 sim/mujoco_catch.py --pkg src/mpc --compare-pkg /path/to/previous/src/mpc \
    --index 95 --goal-source oracle --camera closeup --video sim/videos/compare_95.mp4

# physics catch rate over all throws
python3 sim/mujoco_catch.py --pkg src/mpc --batch --goal-source oracle --out sim/results/mj_new_oracle.json
```

Options: `--camera side|closeup|front|overview`, `--slowmo 4`, `--width/--height`,
`--throw <recording name>`, `--set mpc.w_stage=40` (config override), `--stamp now` for nodes
whose goal stamp is not `t_hit`.

In the video/viewer: yellow = ball and its trail, green disc = goal sent by the prediction,
light-blue plane = catch plane (x = 0.576 m), blue = catapult (placed at each throw's launch point).

## Kinematic sim: sweeps

```bash
python3 sim/catch_sim.py --pkg src/mpc --goal-source oracle --only-predicted --out sim/results/new_oracle.json
python3 sim/catch_sim.py --pkg /path/to/previous/src/mpc --stamp now --goal-source oracle --only-predicted --out sim/results/old_oracle.json
python3 sim/catch_sim.py --pkg src/mpc --goal-source oracle --set mpc.w_stage=200 --set robot.catch_tilt_deg=0
python3 sim/extract_throws.py rosbag sim/data/throws.json     # rebuild throws from the bags
# worst case: joints 1-4 limited to 1.0 rad/s^2
python3 sim/catch_sim.py --pkg src/mpc --goal-source oracle --only-predicted --joint-acc-large 1.0 \
    --out sim/results/new_oracle_acc1.json
python3 sim/plot_results.py                                   # figure from sim/results
```

## Results (85 throws with a demo-prediction goal)

![comparison](results/comparison.png)

| Condition | Previous | New |
|---|---|---|
| Kinematic, oracle goal | 49% | 75% |
| Kinematic, goal noise 3 cm | 47% | 67% |
| Kinematic, joints 1-4 accel 1.0 rad/s² (worst case) | __% | __% |
| Kinematic, previous assumption (90/100 °/s, 10 rad/s²) | 49% | 75% |
| Kinematic, command latency 80 ms | 48% | 67% |
| Kinematic, demo prediction | 14% | 20% |
| **MuJoCo, oracle goal** | **49%** | **71%** |
| MuJoCo, goal noise 3 cm | 48% | 66% |
| MuJoCo, demo prediction | 15% | 20% |

Ablation (kinematic, oracle goal):

| Velocity law \ IK | strict orientation | headroom orientation |
|---|---|---|
| constant speed (previous) | 49% | 44% |
| time-to-go MPC (new) | 48% | 75% |

Both changes are needed: holding the orientation strictly limits the tool to ~0.4–0.57 m/s
(wrist joints saturate), and the constant-speed law cannot use the extra speed without
overshooting.

With the demo prediction the controller is no longer the bottleneck: the predicted point is
off by ~18 cm (median) from where the ball actually crosses.

Compute time of `control_loop`: median 0.8 ms, p99 3.7 ms (budget 10 ms).

Videos in `videos/`: `compare_95_side.mp4`, `compare_95_closeup.mp4` (oracle goal),
`compare_36_node11_closeup.mp4` (demo prediction). Left = previous, right = new.
