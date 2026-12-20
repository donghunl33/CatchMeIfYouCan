#!/usr/bin/env python3
"""
Catch simulation for the mpc package (no ROS needed).

It runs the REAL src/mpc/mpc/mpc_node.py through a small rclpy stand-in
(rclpy_shim.py) and closes the loop with:

  * Ball:       recorded throws (sim/data/throws.json). The raw camera measurements are
                replayed into a copy of the prediction logic of
                prediction/ball_prediction_node_11.py (the node used in the demo).
                The ballistic fit of each throw is the ground-truth trajectory.
  * Robot:      Kinova Gen3 kinematics (Drake, same URDF as the node) driven like Kortex
                SINGLE_LEVEL_SERVOING joint-speed commands: per-joint speed clamp
                (kinova_helper.py), command latency, per-joint acceleration limit.
                It publishes /kinova/eef_pose (tool tip), /kinova/eef/vel,
                /kinova/joint_states at 100 Hz like kinova_state_publisher.py.
  * Score:      at the true time the ball crosses the catch plane (x = 0.576 m), the
                distance in the plane between the ball and the tool tip. A catch counts
                if it is below --catch-radius (default 0.075 m, a 15 cm pad).

Usage:
    python3 sim/catch_sim.py --pkg src/mpc --out sim/results/new.json
    python3 sim/catch_sim.py --pkg /path/to/original/src/mpc --stamp now --out sim/results/old.json
"""
import argparse
import copy
import importlib
import json
import zlib
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rclpy_shim  # noqa: E402

rclpy_shim.install()
BUS = rclpy_shim.BUS

from pydrake.multibody.parsing import Parser  # noqa: E402
from pydrake.multibody.plant import MultibodyPlant  # noqa: E402
from pydrake.multibody.tree import JacobianWrtVariable  # noqa: E402

HOME_Q = np.array([0.0, 0.2619, 3.1416, 4.0142, 0.0, 0.9599, 1.5708])  # Kinova "Home"
# Tool tip in end_effector_link frame, measured from the recorded home pose
# (Kortex /kinova/eef_pose vs URDF FK). The node's config uses [0, 0, 0.12].
TRUE_TOOL_OFFSET = np.array([0.0015, -0.0049, 0.1193])
JOINT_NAMES = [f"joint_{i}" for i in range(1, 8)]
DEG = np.pi / 180.0
BRIDGE_LIMITS = np.array([75, 75, 75, 75, 65, 65, 65]) * DEG  # kinova_helper.py clamp
G = 9.81


# ======================================================================= helpers
def stripped_urdf(src, dst):
    """URDF without visual/collision tags (meshes use package:// paths)."""
    import re
    s = open(src).read()
    s = re.sub(r"<visual>.*?</visual>", "", s, flags=re.S)
    s = re.sub(r"<collision>.*?</collision>", "", s, flags=re.S)
    open(dst, "w").write(s)


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v
    return d


def prepare_package(pkg_dir, overrides):
    """Copy the mpc package to a temp dir, strip URDF meshes, apply config overrides."""
    tmp = tempfile.mkdtemp(prefix="mpc_sim_")
    shutil.copytree(os.path.join(pkg_dir, "mpc"), os.path.join(tmp, "mpc"))
    cfg_path = os.path.join(tmp, "mpc", "config", "mpc_config.yaml")
    cfg = yaml.safe_load(open(cfg_path))
    deep_update(cfg, overrides or {})
    urdf_rel = cfg.get("robot", {}).get("urdf_path", "./urdf/kinovaGen3.urdf")
    urdf_abs = os.path.normpath(os.path.join(tmp, "mpc", urdf_rel))
    stripped_urdf(urdf_abs, urdf_abs)
    cfg.setdefault("debug", {})["enable"] = False
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    return tmp, urdf_abs


def load_node_class(tmp):
    for m in [k for k in sys.modules if k == "mpc" or k.startswith("mpc.")]:
        del sys.modules[m]
    if tmp in sys.path:
        sys.path.remove(tmp)
    sys.path.insert(0, tmp)
    mod = importlib.import_module("mpc.mpc_node")
    return mod.MPCCatchNode


def quat_xyzw_from_R(R):
    import transforms3d.quaternions as tq
    w, x, y, z = tq.mat2quat(R)
    return x, y, z, w


# ======================================================================= robot
class KortexJointSpeedRobot:
    """Kinematic Gen3 driven by joint-speed commands, Kortex high-level style."""

    def __init__(self, urdf, cmd_latency=0.04, joint_acc=(5.2,) * 4 + (10.0,) * 3, state_delay=0.005):
        self.plant = MultibodyPlant(0.0)
        mi = Parser(self.plant).AddModels(urdf)[0]
        self.plant.WeldFrames(self.plant.world_frame(), self.plant.GetFrameByName("base_link", mi))
        self.plant.Finalize()
        self.ctx = self.plant.CreateDefaultContext()
        self.mi = mi
        self.eef = self.plant.GetFrameByName("end_effector_link")
        self.W = self.plant.world_frame()
        self.cmd_latency = cmd_latency
        self.joint_acc = np.asarray(joint_acc, float)   # per joint [rad/s^2]
        self.state_delay = state_delay
        self.reset()

    def reset(self, q=HOME_Q):
        self.q = np.array(q, float)
        self.qd = np.zeros(7)
        self.qd_target = np.zeros(7)
        self.pending = []           # (apply_time, qdot)
        self.sat_count = 0
        self.cmd_count = 0
        self._next_pub = 0.0

    # bridge: kinova_mpc_controller.py (rad/s -> deg/s, clamp) -> Kortex
    def on_cmd(self, msg):
        qdot = np.array(msg.data[:7], float)
        if len(qdot) < 7 or not np.all(np.isfinite(qdot)):
            return
        self.cmd_count += 1
        if np.any(np.abs(qdot) > BRIDGE_LIMITS + 1e-9):
            self.sat_count += 1
        self.pending.append((BUS.t + self.cmd_latency, np.clip(qdot, -BRIDGE_LIMITS, BRIDGE_LIMITS)))

    def step(self, dt):
        while self.pending and self.pending[0][0] <= BUS.t + 1e-12:
            self.qd_target = self.pending.pop(0)[1]
        dq = np.clip(self.qd_target - self.qd, -self.joint_acc * dt, self.joint_acc * dt)
        self.qd = self.qd + dq
        self.q = self.q + self.qd * dt

    def tool_state(self):
        self.plant.SetPositions(self.ctx, self.mi, self.q)
        X = self.plant.CalcRelativeTransform(self.ctx, self.W, self.eef)
        p = X.multiply(TRUE_TOOL_OFFSET)
        J = self.plant.CalcJacobianSpatialVelocity(self.ctx, JacobianWrtVariable.kV, self.eef,
                                                   TRUE_TOOL_OFFSET, self.W, self.W)
        tw = J @ self.qd     # [w; v]
        return p, X.rotation().matrix(), tw[3:], tw[:3]

    def publish_state(self):
        if BUS.t + 1e-12 < self._next_pub:
            return
        self._next_pub += 0.01   # 100 Hz, like kinova_state_publisher.py
        p, R, v, w = self.tool_state()
        pose = rclpy_shim.Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, p)
        qx, qy, qz, qw = quat_xyzw_from_R(R)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = qx, qy, qz, qw
        tw = rclpy_shim.Twist()
        tw.linear.x, tw.linear.y, tw.linear.z = map(float, v)
        tw.angular.x, tw.angular.y, tw.angular.z = map(float, w)
        js = rclpy_shim.JointState()
        js.name = list(JOINT_NAMES)
        js.position = [float(x) for x in np.mod(self.q, 2 * np.pi)]  # Kortex reports 0..360 deg
        js.velocity = [float(x) for x in self.qd]
        BUS.publish("/kinova/eef_pose", pose)
        BUS.publish("/kinova/eef/vel", tw)
        BUS.publish("/kinova/joint_states", js)


# ======================================================================= prediction
class PredictionNode11:
    """Logic of prediction/ball_prediction_node_11.py (fit once on the first 7 valid
    points, publish the same goal at 30 Hz until the ball passes robot x < 0.7)."""

    R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
    T = np.array([1.591, -0.28, 0.88])

    def __init__(self, stamp_mode="t_hit", n_fit=7, z_min=0.5, z_goal=-1.015 + 0.10,
                 x_goal=0.576, x_stop=0.7, oracle=None):
        self.stamp_mode = stamp_mode
        self.oracle = oracle   # dict(hit=[x,y,z], t_hit=abs time) -> replace the fitted goal
        self.n_fit, self.z_min, self.z_goal = n_fit, z_min, z_goal
        self.x_goal, self.x_stop = x_goal, x_stop
        self.valid = []
        self.fit = None
        self.pred = None
        self.active = False
        self.next_pub = None
        self.goal_time = None

    def to_robot(self, p):
        return self.R @ np.asarray(p, float) + self.T

    def on_meas(self, t, p_ar):
        robot_x = self.to_robot(p_ar)[0]
        if self.active and robot_x < self.x_stop:
            self.active = False
        if self.fit is None:
            if p_ar[2] > self.z_min:
                self.valid.append((t, *p_ar))
                if len(self.valid) >= self.n_fit:
                    self._do_fit()
            else:
                self.valid = []

    def _do_fit(self):
        P = np.array(self.valid[: self.n_fit])
        t0 = P[0, 0]
        tn = P[:, 0] - t0
        cx = np.polyfit(tn, P[:, 1], 1)
        ay = -4.9
        by, cy = np.polyfit(tn, P[:, 2] - ay * tn * tn, 1)
        cz = np.polyfit(tn, P[:, 3], 1)
        if abs(cz[0]) < 1e-6:
            return
        th = (self.z_goal - cz[1]) / cz[0]
        x = cx[0] * th + cx[1]
        y = ay * th * th + by * th + cy
        pr = self.to_robot([x, y, self.z_goal])
        self.fit = dict(t0=t0)
        self.pred = dict(t=th, robot_y=pr[1], robot_z=pr[2])
        if self.oracle is not None:
            # same publish timing as node_11, but the true crossing point / time
            self.pred = dict(t=self.oracle["t_hit"] - t0,
                             robot_y=self.oracle["hit"][1], robot_z=self.oracle["hit"][2])
        self.active = True
        self.next_pub = BUS.t + 1.0 / 30.0     # first publish on the 30 Hz timer
        self.goal_time = None

    def tick(self):
        if not self.active or self.next_pub is None or BUS.t + 1e-12 < self.next_pub:
            return
        self.next_pub += 1.0 / 30.0
        msg = rclpy_shim.PoseStamped()
        t_stamp = BUS.t
        if self.stamp_mode == "t_hit":
            t_stamp = self.fit["t0"] + self.pred["t"]
        msg.header.stamp = rclpy_shim.sec_to_time(t_stamp)
        msg.header.frame_id = "base_link"
        msg.pose.position.x = self.x_goal
        msg.pose.position.y = float(self.pred["robot_y"])
        msg.pose.position.z = float(self.pred["robot_z"])
        if self.goal_time is None:
            self.goal_time = BUS.t
        BUS.publish("/kinova/goal_pose", msg)


# ======================================================================= one throw
def run_throw(NodeClass, robot, throw, args, record=False):
    BUS.reset()
    t_offset = 100.0            # keep sim times positive and away from 0
    BUS.t = t_offset
    BUS.delay["/kinova/eef_pose"] = robot.state_delay
    BUS.delay["/kinova/eef/vel"] = robot.state_delay
    BUS.delay["/kinova/joint_states"] = robot.state_delay
    robot.reset()
    BUS.subs.setdefault("/kinova/joint_vel_cmd", []).append(robot.on_cmd)
    node = NodeClass()
    oracle = None
    if args.goal_source == "oracle":
        rng = np.random.default_rng(zlib.crc32(throw["name"].encode()))
        noisy = np.array(throw["hit"]) + np.r_[0.0, rng.normal(0.0, args.oracle_noise, 2)]
        oracle = dict(hit=noisy.tolist(), t_hit=throw["t_hit"] + t_offset)
    pred = PredictionNode11(stamp_mode=args.stamp, oracle=oracle)

    meas_t = np.array(throw["meas_t"]) + t_offset
    meas_p = np.array(throw["meas_aruco"])
    p0, v0 = np.array(throw["fit_p0"]), np.array(throw["fit_v0"])
    tf0 = throw["fit_t0"] + t_offset
    t_hit = throw["t_hit"] + t_offset

    def ball(t):
        s = t - tf0
        return p0 + v0 * s + np.array([0, 0, -0.5 * G * s * s])

    dt = 0.001
    i_meas = 0
    t_end = t_hit + 0.35
    hit_rec = None
    log = []
    wall = time.time()
    while BUS.t < t_end:
        BUS.deliver_due()
        # camera samples arrive after the perception latency
        while i_meas < len(meas_t) and meas_t[i_meas] + args.perception_latency <= BUS.t + 1e-12:
            pred.on_meas(meas_t[i_meas], meas_p[i_meas])
            i_meas += 1
        pred.tick()
        robot.publish_state()
        BUS.run_timers()
        robot.step(dt)
        BUS.t = round(BUS.t + dt, 6)
        if hit_rec is None and BUS.t >= t_hit:
            p_tool, R_tool, _, _ = robot.tool_state()
            n = R_tool[:, 2]   # pad normal (EEF z-axis); +x = facing the thrower
            hit_rec = dict(tool=p_tool.tolist(), ball=ball(t_hit).tolist(),
                           pad_angle=float(np.degrees(np.arccos(np.clip(n[0], -1, 1)))),
                           pad_up=float(np.degrees(np.arcsin(np.clip(n[2], -1, 1)))))
        if record and abs(BUS.t * 100 - round(BUS.t * 100)) < 1e-6:
            pt = robot.tool_state()[0]
            log.append([BUS.t - t_offset, *pt, *ball(BUS.t)])

    tool, b = np.array(hit_rec["tool"]), np.array(hit_rec["ball"])
    err_yz = float(np.linalg.norm(tool[1:3] - b[1:3]))
    goal_t = pred.goal_time
    out = dict(
        name=throw["name"],
        err_yz=err_yz,
        err_x=float(tool[0] - b[0]),
        caught=bool(err_yz < args.catch_radius),
        pad_angle=hit_rec["pad_angle"], pad_up=hit_rec["pad_up"],
        hit=b.tolist(), tool=tool.tolist(),
        goal_pred=None if pred.pred is None else [0.576, float(pred.pred["robot_y"]), float(pred.pred["robot_z"])],
        time_available=None if goal_t is None else float(t_hit - goal_t),
        sat_frac=float(robot.sat_count / max(1, robot.cmd_count)),
        n_cmd=robot.cmd_count,
        wall_s=time.time() - wall,
        errors=[l for l in BUS.log if l[1] == "ERROR"][:3],
    )
    if record:
        out["traj"] = log
    return out


# ======================================================================= main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkg", required=True, help="path to the mpc ROS package (contains mpc/mpc_node.py)")
    ap.add_argument("--throws", default=os.path.join(HERE, "data", "throws.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--stamp", choices=["t_hit", "now"], default="t_hit",
                    help="goal header.stamp: predicted arrival time (patched node_11) or now (original)")
    ap.add_argument("--cmd-latency", type=float, default=0.04, help="[s] joint-speed command latency")
    ap.add_argument("--joint-acc-large", type=float, default=5.2, help="[rad/s^2] joints 1-4")
    ap.add_argument("--joint-acc-small", type=float, default=10.0, help="[rad/s^2] joints 5-7")
    ap.add_argument("--perception-latency", type=float, default=0.02, help="[s] camera-to-prediction delay")
    ap.add_argument("--catch-radius", type=float, default=0.075, help="[m] pad radius for a catch")
    ap.add_argument("--goal-source", choices=["node11", "oracle"], default="node11",
                    help="node11: replay the demo prediction logic. oracle: same timing, but the "
                         "goal is the true crossing point (+ --oracle-noise) -> isolates the controller")
    ap.add_argument("--oracle-noise", type=float, default=0.0, help="[m] std of goal noise in oracle mode")
    ap.add_argument("--only-predicted", action="store_true",
                    help="skip throws where node_11 never produces a goal")
    ap.add_argument("--set", action="append", default=[],
                    help="config override, e.g. --set mpc.w_stage=40 (repeatable)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N throws")
    ap.add_argument("--record", type=int, default=0, help="store trajectories of the first N throws")
    ap.add_argument("--only-reachable", action="store_true",
                    help="only throws whose crossing point is within |y|<0.6, 0.12<z<1.0")
    args = ap.parse_args()

    overrides = {}
    for s in args.set:
        k, v = s.split("=", 1)
        d = overrides
        parts = k.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(v)

    tmp, urdf = prepare_package(os.path.abspath(args.pkg), overrides)
    NodeClass = load_node_class(tmp)
    joint_acc = [args.joint_acc_large] * 4 + [args.joint_acc_small] * 3
    robot = KortexJointSpeedRobot(urdf, cmd_latency=args.cmd_latency, joint_acc=joint_acc)

    throws = json.load(open(args.throws))["throws"]
    if args.only_reachable:
        throws = [t for t in throws if abs(t["hit"][1]) < 0.6 and 0.12 < t["hit"][2] < 1.0]
    if args.limit:
        throws = throws[: args.limit]

    results = []
    for i, th in enumerate(throws):
        r = run_throw(NodeClass, robot, th, args, record=i < args.record)
        if args.only_predicted and r["goal_pred"] is None:
            continue
        results.append(r)
    errs = np.array([r["err_yz"] for r in results])
    caught = np.array([r["caught"] for r in results])
    summary = dict(pkg=os.path.abspath(args.pkg), stamp=args.stamp, goal_source=args.goal_source,
                   oracle_noise=args.oracle_noise, n=len(results),
                   catch_rate=float(caught.mean()), err_median=float(np.median(errs)),
                   err_p90=float(np.percentile(errs, 90)),
                   sat_frac_mean=float(np.mean([r["sat_frac"] for r in results])),
                   pad_angle_median=float(np.median([r["pad_angle"] for r in results])),
                   pad_angle_p90=float(np.percentile([r["pad_angle"] for r in results], 90)),
                   params=dict(cmd_latency=args.cmd_latency, joint_acc=joint_acc,
                               perception_latency=args.perception_latency,
                               catch_radius=args.catch_radius, overrides=overrides))
    print(json.dumps(summary, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(dict(summary=summary, results=results), open(args.out, "w"))
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
