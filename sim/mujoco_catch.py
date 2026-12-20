#!/usr/bin/env python3
"""
MuJoCo catch simulation with visualization.

Runs the REAL src/mpc/mpc/mpc_node.py (through rclpy_shim) in a physics scene of the
setup (sim/mujoco_scene.py): Gen3 on a table, 12 cm tool mount, 15 cm Velcro pad,
6 cm Velcro ball, no air drag (indoors).

  * Ball: launched from each recorded throw's fitted trajectory and then simulated by
    MuJoCo (gravity, contacts). It sticks when it touches the pad (Velcro -> weld).
  * Camera samples: the recorded measurements are replayed into the demo prediction
    logic (prediction/ball_prediction_node_11.py), as in sim/catch_sim.py.
  * Robot: joint-speed commands from /kinova/joint_vel_cmd go through the same
    Kortex-like model as catch_sim.py (per-joint clamp, latency, acceleration limit) and
    drive the MuJoCo arm; the arm and pad collide with the ball.

Examples:
  # watch one throw in the interactive viewer (needs a display)
  python3 sim/mujoco_catch.py --pkg src/mpc --index 10 --viewer

  # render a video (offscreen; on a headless machine set MUJOCO_GL=egl)
  python3 sim/mujoco_catch.py --pkg src/mpc --index 10 --video sim/videos/new_10.mp4

  # previous vs new controller side by side
  python3 sim/mujoco_catch.py --pkg src/mpc --compare-pkg /path/to/old/src/mpc --index 10 \\
      --video sim/videos/compare_10.mp4

  # physics catch rate over all throws
  python3 sim/mujoco_catch.py --pkg src/mpc --batch --goal-source oracle --out sim/results/mj_new.json
"""
import argparse
import json
import zlib
import os
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import catch_sim as cs            # noqa: E402  (installs the rclpy shim)
from mujoco_scene import build_xml, PLANE_X, PAD_RADIUS  # noqa: E402
import mujoco                     # noqa: E402

BUS = cs.BUS
G = 9.81
LAUNCH_X = 2.95                   # catapult release, robot frame x [m]


# ======================================================================= robot in MuJoCo
class MujocoKortexRobot:
    """Gen3 in MuJoCo, driven like Kortex joint-speed servoing (see catch_sim.py)."""

    def __init__(self, m, d, cmd_latency=0.04, joint_acc=(5.2,) * 4 + (10.0,) * 3, state_delay=0.005):
        self.m, self.d = m, d
        self.cmd_latency, self.state_delay = cmd_latency, state_delay
        self.joint_acc = np.asarray(joint_acc, float)
        self.qadr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i}")] for i in range(1, 8)])
        self.dadr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i}")] for i in range(1, 8)])
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i}") for i in range(1, 8)]
        self.lo = np.array([m.jnt_range[j, 0] if m.jnt_limited[j] else -np.inf for j in jids])
        self.hi = np.array([m.jnt_range[j, 1] if m.jnt_limited[j] else np.inf for j in jids])
        self.tip_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool_tip")
        self.tool_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "tool")
        self.pad_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pad")
        self.reset()

    def reset(self, q=cs.HOME_Q):
        q = np.array(q, float)
        self.q = np.arctan2(np.sin(q), np.cos(q))      # MuJoCo uses (-pi, pi]
        self.qd = np.zeros(7)
        self.qd_target = np.zeros(7)
        self.pending = []
        self._next_pub = 0.0
        self.apply()

    def on_cmd(self, msg):
        qdot = np.array(msg.data[:7], float)
        if len(qdot) < 7 or not np.all(np.isfinite(qdot)):
            return
        self.pending.append((BUS.t + self.cmd_latency, np.clip(qdot, -cs.BRIDGE_LIMITS, cs.BRIDGE_LIMITS)))

    def step(self, dt):
        while self.pending and self.pending[0][0] <= BUS.t + 1e-12:
            self.qd_target = self.pending.pop(0)[1]
        dq = np.clip(self.qd_target - self.qd, -self.joint_acc * dt, self.joint_acc * dt)
        self.qd = self.qd + dq
        q_new = np.clip(self.q + self.qd * dt, self.lo, self.hi)   # hard joint limits
        self.qd = np.where(q_new != self.q + self.qd * dt, 0.0, self.qd)
        self.q = q_new

    def apply(self):
        self.d.qpos[self.qadr] = self.q
        self.d.qvel[self.dadr] = self.qd

    def tool_state(self):
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        p = d.site_xpos[self.tip_site].copy()
        R = d.xmat[self.tool_body].reshape(3, 3).copy()      # end_effector_link frame
        jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, jacr, p, self.pad_body)
        v = jacp[:, self.dadr] @ self.qd
        w = jacr[:, self.dadr] @ self.qd
        return p, R, v, w

    def publish_state(self):
        if BUS.t + 1e-12 < self._next_pub:
            return
        self._next_pub = BUS.t + 0.01
        p, R, v, w = self.tool_state()
        pose = cs.rclpy_shim.Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, p)
        qx, qy, qz, qw = cs.quat_xyzw_from_R(R)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = qx, qy, qz, qw
        tw = cs.rclpy_shim.Twist()
        tw.linear.x, tw.linear.y, tw.linear.z = map(float, v)
        tw.angular.x, tw.angular.y, tw.angular.z = map(float, w)
        js = cs.rclpy_shim.JointState()
        js.name = list(cs.JOINT_NAMES)
        js.position = [float(x) for x in np.mod(self.q, 2 * np.pi)]
        js.velocity = [float(x) for x in self.qd]
        BUS.publish("/kinova/eef_pose", pose)
        BUS.publish("/kinova/eef/vel", tw)
        BUS.publish("/kinova/joint_states", js)


# ======================================================================= one episode
class Episode:
    """One throw with one controller, stepped 1 ms at a time (so a viewer or a renderer can
    watch it)."""

    def __init__(self, NodeClass, m, throw, args):
        self.m, self.args, self.throw = m, args, throw
        self.d = mujoco.MjData(m)
        joint_acc = [args.joint_acc_large] * 4 + [args.joint_acc_small] * 3
        self.robot = MujocoKortexRobot(m, self.d, args.cmd_latency, joint_acc)
        self.ball_jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball_joint")
        self.ball_q = m.jnt_qposadr[self.ball_jnt]
        self.ball_v = m.jnt_dofadr[self.ball_jnt]
        self.ball_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.ball_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball")
        self.pad_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad")
        self.pad_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pad")
        self.weld = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "velcro")
        self.goal_mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "goal_marker")]
        self.cat_mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "catapult")]
        self.robot_geoms = set(i for i in range(m.ngeom) if m.geom_contype[i] == 2)
        self.robot_geoms.discard(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad"))

        # --- ball: release from the catapult on the fitted trajectory
        self.t_offset = 100.0
        self.p0, self.v0 = np.array(throw["fit_p0"]), np.array(throw["fit_v0"])
        self.tf0 = throw["fit_t0"] + self.t_offset
        s_launch = (LAUNCH_X - self.p0[0]) / self.v0[0]
        self.t_launch = self.tf0 + s_launch
        self.p_launch = self._ballistic(self.t_launch)
        self.t_hit = throw["t_hit"] + self.t_offset
        self.meas_t = np.array(throw["meas_t"]) + self.t_offset
        self.meas_p = np.array(throw["meas_aruco"])
        self.i_meas = 0
        t_start = min(self.t_offset, self.t_launch) - 0.1
        self.t_end = self.t_hit + args.after_hit
        # --- ROS side
        BUS.reset()
        BUS.t = round(t_start, 6)          # set the clock BEFORE the node creates its timers
        for tpc in ("/kinova/eef_pose", "/kinova/eef/vel", "/kinova/joint_states"):
            BUS.delay[tpc] = self.robot.state_delay
        BUS.subs.setdefault("/kinova/joint_vel_cmd", []).append(self.robot.on_cmd)
        BUS.taps.setdefault("/kinova/goal_pose", []).append(self._on_goal)
        self.node = NodeClass()
        oracle = None
        if args.goal_source == "oracle":
            rng = np.random.default_rng(zlib.crc32(throw["name"].encode()))
            noisy = np.array(throw["hit"]) + np.r_[0.0, rng.normal(0.0, args.oracle_noise, 2)]
            oracle = dict(hit=noisy.tolist(), t_hit=throw["t_hit"] + self.t_offset)
        self.pred = cs.PredictionNode11(stamp_mode=args.stamp, oracle=oracle)

        self.d.mocap_pos[self.cat_mocap] = self.p_launch + np.array([0.0, 0.0, 0.0])
        self.d.mocap_pos[self.goal_mocap] = [0, 0, -5]
        self._hold_ball(self.p_launch, np.zeros(3))
        self.robot.reset()
        mujoco.mj_forward(m, self.d)

        self.stuck = False
        self.stuck_time = None
        self.first_robot_contact = None    # name of the first robot geom the ball touched
        self.hit_rec = None
        self.goal = None
        self.trail = []
        self.done = False
        self.wall = time.time()

    def _ballistic(self, t):
        s = t - self.tf0
        return self.p0 + self.v0 * s + np.array([0.0, 0.0, -0.5 * G * s * s])

    def _ballistic_v(self, t):
        s = t - self.tf0
        return self.v0 + np.array([0.0, 0.0, -G * s])

    def _hold_ball(self, p, v):
        d = self.d
        d.qpos[self.ball_q:self.ball_q + 3] = p
        d.qpos[self.ball_q + 3:self.ball_q + 7] = [1, 0, 0, 0]
        d.qvel[self.ball_v:self.ball_v + 6] = np.r_[v, 0, 0, 0]

    def _on_goal(self, msg):
        self.goal = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        self.d.mocap_pos[self.goal_mocap] = self.goal

    def ball_pos(self):
        return self.d.qpos[self.ball_q:self.ball_q + 3].copy()

    def _check_contacts(self):
        d, m = self.d, self.m
        for i in range(d.ncon):
            c = d.contact[i]
            g = {c.geom1, c.geom2}
            if self.ball_geom not in g:
                continue
            other = (g - {self.ball_geom}).pop() if len(g) == 2 else self.ball_geom
            if other == self.pad_geom and not self.stuck:
                # Velcro holds when the ball hits the front face with at least half of
                # it on the pad: ball centre in front of the pad and within its radius.
                mujoco.mj_kinematics(m, d)
                Rp = d.xmat[self.pad_body].reshape(3, 3)
                cp = Rp.T @ (d.xpos[self.ball_body] - d.xpos[self.pad_body])
                if cp[2] > 0.0 and np.hypot(cp[0], cp[1]) <= PAD_RADIUS:
                    self._stick()
                elif self.first_robot_contact is None:
                    self.first_robot_contact = "pad edge/back"
            if other in self.robot_geoms and self.first_robot_contact is None:
                self.first_robot_contact = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other)
                                            or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[other]))

    def _stick(self):
        """Velcro: weld the ball to the pad at the current relative pose."""
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        Rp = d.xmat[self.pad_body].reshape(3, 3)
        pp = d.xpos[self.pad_body]
        rel_p = Rp.T @ (d.xpos[self.ball_body] - pp)
        qp_inv = np.zeros(4); mujoco.mju_negQuat(qp_inv, d.xquat[self.pad_body])
        rel_q = np.zeros(4); mujoco.mju_mulQuat(rel_q, qp_inv, d.xquat[self.ball_body])
        m.eq_data[self.weld, 0:3] = 0.0
        m.eq_data[self.weld, 3:6] = rel_p
        m.eq_data[self.weld, 6:10] = rel_q
        m.eq_data[self.weld, 10] = 1.0
        d.eq_active[self.weld] = 1
        self.stuck = True
        self.stuck_time = BUS.t

    def step(self):
        """Advance 1 ms. Returns False when the episode is over."""
        if self.done:
            return False
        args = self.args
        BUS.deliver_due()
        while self.i_meas < len(self.meas_t) and self.meas_t[self.i_meas] + args.perception_latency <= BUS.t + 1e-12:
            self.pred.on_meas(self.meas_t[self.i_meas], self.meas_p[self.i_meas])
            self.i_meas += 1
        self.pred.tick()
        self.robot.publish_state()
        BUS.run_timers()
        self.robot.step(0.001)
        self.robot.apply()
        if BUS.t < self.t_launch:
            self._hold_ball(self.p_launch, np.zeros(3))
        elif BUS.t - 0.001 < self.t_launch:
            self._hold_ball(self._ballistic(BUS.t), self._ballistic_v(BUS.t))
        mujoco.mj_step(self.m, self.d)
        self._check_contacts()
        BUS.t = round(BUS.t + 0.001, 6)
        if self.hit_rec is None and BUS.t >= self.t_hit:
            p, R, _, _ = self.robot.tool_state()
            b = self._ballistic(self.t_hit)
            self.hit_rec = dict(tool=p.tolist(), ball_free=b.tolist(),
                                err_yz=float(np.linalg.norm(p[1:3] - b[1:3])),
                                pad_angle=float(np.degrees(np.arccos(np.clip(R[0, 2], -1, 1)))))
        if BUS.t >= self.t_end:
            self.done = True
        return not self.done

    def result(self):
        caught = bool(self.stuck)
        return dict(
            name=self.throw["name"], caught=caught,
            stuck_time=None if self.stuck_time is None else float(self.stuck_time - self.t_hit),
            first_robot_contact=self.first_robot_contact,
            err_yz=None if self.hit_rec is None else self.hit_rec["err_yz"],
            pad_angle=None if self.hit_rec is None else self.hit_rec["pad_angle"],
            goal_pred=None if self.pred.pred is None else [PLANE_X, float(self.pred.pred["robot_y"]), float(self.pred.pred["robot_z"])],
            hit=self.throw["hit"],
            wall_s=time.time() - self.wall,
        )

    def status_text(self):
        t = BUS.t - self.t_hit
        if self.stuck:
            s = "CAUGHT"
        elif self.first_robot_contact:
            s = f"hit {self.first_robot_contact}"
        elif self.goal is None:
            s = "waiting for prediction"
        else:
            s = "tracking goal"
        return f"t = {t:+.3f} s (0 = ball at catch plane)   {s}"


# ======================================================================= rendering helpers
def add_trail(scene, pts, rgba=(0.98, 0.78, 0.1, 0.55), size=0.008):
    for p in pts:
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([size, 0, 0]), np.asarray(p, float), np.eye(3).flatten(),
                            np.array(rgba, np.float32))
        scene.ngeom += 1


def label(img, lines, color=(30, 30, 30)):
    import cv2
    y = 30
    for i, ln in enumerate(lines):
        cv2.putText(img, ln, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75 if i == 0 else 0.6,
                    color, 2 if i == 0 else 1, cv2.LINE_AA)
        y += 30 if i == 0 else 26
    return img


def run_viewer(NodeClass, m, throws, args):
    """Interactive viewer: plays the throws one after another in slow motion."""
    import mujoco.viewer
    vd = mujoco.MjData(m)
    print("Viewer: each throw plays in slow motion (--slowmo). Close the window to stop.")
    with mujoco.viewer.launch_passive(m, vd) as v:
        with v.lock():
            v.cam.lookat[:] = [1.3, 0.0, 0.45]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 3.4, 95.0, -12.0
        for i, th in enumerate(throws):
            if not v.is_running():
                break
            ep = Episode(NodeClass, m, th, args)
            t0, sim0 = time.time(), BUS.t
            while v.is_running() and ep.step():
                if BUS.t > ep.t_launch and int(round(BUS.t * 1000)) % 5 == 0:
                    ep.trail.append(ep.ball_pos())
                if int(round(BUS.t * 1000)) % 4 == 0:      # refresh the window every 4 ms sim time
                    with v.lock():
                        vd.qpos[:] = ep.d.qpos
                        vd.qvel[:] = ep.d.qvel
                        vd.mocap_pos[:] = ep.d.mocap_pos
                        mujoco.mj_forward(m, vd)
                        v.user_scn.ngeom = 0
                        add_trail(v.user_scn, ep.trail[-200:])
                    v.sync()
                    lag = (BUS.t - sim0) * args.slowmo - (time.time() - t0)
                    if lag > 0:
                        time.sleep(lag)
            r = ep.result()
            err = "-" if r["err_yz"] is None else f"{r['err_yz']:.3f} m"
            print(f"[{i}] {r['name']}: {'CAUGHT' if r['caught'] else 'missed'}  miss distance {err}")
            time.sleep(1.0)


# ======================================================================= main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkg", required=True, help="mpc package dir (contains mpc/mpc_node.py)")
    ap.add_argument("--stamp", choices=["t_hit", "now"], default="t_hit")
    ap.add_argument("--compare-pkg", default=None, help="second controller, shown side by side in --video")
    ap.add_argument("--compare-stamp", choices=["t_hit", "now"], default="now")
    ap.add_argument("--throws", default=os.path.join(HERE, "data", "throws.json"))
    ap.add_argument("--index", type=int, default=None, help="throw index in throws.json")
    ap.add_argument("--throw", default=None, help="throw name (recording folder)")
    ap.add_argument("--batch", action="store_true", help="run all throws (no rendering) and report catch rate")
    ap.add_argument("--only-predicted", action="store_true", default=True)
    ap.add_argument("--viewer", action="store_true", help="interactive MuJoCo viewer (needs a display)")
    ap.add_argument("--video", default=None, help="write an mp4")
    ap.add_argument("--camera", default="side", choices=["side", "front", "overview", "closeup"])
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--slowmo", type=float, default=4.0, help="slow-motion factor for video/viewer")
    ap.add_argument("--after-hit", type=float, default=0.5, help="[s] keep simulating after t_hit")
    ap.add_argument("--goal-source", choices=["node11", "oracle"], default="node11")
    ap.add_argument("--oracle-noise", type=float, default=0.0)
    ap.add_argument("--cmd-latency", type=float, default=0.04)
    ap.add_argument("--joint-acc-large", type=float, default=5.2, help="[rad/s^2] joints 1-4")
    ap.add_argument("--joint-acc-small", type=float, default=10.0, help="[rad/s^2] joints 5-7")
    ap.add_argument("--perception-latency", type=float, default=0.02)
    ap.add_argument("--menagerie", default=None, help="path to mujoco_menagerie (or set MENAGERIE_DIR)")
    ap.add_argument("--set", action="append", default=[], help="config override, e.g. --set mpc.w_stage=40")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    overrides = {}
    for s in args.set:
        k, v = s.split("=", 1)
        dd = overrides
        for p in k.split(".")[:-1]:
            dd = dd.setdefault(p, {})
        dd[k.split(".")[-1]] = yaml.safe_load(v)

    m = mujoco.MjModel.from_xml_string(build_xml(args.menagerie))
    throws = json.load(open(args.throws))["throws"]
    if args.throw:
        throws = [t for t in throws if t["name"] == args.throw]
    elif args.index is not None:
        throws = [throws[args.index]]

    tmp, _ = cs.prepare_package(os.path.abspath(args.pkg), overrides)
    NodeA = cs.load_node_class(tmp)

    if args.viewer:
        run_viewer(NodeA, m, throws, args)
        return

    if args.video:
        th = throws[0]
        if args.compare_pkg:
            res = render_pair(m, th, args, overrides)
        else:
            ep = Episode(NodeA, m, th, args)
            frames = collect_frames(ep, f"controller: {args.pkg}", args)
            write_video(frames, args.video, args.fps)
            res = [ep.result()]
        print(json.dumps(res, indent=1))
        return

    # batch
    results = []
    for th in throws:
        ep = Episode(NodeA, m, th, args)
        while ep.step():
            pass
        r = ep.result()
        if args.only_predicted and r["goal_pred"] is None:
            continue
        results.append(r)
    cr = float(np.mean([r["caught"] for r in results])) if results else 0.0
    blocked = float(np.mean([(not r["caught"]) and r["first_robot_contact"] is not None for r in results])) if results else 0.0
    summary = dict(pkg=os.path.abspath(args.pkg), goal_source=args.goal_source, n=len(results),
                   catch_rate=cr, missed_but_touched_robot=blocked,
                   err_median=float(np.median([r["err_yz"] for r in results])) if results else None)
    print(json.dumps(summary, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(dict(summary=summary, results=results), open(args.out, "w"))


def render_pair(m, th, args, overrides):
    """Render controller A (--pkg) and B (--compare-pkg) on the same throw, side by side.
    The ROS bus is global, so each controller is simulated on its own and its frames are
    stored; the two frame lists are then stacked."""
    out = []
    frames_all = []
    for pkg, stamp, title in [(args.pkg, args.stamp, "New: time-to-go MPC + priority IK"),
                              (args.compare_pkg, args.compare_stamp, "Previous: constant speed + strict orientation")]:
        tmp, _ = cs.prepare_package(os.path.abspath(pkg), overrides)
        NC = cs.load_node_class(tmp)
        a = argparse.Namespace(**vars(args)); a.stamp = stamp
        ep = Episode(NC, mujoco.MjModel.from_xml_string(build_xml(args.menagerie)), th, a)
        frames_all.append(collect_frames(ep, title, a))
        out.append(dict(title=title, **ep.result()))
    n = min(len(f) for f in frames_all)
    write_video([np.hstack([frames_all[1][i], frames_all[0][i]]) for i in range(n)], args.video, args.fps)
    return out


def write_video(frames, path, fps):
    """RGB frames -> H.264 mp4 (via ffmpeg)."""
    import subprocess
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    H, W = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset",
                          "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def collect_frames(ep, title, args):
    W, H = args.width, args.height
    r = mujoco.Renderer(ep.m, H, W)
    frame_dt = 1.0 / (args.fps * args.slowmo)
    t_next = ep.t_launch - 0.15
    frames = []
    while True:
        alive = ep.step()
        if int(round(BUS.t * 1000)) % 5 == 0 and BUS.t > ep.t_launch:
            ep.trail.append(ep.ball_pos())
        if BUS.t + 1e-9 >= t_next:
            t_next += frame_dt
            r.update_scene(ep.d, camera=args.camera)
            add_trail(r.scene, ep.trail[-200:])
            img = r.render().copy()
            lines = [title, ep.status_text()]
            if ep.goal is not None:
                lines.append(f"goal y={ep.goal[1]:+.2f} z={ep.goal[2]:.2f}  (green disc)")
            frames.append(label(img, lines))
        if not alive:
            break
    r.close()
    return frames


if __name__ == "__main__":
    main()
