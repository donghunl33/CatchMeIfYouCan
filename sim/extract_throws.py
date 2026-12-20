#!/usr/bin/env python3
"""
Build sim/data/throws.json from the recorded rosbag CSVs.

For every recording with /kinova/ball/init_pose it keeps:
  - the raw ball measurements (ArUco frame, as the prediction node receives them)
  - a ballistic least-squares fit of the throw in the robot base frame, used as the
    ground-truth ball trajectory when scoring a catch.

ArUco -> base transform is the one in prediction/ball_prediction_node_11.py.

Usage:
    python3 sim/extract_throws.py rosbag/ sim/data/throws.json
"""
import csv
import glob
import json
import os
import sys

import numpy as np

R_AR = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
T_AR = np.array([1.591, -0.28, 0.88])
G = 9.81
PLANE_X = 0.576


def load_ball_csv(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None
    if "timestamp" in rows[0]:
        return np.array([[float(r["timestamp"]) * 1e-9, float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])
    if "timestamp_sec" in rows[0]:
        return np.array([[float(r["timestamp_sec"]) + float(r["timestamp_nanosec"]) * 1e-9,
                          float(r["position_x"]), float(r["position_y"]), float(r["position_z"])] for r in rows])
    return None


def find_throw(t, p):
    """Longest run of points moving toward the robot (x decreasing, plausible speed)."""
    best, i = None, 0
    while i < len(t):
        if p[i, 0] > 1.9:
            seg, j = [i], i + 1
            while j < len(t) and p[j, 0] > 0.45:
                dt = t[j] - t[seg[-1]]
                if dt <= 0:
                    j += 1
                    continue
                v = (p[j] - p[seg[-1]]) / dt
                if -8 < v[0] < -1.0 and np.linalg.norm(v) < 10:
                    seg.append(j)
                elif dt > 0.08:
                    break
                j += 1
            if len(seg) >= 12 and (best is None or len(seg) > len(best)):
                best = seg
            i = j
        else:
            i += 1
    return best


def main(bag_root, out_path):
    throws = []
    for d in sorted(glob.glob(os.path.join(bag_root, "ball_*"))):
        f = os.path.join(d, "kinova_ball_init_pose.csv")
        if not os.path.exists(f):
            continue
        try:
            a = load_ball_csv(f)
        except Exception:
            continue
        if a is None or len(a) < 10:
            continue
        t = a[:, 0] - a[0, 0]
        p = (R_AR @ a[:, 1:4].T).T + T_AR
        seg = find_throw(t, p)
        if seg is None:
            continue
        ts, ps = t[seg], p[seg]
        t0 = ts[0]
        tt = ts - t0
        A = np.vstack([np.ones_like(tt), tt]).T
        cx = np.linalg.lstsq(A, ps[:, 0], rcond=None)[0]
        cy = np.linalg.lstsq(A, ps[:, 1], rcond=None)[0]
        cz = np.linalg.lstsq(A, ps[:, 2] + 0.5 * G * tt ** 2, rcond=None)[0]
        res = ps - np.stack([A @ cx, A @ cy, A @ cz - 0.5 * G * tt ** 2], 1)
        rms = float(np.sqrt((res ** 2).mean()))
        if rms > 0.08:
            continue
        th = (PLANE_X - cx[0]) / cx[1]
        hit = [PLANE_X, cy[0] + cy[1] * th, cz[0] + cz[1] * th - 0.5 * G * th ** 2]
        # keep raw measurements up to shortly after the plane crossing
        keep = t <= t0 + th + 0.3
        throws.append(dict(
            name=os.path.basename(d),
            meas_t=t[keep].round(6).tolist(),
            meas_aruco=a[keep, 1:4].round(5).tolist(),
            fit_t0=float(t0),
            fit_p0=[float(cx[0]), float(cy[0]), float(cz[0])],
            fit_v0=[float(cx[1]), float(cy[1]), float(cz[1])],
            t_hit=float(t0 + th),
            hit=[float(h) for h in hit],
            fit_rms=rms,
        ))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump(dict(plane_x=PLANE_X, g=G, throws=throws), open(out_path, "w"))
    print(f"wrote {len(throws)} throws -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rosbag",
         sys.argv[2] if len(sys.argv) > 2 else "sim/data/throws.json")
