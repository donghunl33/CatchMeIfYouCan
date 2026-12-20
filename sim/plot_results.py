#!/usr/bin/env python3
"""Plot old-vs-new simulation results from sim/results/*.json -> sim/results/comparison.png"""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
C_OLD, C_NEW, INK, INK2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
conds = [("oracle", "Oracle goal\n(base)"), ("oracle_noise3cm", "Goal noise\n3 cm"), ("oracle_acc5", "Joint accel\n5 rad/s²"),
         ("oracle_acc20", "Joint accel\n20 rad/s²"), ("oracle_lat80ms", "Cmd latency\n80 ms"), ("node11", "Demo\nprediction")]
fig = plt.figure(figsize=(13, 8.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.45, wspace=0.22)

ax = fig.add_subplot(gs[0, :])
x = np.arange(len(conds)); w = 0.36
for k, (tag, col, lab) in enumerate([("old", C_OLD, "Original (constant speed + strict orientation)"),
                                     ("new", C_NEW, "New (time-to-go MPC + priority IK)")]):
    vals = [100 * json.load(open(f"{D}/{tag}_{c}.json"))["summary"]["catch_rate"] for c, _ in conds]
    b = ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=col, label=lab, zorder=3)
    for xi, v in zip(x + (k - 0.5) * (w + 0.02), vals):
        ax.text(xi, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, color=INK)
n = json.load(open(f"{D}/old_oracle.json"))["summary"]["n"]
ax.set_xticks(x); ax.set_xticklabels([l for _, l in conds]); ax.set_ylabel("Catch rate (%)"); ax.set_ylim(0, 100)
ax.yaxis.grid(True, color=GRID, zorder=0); ax.legend(frameon=False, loc="upper left", ncol=2)
ax.set_title(f"Simulated catch rate on {n} recorded throws (pad radius 7.5 cm)", loc="left", color=INK)

ex = json.load(open(f"{D}/example_traj.json"))
ax2 = fig.add_subplot(gs[1, 0])
th = ex["t_hit"]
for tag, col in [("old", C_OLD), ("new", C_NEW)]:
    t = np.array(ex[tag]["traj"]); 
    ax2.plot(t[:, 0] - th, t[:, 2], color=col, lw=2, label=f"{tag} y")
    ax2.plot(t[:, 0] - th, t[:, 3], color=col, lw=2, ls="--", label=f"{tag} z")
hit = ex["old"]["hit"]
ax2.axhline(hit[1], color=INK2, lw=1, ls=":"); ax2.axhline(hit[2], color=INK2, lw=1, ls=":")
ax2.text(-0.68, hit[1] + 0.01, "ball y", color=INK2, fontsize=8); ax2.text(-0.68, hit[2] + 0.01, "ball z", color=INK2, fontsize=8)
ax2.axvline(0, color=INK2, lw=1); ax2.text(0.01, ax2.get_ylim()[1] * 0.97, "ball arrives", color=INK2, fontsize=8, va="top")
ax2.set_xlim(-0.7, 0.3); ax2.set_xlabel("time relative to ball arrival (s)"); ax2.set_ylabel("tool position (m)")
ax2.legend(frameon=False, ncol=2, fontsize=8, loc="lower right"); ax2.set_title("Example throw: tool y (solid), z (dashed)", loc="left", color=INK)
ax2.yaxis.grid(True, color=GRID)

ax3 = fig.add_subplot(gs[1, 1])
for tag, col in [("old", C_OLD), ("new", C_NEW)]:
    e = np.sort([r["err_yz"] for r in json.load(open(f"{D}/{tag}_oracle.json"))["results"]]) * 100
    ax3.step(e, np.arange(1, len(e) + 1) / len(e) * 100, color=col, lw=2, where="post", label=tag)
ax3.axvline(7.5, color=INK2, lw=1, ls=":"); ax3.text(7.8, 5, "pad radius", color=INK2, fontsize=8)
ax3.set_xlim(0, 40); ax3.set_ylim(0, 100); ax3.set_xlabel("miss distance at arrival (cm)"); ax3.set_ylabel("throws (%)")
ax3.set_title("Miss distance, cumulative (oracle goal)", loc="left", color=INK); ax3.legend(frameon=False, loc="lower right")
ax3.yaxis.grid(True, color=GRID); ax3.xaxis.grid(True, color=GRID)
fig.savefig(f"{D}/comparison.png", dpi=130, bbox_inches="tight")
print("saved", f"{D}/comparison.png")
