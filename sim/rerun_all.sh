#!/usr/bin/env bash
# Re-run all comparison conditions (previous vs new) and redraw the figure.
# Usage: bash sim/rerun_all.sh /path/to/previous/src/mpc
set -e
O="/Users/donghunlee/Downloads/CatchMeIfYouCan/src"
if [ ! -f "$O/mpc/mpc_node.py" ]; then
  echo "give the previous version's src/mpc folder, e.g. bash sim/rerun_all.sh ../catch_old/src/mpc"; exit 1
fi
for spec in "oracle|--goal-source oracle" \
            "oracle_noise3cm|--goal-source oracle --oracle-noise 0.03" \
            "oracle_acc1|--goal-source oracle --joint-acc-large 1.0" \
            "oracle_lat80ms|--goal-source oracle --cmd-latency 0.08" \
            "node11|--goal-source node11"; do
  tag=${spec%%|*}; a=${spec#*|}
  echo "== kinematic: $tag"
  python3 sim/catch_sim.py --pkg "$O" --stamp now --only-predicted --out sim/results/old_$tag.json $a
  python3 sim/catch_sim.py --pkg src/mpc --only-predicted --out sim/results/new_$tag.json $a
done
for spec in "oracle|--goal-source oracle" \
            "oracle_noise3cm|--goal-source oracle --oracle-noise 0.03" \
            "node11|--goal-source node11"; do
  tag=${spec%%|*}; a=${spec#*|}
  echo "== mujoco: $tag"
  python3 sim/mujoco_catch.py --pkg "$O" --stamp now --batch --out sim/results/mj_old_$tag.json $a
  python3 sim/mujoco_catch.py --pkg src/mpc --batch --out sim/results/mj_new_$tag.json $a
done
python3 sim/plot_results.py