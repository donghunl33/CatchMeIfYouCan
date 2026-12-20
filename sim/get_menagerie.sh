#!/usr/bin/env bash
# Fetch the Kinova Gen3 meshes from google-deepmind/mujoco_menagerie (sparse checkout).
# Usage: bash sim/get_menagerie.sh [target_dir]   (default: sim/mujoco_menagerie)
set -e
DIR="${1:-$(dirname "$0")/mujoco_menagerie}"
if [ -f "$DIR/kinova_gen3/assets/base_link.stl" ]; then echo "already there: $DIR"; exit 0; fi
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git "$DIR"
git -C "$DIR" sparse-checkout set kinova_gen3
echo "done: $DIR  (export MENAGERIE_DIR=$DIR, or keep it at sim/mujoco_menagerie)"
