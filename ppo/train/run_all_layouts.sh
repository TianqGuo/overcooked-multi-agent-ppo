#!/usr/bin/env bash
#
# USAGE:   ./run_all_layouts.sh [extra train.sh args...]
#          Override per-layout episode counts via env vars, e.g.:
#          EPISODES_CRAMPED=100 EPISODES_COORDINATION=100 EPISODES_COUNTER=100 ./run_all_layouts.sh
# WHAT IT DOES:
#   Runs the primary self-play PPO (shared policy) training approach
#   sequentially on all 3 required layouts (Requirements.md 2.1). Every
#   layout uses the same fixed hyperparameters -- only --episodes is allowed
#   to vary per layout, per the "single algorithm, single hyperparameter set"
#   constraint.
# OUTPUT:  results/ppo/<layout>/shared/{checkpoint_final.pt,training_log.csv,config.json}
#          for cramped_room, coordination_ring, counter_circuit_o_1order.
# NOTES:   Layouts run sequentially (not in parallel) to avoid CPU contention
#          on a single machine -- expect this to take a long time; consider
#          running it under nohup/tmux/screen. Requires the venv from
#          get_env.sh to already exist. Any extra args are forwarded to
#          train.sh for every layout (e.g. --seed 1).
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"

EPISODES_CRAMPED="${EPISODES_CRAMPED:-5000}"
EPISODES_COORDINATION="${EPISODES_COORDINATION:-8000}"
EPISODES_COUNTER="${EPISODES_COUNTER:-10000}"

echo "=== cramped_room: ${EPISODES_CRAMPED} episodes ==="
"${ROOT}/ppo/train/train.sh" --layout cramped_room --episodes "${EPISODES_CRAMPED}" "$@"

echo "=== coordination_ring: ${EPISODES_COORDINATION} episodes ==="
"${ROOT}/ppo/train/train.sh" --layout coordination_ring --episodes "${EPISODES_COORDINATION}" "$@"

echo "=== counter_circuit_o_1order: ${EPISODES_COUNTER} episodes ==="
"${ROOT}/ppo/train/train.sh" --layout counter_circuit_o_1order --episodes "${EPISODES_COUNTER}" "$@"

echo "All 3 layouts trained (primary shared-policy approach)."
