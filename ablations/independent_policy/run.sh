#!/usr/bin/env bash
#
# USAGE:   ./run.sh [--episodes N] [extra train.py args...]
# WHAT IT DOES:
#   Ablation: trains independent (non-shared) PPO policies -- one network per
#   seat, each updated only on its own seat's experience -- on all 3 required
#   layouts, to isolate the effect of parameter sharing/self-play against the
#   primary shared-policy approach (see ppo/train). All other hyperparameters
#   match ppo/train/train.py's defaults, to isolate policy sharing as the
#   only variable changed from the primary approach.
# OUTPUT:  results/ablations/independent_policy/<layout>/...
# NOTES:   Requires the venv from get_env.sh to already exist.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"

EPISODES=2000

for LAYOUT in cramped_room coordination_ring counter_circuit_o_1order; do
    echo "=== Training independent-policy PPO on ${LAYOUT} ==="
    PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/ppo/train/train.py" \
        --layout "${LAYOUT}" \
        --episodes "${EPISODES}" \
        --policy-mode independent \
        --results-dir "${ROOT}/results/ablations/independent_policy/${LAYOUT}" \
        "$@"
done

echo "Independent-policy ablation done"
