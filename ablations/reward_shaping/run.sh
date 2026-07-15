#!/usr/bin/env bash
#
# USAGE:   ./run.sh [--episodes N] [extra train.py args...]
# WHAT IT DOES:
#   Ablation: trains shared-policy PPO with reward shaping DISABLED (sparse
#   team reward only, i.e. no credit until a soup is actually delivered) on
#   all 3 required layouts, to isolate the effect of the built-in
#   reward-shaping data structure against the primary run (ppo/train, which
#   trains with shaping enabled by default).
# OUTPUT:  results/ablations/reward_shaping/<layout>/...
# NOTES:   Requires the venv from get_env.sh to already exist.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"

EPISODES=2000

for LAYOUT in cramped_room coordination_ring counter_circuit_o_1order; do
    echo "=== Training sparse-reward PPO on ${LAYOUT} ==="
    PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/ppo/train/train.py" \
        --layout "${LAYOUT}" \
        --episodes "${EPISODES}" \
        --no-reward-shaping \
        --results-dir "${ROOT}/results/ablations/reward_shaping/${LAYOUT}" \
        "$@"
done

echo "Reward-shaping ablation done"
