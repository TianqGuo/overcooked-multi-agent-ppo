#!/usr/bin/env bash
#
# USAGE:   ./run.sh [--episodes N] [extra train.py args...]
# WHAT IT DOES:
#   Ablation: trains shared-policy PPO on cramped_room from scratch, then
#   curriculum-initializes (warm-starts) coordination_ring and
#   counter_circuit_o_1order from that checkpoint instead of a fresh random
#   init, to see whether skills learned on the easy layout transfer. Every
#   stage is still trained purely via RL from environment interaction, so
#   this stays within Requirements.md 2.7's prohibited-strategies rule
#   ("curriculum learning is still permitted, provided that every stage of
#   the curriculum is itself learned through RL").
# OUTPUT:  results/ablations/curriculum/<layout>/...
# NOTES:   Stage 2 layouts must finish stage 1 first -- this script runs the
#          3 layouts sequentially, not in parallel. Requires the venv from
#          get_env.sh to already exist.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
PY="${ROOT}/.venv/bin/python"
TRAIN="${ROOT}/ppo/train/train.py"
RESULTS="${ROOT}/results/ablations/curriculum"

EPISODES=2000

echo "=== Stage 1: cramped_room from scratch ==="
PYTHONPATH="${ROOT}" "${PY}" "${TRAIN}" \
    --layout cramped_room \
    --episodes "${EPISODES}" \
    --results-dir "${RESULTS}/cramped_room" \
    "$@"

BASE_CKPT="${RESULTS}/cramped_room/checkpoint_final.pt"

for LAYOUT in coordination_ring counter_circuit_o_1order; do
    echo "=== Stage 2: ${LAYOUT}, warm-started from cramped_room ==="
    PYTHONPATH="${ROOT}" "${PY}" "${TRAIN}" \
        --layout "${LAYOUT}" \
        --episodes "${EPISODES}" \
        --curriculum-init "${BASE_CKPT}" \
        --results-dir "${RESULTS}/${LAYOUT}" \
        "$@"
done

echo "Curriculum ablation done"
