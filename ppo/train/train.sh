#!/usr/bin/env bash
#
# USAGE:   ./train.sh --layout cramped_room --episodes 2000 [extra train.py args...]
# WHAT IT DOES:
#   Trains a self-play (or, with --policy-mode independent, independent-
#   policy) PPO agent on one Overcooked layout using the fixed hyperparameter
#   set required by Requirements.md 2.1.
# OUTPUT:  results/ppo/<layout>/<policy_mode>[_sparse]/ -- checkpoints,
#          training_log.csv, config.json (see train.py for exact contents).
# NOTES:   Requires the venv from get_env.sh to already exist.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
cd "${ROOT}"

PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/ppo/train/train.py" "$@"

echo "Training done"
