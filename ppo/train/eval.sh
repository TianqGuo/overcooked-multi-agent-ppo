#!/usr/bin/env bash
#
# USAGE:   ./eval.sh --layout cramped_room --checkpoint /path/to/checkpoint_final.pt [--episodes 100]
# WHAT IT DOES:
#   Runs a trained PPO checkpoint for >=100 consecutive episodes on one
#   layout and logs per-episode soup counts + built-in event metrics, for
#   the required post-training performance graph and the extra metric graphs.
# OUTPUT:  results/ppo/<layout>/eval/eval_log.csv (unless --results-dir given).
# NOTES:   Requires the venv from get_env.sh to already exist.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
cd "${ROOT}"

PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/ppo/train/eval.py" "$@"

echo "Eval done"
