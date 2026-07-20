#!/usr/bin/env bash
#
# USAGE:   ./run.sh [--window N] [--output path/to.png]
# WHAT IT DOES:
#   Plots shaped-reward (primary) vs. sparse-only-reward (ablation) training
#   curves side by side for all 3 layouts.
# OUTPUT:  results/plots/reward_shaping_comparison.png (unless --output given).
# NOTES:   Requires results/ppo/<layout>/shared/training_log.csv and
#          results/ablations/reward_shaping/<layout>/training_log.csv to
#          already exist.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
cd "${ROOT}"

PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/plots/reward_shaping_comparison/plot_reward_shaping_comparison.py" "$@"
