#!/usr/bin/env bash
#
# USAGE:   ./run.sh [--window N] [--output path/to.png]
# WHAT IT DOES:
#   Plots shared-policy (primary) vs. independent-policy (ablation) training
#   curves side by side for all 3 layouts.
# OUTPUT:  results/plots/independent_policy_comparison.png (unless --output given).
# NOTES:   Requires results/ppo/<layout>/shared/training_log.csv and
#          results/ablations/independent_policy/<layout>/training_log.csv to
#          already exist.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
cd "${ROOT}"

PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/plots/independent_policy_comparison/plot_independent_policy_comparison.py" "$@"
