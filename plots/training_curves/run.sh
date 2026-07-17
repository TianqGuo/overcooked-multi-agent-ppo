#!/usr/bin/env bash
#
# USAGE:   ./run.sh [--window N] [--output path/to.png]
# WHAT IT DOES:
#   Plots rolling-mean soups/episode across training for all 3 required
#   layouts, from their primary (cold-start, shared-policy) training logs.
# OUTPUT:  results/plots/training_curves.png (unless --output given).
# NOTES:   Requires the venv from get_env.sh and completed training runs
#          under results/ppo/<layout>/shared/training_log.csv.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
cd "${ROOT}"

PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/plots/training_curves/plot_training_curves.py" "$@"
