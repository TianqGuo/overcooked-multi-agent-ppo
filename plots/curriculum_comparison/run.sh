#!/usr/bin/env bash
#
# USAGE:   ./run.sh [--window N] [--output path/to.png]
# WHAT IT DOES:
#   Plots cold-start vs curriculum-warm-start training curves for
#   counter_circuit_o_1order, marking the episode of first successful soup
#   delivery under curriculum warm start.
# OUTPUT:  results/plots/curriculum_comparison.png (unless --output given).
# NOTES:   Requires results/ppo/counter_circuit_o_1order/shared/training_log.csv
#          and results/ablations/curriculum/counter_circuit_o_1order/training_log.csv
#          to already exist.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
cd "${ROOT}"

PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/plots/curriculum_comparison/plot_curriculum_comparison.py" "$@"
