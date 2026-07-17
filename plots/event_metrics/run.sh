#!/usr/bin/env bash
#
# USAGE:   ./run.sh [--window N] [--output path/to.png]
# WHAT IT DOES:
#   Plots rolling-mean per-episode event counts (soup/dish/onion pickups,
#   drops, deliveries) for all 3 required layouts, one subplot per layout.
# OUTPUT:  results/plots/event_metrics.png (unless --output given).
# NOTES:   Requires the venv from get_env.sh and completed training runs
#          under results/ppo/<layout>/shared/training_log.csv.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
cd "${ROOT}"

PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/plots/event_metrics/plot_event_metrics.py" "$@"
