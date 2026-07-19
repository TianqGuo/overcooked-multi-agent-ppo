#!/usr/bin/env bash
#
# USAGE:   ./run.sh [--output path/to.png]
# WHAT IT DOES:
#   Plots post-training performance (soups/episode) over >=100 consecutive
#   evaluation episodes for all 3 layouts (plus both the cold-start and
#   curriculum-trained counter_circuit_o_1order results) -- Requirements.md
#   Section 3's required post-training-performance graph.
# OUTPUT:  results/plots/eval_performance.png (unless --output given).
# NOTES:   Requires eval_log.csv to already exist under results/ppo/<layout>/eval/
#          and results/ablations/curriculum/counter_circuit_o_1order_eval/
#          (run ppo/train/eval.sh first if missing).
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
cd "${ROOT}"

PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/plots/eval_performance/plot_eval_performance.py" "$@"
