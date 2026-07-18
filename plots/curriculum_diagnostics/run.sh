#!/usr/bin/env bash
#
# USAGE:   ./run.sh [--output path/to.png]
# WHAT IT DOES:
#   Plots per-update soups/policy_loss/value_loss/entropy for the
#   plateau-confirmation extensions of the counter_circuit_o_1order
#   curriculum chain (cumulative episodes 11000-19000), parsed from their
#   console logs.
# OUTPUT:  results/plots/curriculum_diagnostics.png (unless --output given).
# NOTES:   Requires curriculum_extended{2,3,4,5,6}_log.txt at the project
#          root. Earlier chain segments have no saved console log -- see the
#          script docstring and README.md for why.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
cd "${ROOT}"

PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/plots/curriculum_diagnostics/plot_curriculum_diagnostics.py" "$@"
