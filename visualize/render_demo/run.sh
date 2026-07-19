#!/usr/bin/env bash
#
# USAGE:   ./run.sh --layout cramped_room --checkpoint /path/to/checkpoint_final.pt [--gif-duration-ms 250]
# WHAT IT DOES:
#   Renders a trained PPO checkpoint playing one episode of the given
#   Overcooked layout into PNG frames + an animated GIF, using the same
#   NNPolicy/AgentEvaluator/StateVisualizer pipeline as
#   p3_fall_2023/OvercookedStudentNotebook.ipynb (cells 4-5), for
#   Requirements.md 4.3's video "demo recording of your agent in action".
# OUTPUT:  results/visualize/<layout>/frames/*.png and
#          results/visualize/<layout>/demo.gif (unless --results-dir given).
# NOTES:   Pure inference on an existing checkpoint -- no training/
#          retraining involved. Requires the venv from get_env.sh to
#          already exist.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
cd "${ROOT}"

PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/visualize/render_demo/render_demo.py" "$@"
