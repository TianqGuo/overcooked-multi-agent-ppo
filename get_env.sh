#!/usr/bin/env bash
#
# USAGE:   ./get_env.sh
# WHAT IT DOES:
#   Creates a Python 3.8 virtual environment (via uv) for Project 3 and installs:
#     - the pinned packages in requirements.txt
#     - torch (CPU wheel on machines without an NVIDIA GPU, default wheel otherwise)
#     - overcooked_ai, pinned to the commit used by the course notebook
# OUTPUT:  .venv/ in the project root, ready to run any ppo/ or ablations/ script.
# NOTES:
#   - Overcooked AI is officially supported on Python 3.8 (see Requirements.md 2.4),
#     so we pin the venv to 3.8 explicitly rather than using whatever python3 is on PATH.
#   - Safe to re-run; uv pip install is idempotent.
set -e
cd "$(dirname "$0")"
ROOT="$(pwd)"
OVERCOOKED_AI_COMMIT="0a6ab67"

echo "Ensuring Python 3.8 is available via uv..."
uv python install 3.8

if [ ! -d "${ROOT}/.venv" ]; then
    echo "Creating venv at ${ROOT}/.venv (Python 3.8)..."
    uv venv --python 3.8 "${ROOT}/.venv"
else
    echo "Reusing existing venv at ${ROOT}/.venv"
fi

echo "Installing pinned requirements..."
uv pip install --python "${ROOT}/.venv" -r "${ROOT}/requirements.txt"

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA GPU detected, installing default torch build..."
    uv pip install --python "${ROOT}/.venv" torch
else
    echo "No NVIDIA GPU detected, installing CPU-only torch build..."
    uv pip install --python "${ROOT}/.venv" torch --index-url https://download.pytorch.org/whl/cpu
fi

echo "Installing overcooked_ai @ ${OVERCOOKED_AI_COMMIT}..."
uv pip install --python "${ROOT}/.venv" "git+https://github.com/HumanCompatibleAI/overcooked_ai.git@${OVERCOOKED_AI_COMMIT}"

echo "Environment ready: ${ROOT}/.venv"
