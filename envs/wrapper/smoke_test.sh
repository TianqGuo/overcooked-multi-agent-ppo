#!/usr/bin/env bash
#
# USAGE:   ./smoke_test.sh
# WHAT IT DOES:
#   Sanity-checks the shared Overcooked env wrapper (envs/wrapper/overcooked_env.py):
#   builds all 3 required layouts, steps them with random actions, and verifies
#   the agent_idx shaped-reward realignment logic from Section 2.5.
# OUTPUT:  Prints per-layout pass/fail info to stdout. Exits non-zero on failure.
# NOTES:   Requires the venv from get_env.sh to already exist.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"

echo "Running env wrapper smoke test..."
PYTHONPATH="${ROOT}" "${ROOT}/.venv/bin/python" "${ROOT}/envs/wrapper/smoke_test.py" "$@"

echo "Smoke test passed."
