#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
POLICY_PYTHON="${POLICY_PYTHON:-$PWD/.venv/bin/python}"
POLICY_CARGO="${POLICY_CARGO:-cargo}"
"$POLICY_CARGO" build -p oeh-cli --locked --features oeh-brain/tls
export OEH_TEST_KERNEL="$PWD/target/debug/oeh"
export PYTHONPATH="$PWD/python/oeh-policy:$PWD/python/oeh-sdk:$PWD/python/oeh-eval${PYTHONPATH:+:$PYTHONPATH}"
"$POLICY_PYTHON" -m pytest -q python/oeh-policy/tests
