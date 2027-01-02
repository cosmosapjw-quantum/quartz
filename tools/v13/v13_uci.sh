#!/usr/bin/env bash
# Production UCI entry point for QUARTZ v1.3.0 (supports Chess960, Move Overhead, CPU fallback).
set -eo pipefail
checkout="$(cd "$(dirname "$0")/../.." && pwd -P)"
if [[ -f "$HOME/quantum/research/quartz_v13_dev_run_20261230/alpha06/env.sh" ]]; then
  source "$HOME/quantum/research/quartz_v13_dev_run_20261230/alpha06/env.sh"
fi
set -u
cd "$checkout"
export PYTHONPATH="$checkout:${V5:-/nonexistent}/py"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
PY="${P:-$checkout/venv/bin/python}"
exec "$PY" -m quartz.uci "$@"
