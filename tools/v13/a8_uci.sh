#!/usr/bin/env bash
# GUI entry point for QUARTZ A8.
set -eo pipefail
checkout="$(cd "$(dirname "$0")/../.." && pwd -P)"
source "$HOME/quantum/research/quartz_v13_dev_run_20261230/alpha06/env.sh"
set -u
cd "$checkout"
export PYTHONPATH="$checkout:$V5/py"
test "$#" -eq 0
bash "$V5/gpu.sh" tools.v13.a8_uci |
  sed -unE '/^(id |uciok$|readyok$|info string |bestmove )/p'
