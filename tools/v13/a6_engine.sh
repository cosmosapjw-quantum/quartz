#!/usr/bin/env bash
# Local workstation launcher. Keep scheduler diagnostics off the UCI channel.
set -eo pipefail
source "$HOME/quantum/research/quartz_v13_dev_run_20261230/alpha06/env.sh"
set -u
unset QUARTZ_UCI_ON_FD3
test "$#" -eq 0
bash "$V5/gpu.sh" tools.v13.a6_engine |
  sed -unE '/^(id |uciok$|readyok$|info string |bestmove )/p'
