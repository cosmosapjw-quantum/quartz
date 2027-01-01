#!/usr/bin/env bash
# Local workstation launcher. Keep scheduler diagnostics off the UCI channel.
set -eo pipefail
source "$HOME/quantum/research/quartz_v13_dev_run_20261230/alpha06/env.sh"
set -u
unset QUARTZ_UCI_ON_FD3
case "${1-G1}" in
  G1) unset QUARTZ_A6_WEIGHTS QUARTZ_A6_SHA256 ;;
  M)
    export QUARTZ_A6_WEIGHTS="$V6/mix/M.pt"
    QUARTZ_A6_SHA256=$("$P" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["arms"]["M"]["sha"])' "$D6/FIT.json")
    export QUARTZ_A6_SHA256
    ;;
  *) echo "Usage: $0 [G1|M]" >&2; exit 2 ;;
esac
test "$#" -le 1
bash "$V5/gpu.sh" tools.v13.a6_uci |
  sed -unE '/^(id |uciok$|readyok$|info string |bestmove )/p'
