#!/usr/bin/env bash
# Unified QUARTZ A8 launcher.
set -eo pipefail
checkout="$(cd "$(dirname "$0")/../.." && pwd -P)"
source "$HOME/quantum/research/quartz_v13_dev_run_20261230/alpha06/env.sh"
set -u
cd "$checkout"
export PYTHONPATH="$checkout:$V5/py"
action=${1:-verify}
if (($#)); then shift; fi
case "$action" in
  train) exec bash tools/v13/a8_cycle.sh "$@" ;;
  eval) exec "$P" -m quartz.evaluation "$@" ;;
  stockfish) exec "$P" -m quartz.evaluation --stockfish "$@" ;;
  human) exec "$P" -m quartz.evaluation --human "$@" ;;
  sf-elo)
    export A8_SF_ARGS="$(printf '%q ' "$@")"
    exec bash "$V5/gpu.sh" tools.v13.a8_sf_eval ;;
  verify) exec "$P" -m tools.v13.a8_review "$@" ;;
  engine|clock)
    test "$#" -eq 0
    export QUARTZ_A8_WEIGHTS="$B2/alpha06-sessions/a8_engine01/round-00002/model.pt"
    export QUARTZ_A8_SHA256=f965ab76b89addeb1be3195062d3982b91c2a5ee958b4f8522e2e87d6a1e0254
    unset QUARTZ_A8_BINARY QUARTZ_A8_BINARY_SHA256
    if [[ $action = clock ]]; then exec "$P" -m tools.v13.a7_clock --gpu --launcher "$checkout/tools/v13/a8_uci.sh"; fi
    exec bash tools/v13/a8_uci.sh ;;
  *) echo "usage: $0 {verify|eval|stockfish|human|sf-elo|engine|clock|train}" >&2; exit 2 ;;
esac
