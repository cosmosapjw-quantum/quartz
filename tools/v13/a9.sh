#!/usr/bin/env bash
# Unified QUARTZ A9 launcher.
set -eo pipefail
checkout="$(cd "$(dirname "$0")/../.." && pwd -P)"
source "$HOME/quantum/research/quartz_v13_dev_run_20261230/alpha06/env.sh"
set -u
cd "$checkout"
export PYTHONPATH="$checkout:$V5/py"
action=${1:-verify}
if (($#)); then shift; fi
case "$action" in
  train) exec bash tools/v13/a9_cycle.sh "$@" ;;
  eval) exec "$P" -m quartz.evaluation "$@" ;;
  stockfish) exec "$P" -m quartz.evaluation --stockfish "$@" ;;
  human) exec "$P" -m quartz.evaluation --human "$@" ;;
  verify) exec "$P" -m tools.v13.a9_review "$@" ;;
  engine|clock)
    if [[ $action = clock ]]; then
      exec "$P" -m tools.v13.a7_clock --gpu --launcher "$checkout/tools/v13/a9_uci.sh" "$@"
    fi
    test "$#" -eq 0
    exec bash tools/v13/a9_uci.sh ;;
  *) echo "usage: $0 {verify|eval|stockfish|human|engine|clock|train}" >&2; exit 2 ;;
esac
