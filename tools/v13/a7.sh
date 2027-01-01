#!/usr/bin/env bash
# Hardened local launcher. Only "train" advances the numbered campaign.
set -eo pipefail
checkout="$(cd "$(dirname "$0")/../.." && pwd -P)"
source "$HOME/quantum/research/quartz_v13_dev_run_20261230/alpha06/env.sh"
set -u
cd "$checkout"
export PYTHONPATH="$checkout:$V5/py"
action=${1:-verify}
if (($#)); then shift; fi
case "$action" in
  train) exec bash tools/v13/a7_cycle.sh "$@" ;;
  eval) exec "$P" -m quartz.evaluation "$@" ;;
  human) exec "$P" -m quartz.evaluation --human "$@" ;;
  verify) exec "$P" -m tools.v13.a7_review "$@" ;;
  engine|clock)
    test "$#" -eq 0
    export QUARTZ_A7_WEIGHTS="$B2/alpha06-sessions/a7_engine01/round-00002/model.pt"
    export QUARTZ_A7_SHA256=bc7de80590a94de590e55b98d3972acf03597927c420d7ebd4ca4d2874488826
    unset QUARTZ_A7_BINARY QUARTZ_A7_BINARY_SHA256
    if [[ $action = clock ]]; then exec "$P" -m tools.v13.a7_clock --gpu; fi
    exec bash tools/v13/a7_uci.sh ;;
  *) echo "usage: $0 {verify|eval|human|engine|clock|train}" >&2; exit 2 ;;
esac
