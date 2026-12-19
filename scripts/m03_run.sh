#!/usr/bin/env bash
set -euo pipefail
t=${PWD}_run
u=$PWD/../quartz_v110_release_20261215_run
test ! -e "$u/tmp/quiet_gate.lock" || exit 75
export Q169_PREV=$u/staging/prev168 Q173_PREV168=$u/staging/prev168 Q173_RUN167=$u/staging/run167 Q173_RUN171=$u/assets/models
tools/release/run_v12.sh "$t/attempt-1/M03/raw" "$1" gpu bash -c 'exec "$1" -B "${@:2}" "$QUARTZ_TRIAL/requests.jsonl"' _ ../quartz_v110_release_20261215/venv/bin/python "$t/scripts/m03_consumer.py" "$t/bins/ledger-v12" "$t/bins/tt-v12" "$u"/assets/models/fit"$2"* "$u/assets/observers" "$t/attempt-1/M01"
