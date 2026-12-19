#!/usr/bin/env bash
# Run from S. Parameters: unit, model prefix, comparison binary, probe binary, optional --blocks
set -euo pipefail
t=${PWD}_run
u=$PWD/../quartz_v110_release_20261215_run
test ! -e "$u/tmp/quiet_gate.lock" || exit 75
export Q169_PREV=$u/staging/prev168 Q173_PREV168=$u/staging/prev168 Q173_RUN167=$u/staging/run167 Q173_RUN171=$u/assets/models
py=../quartz_v110_release_20261215/venv/bin/python
n=$t/attempt-1/C05/raw
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
tools/release/run_v12.sh "$n" "$1" gpu bash -c 'exec "$1" -B -m tools.release.gpu_ab_v12 "$QUARTZ_TRIAL/trace.jsonl" "${@:2}"' _ "$py" "$u"/bins/*e02* "$3" "$4" "$u"/assets/models/fit"$2"* "$u"/assets/observers "${@:5}"
