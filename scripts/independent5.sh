set -eu
t=${PWD}_run
u=$PWD/../quartz_v110_release_20261215_run
q=$t/attempt-$1/C08/confirm/raw
unit=$2 model=$3
shift 3
test ! -e "$u/tmp/quiet_gate.lock"
export QUARTZ174_BIN=$t/bins/clean-v12 QUARTZ174_RUN=$q Q173_RUN=$q Q169_PREV=$t/restore168 Q173_PREV168=$t/restore168 Q173_RUN171=$u/assets/models Q173_RUN167=$u/staging/run167 PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
tools/release/run_v12.sh "$q" "$unit" gpu ./venv/bin/python -B "$t/scripts/independent5.py" "$u"/bins/*e02* "$t/bins/clean-v12" "$u"/assets/models/fit$model* "$u"/assets/observers "$@"
