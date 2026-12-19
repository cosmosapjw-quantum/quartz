set -eu
t=${PWD}_run
u=$PWD/../quartz_v110_release_20261215_run
q=$t/attempt-5/C08/gates
test ! -e "$u/tmp/quiet_gate.lock"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export QUARTZ174_BIN=$t/bins/clean-v12 QUARTZ174_RUN=$q Q173_RUN=$q Q169_PREV=$t/restore168 Q173_PREV168=$t/restore168 Q173_RUN171=$u/assets/models Q173_RUN167=$u/staging/run167 PYTHONDONTWRITEBYTECODE=1
ctxc cycle gpu-status
tools/release/run_v12.sh "$q" compat gpu ./venv/bin/python -B "$t/scripts/c08_search_gate.py" "$u"/assets/models/fit171*
