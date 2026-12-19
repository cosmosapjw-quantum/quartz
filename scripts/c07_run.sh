set -eu
t=${PWD}_run
u=$PWD/../quartz_v110_release_20261215_run
export Q169_PREV=$t/restore168 Q173_PREV168=$t/restore168 Q173_RUN171=$u/assets/models Q173_RUN167=$u/staging/run167
q=$t/attempt-${1}/C07/raw
mkdir -p "$q"
export Q173_RUN=$q QUARTZ174_RUN=$q QUARTZ174_BIN=$t/bins/clean-v12
for model in 171 174; do
  tools/release/run_v12.sh "$q" gpu$model gpu bash -c 'exec ./venv/bin/python -B "$@" "$QUARTZ_TRIAL"' _ "$t/scripts/c07_virtual.py" "$u"/bins/*e02* "$t/bins/clean-v12" "$u"/assets/models/fit$model* "$u"/assets/observers
done
