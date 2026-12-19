set -eu
t=${PWD}_run
u=$PWD/../quartz_v110_release_20261215_run
q=$t/attempt-$1/C07/raw
export QUARTZ174_BIN=$t/bins/clean-v12 QUARTZ174_RUN=$q Q173_RUN=$q Q169_PREV=$t/restore168 Q173_PREV168=$t/restore168 Q173_RUN171=$u/assets/models Q173_RUN167=$u/staging/run167 PYTHONDONTWRITEBYTECODE=1
if [[ $2 = cpu ]];then
  CUDA_VISIBLE_DEVICES="" tools/release/run_v12.sh "$q" live cpu ./venv/bin/python -B "$t/scripts/c07_live.py" live
else
  for model in 171 174; do
    tools/release/run_v12.sh "$q" wire$model gpu ./venv/bin/python -B "$t/scripts/c07_live.py" wire "$u"/assets/models/fit$model*
  done
fi
