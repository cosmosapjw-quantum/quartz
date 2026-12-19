t=${PWD}_run
u=$PWD/../quartz_v110_release_20261215_run
root=$t/attempt-5/G02
export QUARTZ174_BIN=$t/bins/clean-v12 QUARTZ174_RUN=$root Q173_RUN=$root Q169_PREV=$t/restore168 Q173_PREV168=$t/restore168 Q173_RUN171=$u/assets/models Q173_RUN167=$u/staging/run167 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
encoder=$(head -1 "$t/tmp/encoderlog")/build/debug/mcts_demo
test -x "$encoder"
