#!/usr/bin/env bash
# Train the 4,096-row students lane by lane on the GPU as soon as a lane's gen2 receipt exists.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python
DATA=/home/cosmosapjw/quantum/research/quartz_origin160_complete_cost_run_20261207/learning160
LANES="go5_cn go9_cn go9_jp go9_kr go13_cn go13_jp go13_kr gomoku7 gomoku9 tictactoe hex5 gravity_connect4 gomoku15_caro gomoku15_free gomoku15_omok gomoku15_renju gomoku15_std rapfi15 chess chess960 go19_cn go19_jp go19_kr"
for lane in $LANES; do
  while [ ! -f "$DATA/data/$lane/GEN160.json" ]; do sleep 20; done
  if [ -f "$DATA/models/$lane/rows4096/TRAIN160.json" ]; then continue; fi
  "$PY" -B "$HERE/train160.py" sweep --rows 4096 --lane "$lane" || { echo "TRAIN_FAILED $lane"; exit 1; }
done
echo TRAIN_ALL_DONE
