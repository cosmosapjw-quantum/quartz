#!/usr/bin/env bash
# Train students lane by lane on the GPU as soon as a lane's pair-teacher receipt exists.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python
DATA=/home/cosmosapjw/quantum/research/quartz_origin159_compact_search_run_20261207/learning159
LANES="gomoku7 tictactoe hex5 gravity_connect4 go5_cn go9_cn go9_jp go9_kr gomoku9 chess chess960 go13_cn go13_jp go13_kr gomoku15_caro gomoku15_free gomoku15_omok gomoku15_renju gomoku15_std rapfi15 go19_cn go19_jp go19_kr"
for lane in $LANES; do
  while [ ! -f "$DATA/data/$lane/MTEACH159.json" ]; do sleep 20; done
  if [ -f "$DATA/models/$lane/TRAIN159.json" ]; then continue; fi
  "$PY" -B "$HERE/train159.py" --lane "$lane" || { echo "TRAIN_FAILED $lane"; exit 1; }
done
echo TRAIN_ALL_DONE
