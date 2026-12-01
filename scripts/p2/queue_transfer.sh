#!/usr/bin/env bash
# Separate evaluator study (exploratory, never pooled with the locked-bank primary):
# 1) train EXIT1 (same architecture) on C3L@64 self-play records of the NN7 bank,
# 2) probe its tactical literacy, 3) rerun the key comparisons with EXIT1 as the
#    shared evaluator of every arm, on all 315 openings x 2 colours.
set -u
cd "$(dirname "$0")/../.."
PY=/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python
EX=results_p2/exit
MODEL=$EX/exit1.pt
if [ ! -f "$MODEL" ]; then
  nice -n 5 $PY scripts/p2/exit_train.py $EX/r1_selfplay_C3L64.jsonl $EX/r1b_selfplay_C3L64.jsonl \
      --out "$MODEL" --epochs 8 --threads 6 > $EX/train_exit1.log 2>&1 || { echo TRAIN_FAILED; exit 1; }
fi
tail -2 $EX/train_exit1.log
echo "$MODEL" > $EX/exit1_paths.txt
$PY scripts/p2/probe_models.py $EX/exit1_paths.txt results_p2/dev1/SH_64__vs__A1_64.jsonl > $EX/probe_exit1.jsonl 2>&1
cat $EX/probe_exit1.jsonl
OUT=results_p2/transfer
mkdir -p "$OUT"
run() { # x y
  local tag="${1//@/_}__vs__${2//@/_}"
  echo "=== $(date +%T) $tag"
  nice -n 3 $PY scripts/p2/p2bench.py --x "$1" --y "$2" --models "X1=$MODEL" --split all --workers 6 --block 8 --out "$OUT/$tag.jsonl" > "$OUT/$tag.log" 2>&1
  tail -1 "$OUT/$tag.log"
}
run SH@64 A1@64
run C3L@64 A1@64
run L@64 A1@64
run A1@32 A1@64
run C3L@32 A1@64
echo "=== $(date +%T) QUEUE_DONE"
run C3@1 A1@64
run C3L@16 A1@64
echo "=== $(date +%T) QUEUE2_DONE"
