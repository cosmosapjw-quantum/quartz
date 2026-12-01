#!/usr/bin/env bash
# "Latest Quartz" comparators: the theory anchors of scripts/controller_sweep.py
# (A3 GatedRefresh + root-only shaping, A4 = A3 + prior refresh) against A1,
# development split, main release build.  Waits for queue_ext2.
set -u
cd "$(dirname "$0")/../.."
while ! grep -q QUEUE_DONE .p2logs/queue_ext2.log 2>/dev/null; do sleep 15; done
PY=/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python
OUT=results_p2/ext
{ sha256sum target/release/mcts_demo; git rev-parse HEAD; } > "$OUT/BINARY_ext3.txt"
run() { # x y
  local tag="${1//@/_}__vs__${2//@/_}"
  echo "=== $(date +%T) $tag"
  nice -n 3 $PY scripts/p2/p2bench_ext.py --x "$1" --y "$2" --models 41,101,211 --split dev --workers 6 --block 6 --out "$OUT/$tag.jsonl" > "$OUT/$tag.log" 2>&1
  tail -1 "$OUT/$tag.log"
}
run A3@64 A1@64
run A4@64 A1@64
echo "=== $(date +%T) QUEUE_DONE"
