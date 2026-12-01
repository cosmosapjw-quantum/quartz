#!/usr/bin/env bash
# Comparator arms on the development split: fixed-budget A1 shaping and the
# engine's existing halt-only metareasoning policies (KL-LUCB stop, KG stop),
# run through scripts/p2/p2bench_ext.py.  Waits for the transfer queue (runs alongside the M1 queue).
set -u
cd "$(dirname "$0")/../.."
while ! grep -q QUEUE2_DONE .p2logs/queue_transfer.log 2>/dev/null; do sleep 20; done
PY=/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python
OUT=results_p2/ext
mkdir -p "$OUT"
sha256sum target/release/mcts_demo scripts/p2/bin/* > "$OUT/BINARY.txt"; git rev-parse HEAD >> "$OUT/BINARY.txt"
run() { # x y
  local tag="${1//@/_}__vs__${2//@/_}"
  echo "=== $(date +%T) $tag"
  nice -n 3 $PY scripts/p2/p2bench_ext.py --x "$1" --y "$2" --models 41,101,211 --split dev --workers 6 --block 6 --out "$OUT/$tag.jsonl" > "$OUT/$tag.log" 2>&1
  tail -1 "$OUT/$tag.log"
}
run FIX@64 A1@64
run KLS@64 A1@64
run KGS@64 A1@64
echo "=== $(date +%T) QUEUE_DONE"
