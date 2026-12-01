#!/usr/bin/env bash
# Mutation M1 (decided-leaf certificates inside the tree), development split only.
# Uses the side-by-side build target_m1 for BOTH arms of every comparison.
set -u
cd "$(dirname "$0")/../.."
while ! grep -q "Finished" .p2logs/build_m1.log 2>/dev/null; do sleep 15; done
while ! grep -q QUEUE_DONE .p2logs/queue_confirm.log 2>/dev/null; do sleep 20; done
export P2_RUST_BINARY=$PWD/target_m1/release/mcts_demo
PY=/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python
OUT=results_p2/m1
mkdir -p "$OUT"
sha256sum "$P2_RUST_BINARY" > "$OUT/BINARY.txt"; git rev-parse HEAD >> "$OUT/BINARY.txt"
run() { # x y
  local tag="${1//@/_}__vs__${2//@/_}"
  echo "=== $(date +%T) $tag"
  nice -n 3 $PY scripts/p2/p2bench.py --x "$1" --y "$2" --models 41,101,211 --split dev --workers 6 --block 6 --out "$OUT/$tag.jsonl" > "$OUT/$tag.log" 2>&1
  tail -1 "$OUT/$tag.log"
}
run A1@64 A1@64
run I@64 A1@64
run C3LI@64 A1@64
run C3LI@64 C3L@64
run C3LI@32 A1@64
echo "=== $(date +%T) QUEUE_DONE"
# Exploratory addition (2026-12-01 22:16): M1 with the EXIT1 evaluator, transfer design.
echo "=== $(date +%T) transfer C3LI_64__vs__A1_64 (EXIT1, M1 build)"
nice -n 3 $PY scripts/p2/p2bench.py --x C3LI@64 --y A1@64 --models X1=$PWD/results_p2/exit/exit1.pt --split all --workers 6 --block 8 --out results_p2/transfer/C3LI_64__vs__A1_64.jsonl > results_p2/transfer/C3LI_64__vs__A1_64.log 2>&1
tail -1 results_p2/transfer/C3LI_64__vs__A1_64.log
echo "=== $(date +%T) QUEUE2_DONE"
