#!/usr/bin/env bash
# P2 dev-split queue 2 (2026-12-01): budget frontier given certificates, and
# the cheapest fixed comparators.  Waits for queue_dev1 to finish.
set -u
cd "$(dirname "$0")/../.."
while ! grep -q QUEUE_DONE .p2logs/queue_dev1.log 2>/dev/null; do sleep 20; done
PY=/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python
OUT=results_p2/dev2
mkdir -p "$OUT"
run() { # x y
  local tag="${1//@/_}__vs__${2//@/_}"
  echo "=== $(date +%T) $tag"
  $PY scripts/p2/p2bench.py --x "$1" --y "$2" --models 41,101,211 --split dev --workers 8 --block 6 --out "$OUT/$tag.jsonl" > "$OUT/$tag.log" 2>&1
  tail -1 "$OUT/$tag.log"
}
run C3L@32 A1@64
run C3L@16 A1@64
run C3@1 A1@64
run C3L@32 C3L@64
run A1@16 A1@64
echo "=== $(date +%T) QUEUE_DONE"
