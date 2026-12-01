#!/usr/bin/env bash
# P2 dev-split exploration queue (2026-12-01). Sequential, 8 workers, 3 NN7 models.
set -u
cd "$(dirname "$0")/../.."
PY=/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python
OUT=results_p2/dev1
mkdir -p "$OUT"
run() { # x y
  local tag="${1//@/_}__vs__${2//@/_}"
  echo "=== $(date +%T) $tag"
  $PY scripts/p2/p2bench.py --x "$1" --y "$2" --models 41,101,211 --split dev --workers 8 --block 6 --out "$OUT/$tag.jsonl" > "$OUT/$tag.log" 2>&1
  tail -1 "$OUT/$tag.log"
}
run SH@64 A1@64
run C3L@64 A1@64
run C@64 A1@64
run L@64 A1@64
run A1@32 A1@64
run PUCT@64 A1@64
run C3@64 A1@64
run CL@64 A1@64
echo "=== $(date +%T) QUEUE_DONE"
