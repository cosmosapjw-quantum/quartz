#!/usr/bin/env bash
# P2 confirmatory queue (plan frozen in docs/research/quartz_p2_native_20261201/PREREG.json,
# commit 2505be2b, pushed 2026-12-01 21:15 KST before any confirm-split game).
set -u
cd "$(dirname "$0")/../.."
while ! grep -q QUEUE_DONE .p2logs/queue_dev2.log 2>/dev/null; do sleep 20; done
PY=/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python
OUT=results_p2/confirm
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/HEAD.txt"
sha256sum target/release/mcts_demo >> "$OUT/HEAD.txt"
run() { # x y
  local tag="${1//@/_}__vs__${2//@/_}"
  echo "=== $(date +%T) $tag"
  $PY scripts/p2/p2bench.py --x "$1" --y "$2" --models 41,101,211 --split confirm --workers 8 --block 7 --out "$OUT/$tag.jsonl" > "$OUT/$tag.log" 2>&1
  tail -1 "$OUT/$tag.log"
}
run C3L@64 A1@64
run SH@64 A1@64
run A1@32 A1@64
run C3L@32 A1@64
echo "=== $(date +%T) QUEUE_DONE"
