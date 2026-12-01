#!/usr/bin/env bash
# Pre-registered held-out confirmatory test (docs/.../PREREG_HELDOUT.json):
# EXIT1 evaluator, 300 held-out 4-ply openings x 2 colours, M1 build for every
# arm of every comparison.  Primary first, then the descriptive secondaries.
set -u
cd "$(dirname "$0")/../.."
export P2_RUST_BINARY=$PWD/target_m1/release/mcts_demo
PY=/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python
OUT=results_p2/heldout
OF=$OUT/heldout_openings.json
EV=$PWD/results_p2/exit/exit1.pt
mkdir -p "$OUT"
{ sha256sum "$P2_RUST_BINARY" "$OF" "$EV"; git rev-parse HEAD; date '+%FT%T%z'; } > "$OUT/HEAD.txt"
run() { # x y
  local tag="${1//@/_}__vs__${2//@/_}"
  [ -e "$OUT/$tag.jsonl" ] && { echo "refusing to append to existing $OUT/$tag.jsonl"; exit 1; }
  echo "=== $(date +%T) $tag"
  nice -n 3 $PY scripts/p2/p2bench.py --x "$1" --y "$2" --models X1=$EV --openings-file "$OF" \
    --workers 6 --block 6 --out "$OUT/$tag.jsonl" > "$OUT/$tag.log" 2>&1
  tail -1 "$OUT/$tag.log"
}
run C3LI@64 A1@64
run C3L@64 A1@64
run A1@32 A1@64
run A1@64 A1@64
run I@64 A1@64
echo "=== $(date +%T) QUEUE_DONE"
