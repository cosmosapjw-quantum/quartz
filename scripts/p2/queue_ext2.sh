#!/usr/bin/env bash
# Re-run of the pre-existing halt-only policies, sized for the 64-visit cap.
# First attempt (queue_ext.sh): KLS ran with min_total=200 (policy budget
# u32::MAX under halt_mode=fixed), so it never halted; KGS stalled because the
# servers blocked on an undrained stderr pipe.  Fixes: QUARTZ_KL_MIN_TOTAL
# override (commit fda4adf3, build target_ext), P2_POLICY_MIN_TOTAL from
# p2bench_ext.py, wrapper stderr to results_p2/ext/server_stderr_<policy>.log.
# Both arms of each comparison run on the target_ext build.
set -u
cd "$(dirname "$0")/../.."
while ! grep -q "Finished" .p2logs/build_ext.log 2>/dev/null; do sleep 10; done
export P2_RUST_BINARY=$PWD/target_ext/release/mcts_demo
PY=/home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python
OUT=results_p2/ext
{ sha256sum "$P2_RUST_BINARY" scripts/p2/bin/*; git rev-parse HEAD; } > "$OUT/BINARY_ext2.txt"
run() { # x y
  local tag="${1//@/_}__vs__${2//@/_}"
  echo "=== $(date +%T) $tag"
  nice -n 3 $PY scripts/p2/p2bench_ext.py --x "$1" --y "$2" --models 41,101,211 --split dev --workers 6 --block 6 --out "$OUT/$tag.jsonl" > "$OUT/$tag.log" 2>&1
  tail -1 "$OUT/$tag.log"
}
run KLS@64 A1@64
run KGS@64 A1@64
echo "=== $(date +%T) QUEUE_DONE"
