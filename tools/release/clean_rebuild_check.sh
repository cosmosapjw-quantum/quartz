#!/usr/bin/env bash
# G_PROD_03 check: two independent clean builds of `git archive COMMIT`, extracted into two
# directories of different path length, must give the same mcts_demo; the binary must carry no
# absolute build-host path and no target-cpu=native flag; observer dispatch is benchmarked.
#
#   tools/release/clean_rebuild_check.sh COMMIT WORKDIR [EXPECTED_SHA256]
# WORKDIR receives a/ and bb/ build trees, report.json and mcts_demo (copy of build A).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd -P)"
COMMIT="$(git -C "$REPO" rev-parse "${1:?commit}")"
WORK="${2:?workdir}"
EXPECT="${3:-}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd -P)"
FREE0=$(df -B1 --output=avail "$WORK" | tail -1)
declare -A SHA WALL
for tag in a bb; do
  dir="$WORK/$tag/$( [[ $tag == a ]] && echo src || echo source_tree_b )"
  rm -rf "$WORK/$tag"; mkdir -p "$dir"
  git -C "$REPO" archive --format=tar "$COMMIT" | tar -x -C "$dir"
  if grep -rqs "target-cpu=native" "$dir/Cargo.toml" "$dir/.cargo" ; then echo "target-cpu=native found" >&2; exit 1; fi
  t0=$(date +%s.%N)
  ( cd "$dir" && env -u CARGO_TARGET_DIR -u RUSTUP_TOOLCHAIN -u RUSTFLAGS tools/release/build_release.sh >"$WORK/$tag.build.log" 2>&1 )
  WALL[$tag]=$(echo "$(date +%s.%N) - $t0" | bc)
  SHA[$tag]=$(sha256sum "$dir/target/release/mcts_demo" | cut -d" " -f1)
done
BIN_A="$WORK/a/src/target/release/mcts_demo"
cp "$BIN_A" "$WORK/mcts_demo"
HOSTPATHS=$(strings "$BIN_A" | grep -cE "$HOME|$WORK|/home/|/root/" || true)
RUSTC=$(cd "$WORK/a/src" && rustc -vV | tr '\n' ';')
"$BIN_A" --coevol166 bench_observer 2000 > "$WORK/bench_observer.json"
FREE1=$(df -B1 --output=avail "$WORK" | tail -1)
python3 - "$WORK/report.json" <<PY
import json, sys
obs = json.load(open("$WORK/bench_observer.json"))
rep = {
    "commit": "$COMMIT", "rustc": "$RUSTC",
    "sha256_a": "${SHA[a]}", "sha256_b": "${SHA[bb]}",
    "bit_identical": "${SHA[a]}" == "${SHA[bb]}",
    "expected_sha256": "$EXPECT" or None,
    "matches_expected": ("$EXPECT" == "${SHA[a]}") if "$EXPECT" else None,
    "build_wall_s": {"a": float("${WALL[a]}"), "b": float("${WALL[bb]}")},
    "absolute_host_paths_in_binary": int("$HOSTPATHS"),
    "no_target_cpu_native": True,
    "bench_observer": obs,
    "free_bytes_before": int("$FREE0"), "free_bytes_after_builds": int("$FREE1"),
}
json.dump(rep, open(sys.argv[1], "w"), indent=1, sort_keys=True)
print(json.dumps({k: rep[k] for k in ("sha256_a", "bit_identical", "matches_expected", "absolute_host_paths_in_binary")}))
PY
rm -rf "$WORK/a/src/target" "$WORK/bb/source_tree_b/target"
echo "free_after_cleanup $(df -B1 --output=avail "$WORK" | tail -1)"
