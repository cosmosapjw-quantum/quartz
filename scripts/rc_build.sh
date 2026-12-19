set -euo pipefail
t=${PWD}_run
out=$t/attempt-7/C01/raw
w=$(mktemp -d /dev/shm/quartz120-verify.XXXXXXXX)
echo "$w" >"$t/tmp/rcbuild"
export PATH=$PWD/venv/bin:$PATH CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4
df -B1 / /dev/shm >"$out/free.before"
tools/release/clean_rebuild_check.sh HEAD "$w" >"$out/rebuild.log" 2>&1
cp "$w"/{report.json,a.build.log,bb.build.log,bench_observer.json} "$out/"
cp "$w/mcts_demo" "$t/bins/rc-v12"
sha256sum "$t/bins/rc-v12"
"$t/bins/rc-v12" --version
QUARTZ_BIN=$t/bins/rc-v12 QUARTZ_PROBE=$t/bins/rc-v12 PYTHONDONTWRITEBYTECODE=1 ./venv/bin/pytest -q -p no:cacheprovider tests/test_v110_contract.py tests/test_v12_evidence.py >"$out/retest.log"
tail -1 "$out/retest.log"
df -B1 / /dev/shm >"$out/free.after"
