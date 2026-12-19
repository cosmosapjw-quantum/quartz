set -euo pipefail
t=${PWD}_run
b=/mnt/extdrive/QuartzResearch/quartz_v12_convergence_backups
y=$t/attempt-7
r=$y/A01/raw
mkdir -p "$r"
export PATH="$PWD/venv/bin:$PATH" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4
h=2cf67f9b14be72e47a03e8064bb44ad38b49ecad
sha=d39ed07be322b1e9259f9124e55086f6769605db40041ced6024ea705325f42e
df -B1 / /dev/shm >"$r/free-before"
test "$(df -B1 --output=avail /dev/shm|tail -1)" -gt 6000000000
w=$(mktemp -d /dev/shm/qa12.XXXXXXXX)
trap 'case "$w" in /dev/shm/pack12.????????|/dev/shm/qa12.????????|/dev/shm/restore12.????????) ./venv/bin/python -B -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$w";; esac' EXIT
git init -q "$w/repo"
realpath "$(git rev-parse --git-common-dir)/objects" >"$w/repo/.git/objects/info/alternates"
git -C "$w/repo" bundle verify "$b/research.bundle"
git -C "$w/repo" fetch -q --no-tags "$b/research.bundle" refs/heads/research/quartz-v1.2-convergence-20261215
test "$(git -C "$w/repo" rev-parse FETCH_HEAD)" = "$h"
git -C "$w/repo" archive "$h" tools/release/clean_rebuild_check.sh | tar -x -C "$w/repo"
git -C "$w/repo" archive "$h" | sha256sum > "$r/source.sha256"
(cd "$b/release"; sha256sum --quiet -c SHA256SUMS)
tar -Oxzf "$b/release/quartz-release.tar.gz" ./source/quartz-source.tar | sha256sum -c "$r/source.sha256"
tar -Oxzf "$b/release/quartz-release.tar.gz" ./bin/mcts_demo | sha256sum | grep -F "$sha"
"$w/repo/tools/release/clean_rebuild_check.sh" "$h" "$w/build" "$sha" >"$r/build.out" 2>&1 || { cp "$w/build/"*.log "$r/"; exit 1; }
cp "$w/build/"{report.json,a.build.log,bb.build.log} "$r/"
cmp "$w/build/mcts_demo" "$t/bins/rc-v12"
echo 0 >"$r/build.exit"
df -B1 / /dev/shm >"$r/free-after-build"
