set -euo pipefail
t=${PWD}_run
test "$(git rev-parse HEAD)" = a704a52a713e84d087c5ce83d6df2b6898f04f8f
test -z "$(git status --porcelain -- src Cargo.toml Cargo.lock)"
tmp=$(mktemp -d /dev/shm/quartz-planes.XXXXXXXX)
echo "$tmp"
git archive HEAD src Cargo.toml Cargo.lock | tar -x -C "$tmp"
py=$PWD/venv/bin/python
cd "$tmp"
"$py" -B "$t/scripts/g02_encoder.py"
export CARGO_TARGET_DIR="$tmp/build" CARGO_PROFILE_DEV_DEBUG=0
nice -n 15 cargo build --locked --offline -j 2 --quiet
printf '["tictactoe",[0,1,2]]\n' | ./build/debug/mcts_demo --coevol166 planes
sha256sum src/mcts/coevol166.rs build/debug/mcts_demo
