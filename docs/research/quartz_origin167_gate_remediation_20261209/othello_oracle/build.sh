#!/usr/bin/env bash
# Supply a fresh run directory. Refuse to replace an existing reference tree.
set -euo pipefail
run=$(realpath "${1:?usage: bash build.sh RUN_DIR}")
here=$(cd "$(dirname "$0")" && pwd)
pin=2615cf5bc3ef5c41705a942072ab37408d786241
git clone --bare --depth=1 --branch v1.6.11 https://github.com/google-deepmind/open_spiel.git "$run/openspiel-v1.6.11.git"
for size in 6 8; do
    git --git-dir="$run/openspiel-v1.6.11.git" worktree add --detach "$run/openspiel-${size}x${size}" "$pin"
done
git -C "$run/openspiel-6x6" apply "$here/othello6.patch"
git clone --depth=1 --branch 20250127.1 https://github.com/abseil/abseil-cpp.git "$run/abseil-cpp"
test "$(git -C "$run/abseil-cpp" rev-parse HEAD)" = d9e4955c65cd4367dd6bf46f4ccb8cd3d100540b
core="$run/openspiel-8x8/open_spiel"
ln -s "$run/abseil-cpp" "$core/abseil-cpp"
test -f /usr/include/nlohmann/json.hpp
mkdir -p "$core/json/include"
ln -s /usr/include/nlohmann "$core/json/include/nlohmann"
cmake -G Ninja -S "$here" -B "$run/oracle-build" -DRUN_DIR="$run" -DCMAKE_BUILD_TYPE=Release
cmake --build "$run/oracle-build" -j 6
