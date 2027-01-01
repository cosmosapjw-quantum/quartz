#!/usr/bin/env bash
# Recreate a single experimental source tree in an absent directory.
set -euo pipefail
umask 077
cd "$(git rev-parse --show-toplevel)"
if [[ $# -lt 2 || $# -gt 3 || ! $1 =~ ^(tree|drop|charge)$ || ${3:-sources} != sources && ${3:-} != build ]]; then
    echo "Usage: bash tools/v13/jan_build.sh tree|drop|charge NEW_DIRECTORY [sources|build]" >&2
    exit 2
fi
base=00237de0c3e155c554a5d9cdf7e913f4d1563ae3
patches=$PWD/tools/v13
if [[ $2 != /* ]]; then echo "Provide an absolute output path outside this repository" >&2; exit 2; fi
parent=$(realpath -e -- "$(dirname -- "$2")")
[[ "$parent/" != "$PWD/"* ]] || { echo "Use a directory outside the repository" >&2; exit 2; }
mkdir -- "$2"
work=$(cd -- "$2" && pwd -P)
mkdir "$work/src"
git archive "$base" .cargo/config.toml Cargo.toml Cargo.lock rust-toolchain.toml src | tar -x -C "$work/src"
cd "$work/src"
git apply --no-index "$patches/jan_latency.patch"
git apply --no-index --unidiff-zero "$patches/jan_tree.patch"
if [[ $1 != tree ]]; then
    git apply --no-index --unidiff-zero "$patches/jan_$1.patch"
fi
sha256sum src/mcts/coevol166.rs src/mcts_server.rs
if [[ ${3:-sources} == build ]]; then
    export CARGO_TARGET_DIR="$work/target"
    cargo build --offline --release --locked --bin mcts_demo
    sha256sum "$work/target/release/mcts_demo"
    cargo test --offline --release --locked --bin mcts_demo mcts::coevol166::
fi
