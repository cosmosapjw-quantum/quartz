#!/usr/bin/env bash
# Build in isolation from the byte-pinned v1.3 reference. No in-tree mutation.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || $1 != /* || ! ${2:-build} =~ ^(stage|build|test)$ ]]; then
    echo "Usage: bash src/alpha2/build.sh ABSOLUTE_OUTPUT_DIR [stage|build|test]" >&2
    exit 2
fi
cd "$(dirname "$0")/../.."
out=$(realpath -m -- "$1")
[[ "$out/" != "$PWD/"* ]] || { echo 'Output must be outside the source tree' >&2; exit 2; }
mkdir -p -- "$out"
stage="$out/staged"
mkdir -- "$stage"
sha256sum -c src/alpha2/BASE.sha256
cp -R .cargo Cargo.toml Cargo.lock rust-toolchain.toml src "$stage/"
cat prototype/gq4/src/lib.rs src/alpha2/kernel.rs > "$stage/src/alpha2/compiled.rs"
cat src/alpha2/skipped.rs >> "$stage/src/mcts/coevol166.rs"
cd "$stage"
git apply --no-index --unidiff-zero --whitespace=error src/alpha2/engine.patch
export CARGO_TARGET_DIR="$out" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
args=(--release --locked --offline --bin mcts_demo)
if [[ ${2:-build} != stage ]]; then
    cargo build "${args[@]}"
    sha256sum "$out/release/mcts_demo"
fi
if [[ ${2:-build} == test ]]; then
    # The regression module is added only to test builds of the staged binary.
    printf '\n#[cfg(test)]\n#[path = "checks.rs"]\nmod checks;\n' >> src/alpha2/gq4.rs
    cargo test "${args[@]}" gq4::
fi
