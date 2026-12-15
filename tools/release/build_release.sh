#!/usr/bin/env bash
# Canonical build of the published mcts_demo binary (QUARTZ v1.1.0 onward).
#
# Run from the root of a clean source tree (a `git archive` of the release commit or the
# release tarball's source/quartz-source.tar). The result does not depend on where the
# tree, the target directory, CARGO_HOME or RUSTUP_HOME live: all four prefixes are
# remapped, so two builds with the pinned toolchain are bit-identical.
#
#   tools/release/build_release.sh            # builds <target>/release/mcts_demo
#   tools/release/build_release.sh --print    # prints the environment it would use
set -euo pipefail

SRC_DIR="$(pwd -P)"
if [[ ! -f "$SRC_DIR/Cargo.toml" || ! -f "$SRC_DIR/rust-toolchain.toml" ]]; then
  echo "run from the source root (Cargo.toml and rust-toolchain.toml expected)" >&2
  exit 2
fi
PINNED="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$SRC_DIR/rust-toolchain.toml")"
ACTIVE="$(rustc -vV | sed -n 's/^release: //p')"
if [[ "$ACTIVE" != "$PINNED" ]]; then
  echo "rustc $ACTIVE is active but rust-toolchain.toml pins $PINNED (unset RUSTUP_TOOLCHAIN?)" >&2
  exit 2
fi

TARGET_DIR="${CARGO_TARGET_DIR:-$SRC_DIR/target}"
mkdir -p "$TARGET_DIR"
TARGET_DIR="$(cd "$TARGET_DIR" && pwd -P)"
CARGO_HOME_DIR="$(cd "${CARGO_HOME:-$HOME/.cargo}" && pwd -P)"
RUSTUP_HOME_DIR="$(cd "${RUSTUP_HOME:-$HOME/.rustup}" && pwd -P)"

# Longest prefix first: the target directory usually sits inside the source tree.
export RUSTFLAGS="--remap-path-prefix=${TARGET_DIR}=/quartz_target --remap-path-prefix=${SRC_DIR}=/quartz_src --remap-path-prefix=${CARGO_HOME_DIR}=/cargo_home --remap-path-prefix=${RUSTUP_HOME_DIR}=/rustup_home"
export CARGO_TARGET_DIR="$TARGET_DIR"
export CARGO_INCREMENTAL=0
unset CARGO_ENCODED_RUSTFLAGS CARGO_BUILD_RUSTFLAGS CARGO_PROFILE_RELEASE_LTO CARGO_PROFILE_RELEASE_CODEGEN_UNITS

if [[ "${1:-}" == "--print" ]]; then
  echo "rustc=$ACTIVE"
  echo "CARGO_TARGET_DIR=$CARGO_TARGET_DIR"
  echo "RUSTFLAGS=$RUSTFLAGS"
  exit 0
fi

cargo build --release --locked --bin mcts_demo
BIN="$CARGO_TARGET_DIR/release/mcts_demo"
echo "binary $BIN"
sha256sum "$BIN"
