#!/usr/bin/env bash
# Run one explicitly numbered A9 generation on the validated research host.
set -eo pipefail
checkout="$(cd "$(dirname "$0")/../.." && pwd -P)"
source "$HOME/quantum/research/quartz_v13_dev_run_20261230/alpha06/env.sh"
set -u
cd "$checkout"
export PYTHONPATH="$checkout:$V5/py"
[[ $# == 2 && "$1" =~ ^a9_[A-Za-z0-9][A-Za-z0-9_-]{0,43}$ && "$2" =~ ^[1-9][0-9]*$ ]] || { echo 'usage: bash tools/v13/a9_cycle.sh a9_NAME GENERATION' >&2; exit 2; }
export A9_RUN="$1" A9_GEN="$2"
exec bash "$V5/gpu.sh" tools.v13.a9_cycle
