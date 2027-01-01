#!/usr/bin/env bash
# Workstation launcher: explicit campaign and generation, no background loop.
set -eo pipefail
source "$HOME/quantum/research/quartz_v13_dev_run_20261230/alpha06/env.sh"
set -u
[[ $# == 2 && "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,48}$ && "$2" =~ ^[1-9][0-9]*$ ]] || { echo 'usage: bash tools/v13/a6_cycle.sh CAMPAIGN GENERATION' >&2; exit 2; }
export A6_RUN=$1 A6_GEN=$2
exec bash "$V5/gpu.sh" tools.v13.a6_cycle
