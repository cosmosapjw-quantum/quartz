#!/usr/bin/env bash
set -eu
t=${PWD}_run
u=$PWD/../quartz_v110_release_20261215_run
h=$t/attempt-2/C06/raw
py=./venv/bin/python
export Q169_PREV=$t/restore168 Q173_PREV168=$t/restore168 Q173_RUN167=$u/staging/run167 Q173_RUN171=$u/assets/models
export QUARTZ_BIN=$t/bins/tt-v12 QUARTZ174_BIN=$t/bins/tt-v12 QUARTZ_PROBE=$t/bins/tt-v12
export QUARTZ174_RUN=$h/pytest_run OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$QUARTZ174_RUN" target/release
if ! test -e target/release/mcts_demo; then ln -s "$QUARTZ_BIN" target/release/mcts_demo; fi
cmp "$QUARTZ_BIN" target/release/mcts_demo
owner=quartz-v12-regression-$$
ctxc cycle gpu-status
ctxc cycle gpu-on "$owner"
trap 'ctxc cycle gpu-off "$owner"' EXIT
for mode in contract audit full; do
    case $mode in
    contract) args=(tests/test_v12_evidence.py tests/test_v110_contract.py);;
    audit) args=(tests/test_adversarial_audit_20261213.py);;
    full) args=(--timeout=1800 tests/);;
    esac
    rc=0
    "$py" -B -m pytest -q -p no:cacheprovider -rfEs "${args[@]}" > "$h/$mode.log" 2>&1 || rc=$?
    echo "$rc" > "$h/$mode.exit"
    tail -4 "$h/$mode.log" |cut -c1-180
done
