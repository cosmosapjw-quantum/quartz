set -eu
t=${PWD}_run
u=$PWD/../quartz_v110_release_20261215_run
root=$t/attempt-5/G01
export QUARTZ174_BIN=$t/bins/clean-v12 QUARTZ174_RUN=$root Q173_RUN=$root Q169_PREV=$t/restore168 Q173_PREV168=$t/restore168 Q173_RUN171=$u/assets/models Q173_RUN167=$u/staging/run167 PYTHONDONTWRITEBYTECODE=1
for i in "$@";do
    test ! -e "$u/tmp/quiet_gate.lock" || exit 75
    mode=cpu
    if ((i<5)); then
        mode=gpu
        for delay in {1..140};do
            peers=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
            test -n "$peers" || break
            sleep 3
        done
        test -z "$peers" || exit 75
    fi
    tools/release/run_v12.sh "$root/raw/suites" "control$i" "$mode" ./venv/bin/python -B "$t/scripts/g01_suites5.py" "$i"
done
