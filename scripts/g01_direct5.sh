set -eu
t=${PWD}_run
u=$PWD/../quartz_v110_release_20261215_run
root=$t/attempt-5/G01
export QUARTZ174_BIN=$t/bins/clean-v12 QUARTZ174_RUN=$root Q173_RUN=$root Q169_PREV=$t/restore168 Q173_PREV168=$t/restore168 Q173_RUN171=$u/assets/models Q173_RUN167=$u/staging/run167 PYTHONDONTWRITEBYTECODE=1
n=$1
test "$n" = 2 || test "$n" = 14 || test "$n" = 192
for lane in tictactoe othello6 othello8 gravity_connect4 hex5 chess gomoku7 gomoku15_omok go9_cn; do
    test ! -e "$u/tmp/quiet_gate.lock" || exit 75
    for delay in {1..60};do
        peers=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
        test -n "$peers" || break
        sleep 3
    done
    test -z "$peers" || exit 75
    tools/release/run_v12.sh "$root/raw/direct$n" "$lane" gpu ./venv/bin/python -B "$t/scripts/g01_direct5.py" "$u"/bins/*e02* "$t/bins/clean-v12" "$u"/assets/models/fit174* "$u"/assets/observers "$lane" "$n"
    date -u +%FT%TZ
    echo "$lane done"
done
