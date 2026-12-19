set -eu
t=${PWD}_run
u=$PWD/../quartz_v110_release_20261215_run
q=$t/attempt-${1}/C07/raw
mkdir -p "$q"
bin=$t/bins/clean-v12
for mode in default prod; do
    ./venv/bin/python -B "$t/scripts/c07_cpu.py" "$q/$mode.json" v110="$u"/bins/mcts_demo_v110_e02c7736 s="$bin" >"$q/$mode.log"
done
for size in 6 8; do
    oracle=$u/staging/run167/oracle-build/oracle$size
    sha256sum "$oracle" > "$q/o$size.sha256"
    "$bin" --coevol166 othello_verify 500 "$size" >"$q/o$size.jsonl"
    "$oracle" "$size" <"$q/o$size.jsonl" >"$q/o$size.json"
    gzip "$q/o$size.jsonl"
done
./venv/bin/python -B docs/research/quartz_origin167*/check_chess_codec167.py --binary "$bin" >"$q/chess.log"
./venv/bin/python -B "$t/scripts/c07_engines.py" --repo "$PWD" --out "$q/external.json" --roots 8 --binary "$bin" >"$q/ext.log"
