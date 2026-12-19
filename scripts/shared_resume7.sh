set -eu
t=${PWD}_run
z=$t/attempt-7/C08
d=$z/coexist-resume
mkdir "$d"
test -f "$z/raw/d171a/done" && test -f "$z/raw/d174a/done" || exit 75
cp "$t/attempt-7/C07/raw/cost/default.input" "$d/load.input"
sha256sum "$d/load.input" "$t/bins/rc-v12" >"$d/load.sha256"
nice -n 15 ./venv/bin/python -B "$t/scripts/c08_share.py" "$t/bins/rc-v12" "$d/load.input" "$d" >"$d/cpu.jsonl" 2>"$d/cpu.err" &
pid=$!
trap 'touch "$d/stop"; wait "$pid"' EXIT
for i in {1..60}; do
    kill -0 "$pid" || exit 75
    test ! -e "$d/ready" || break
    sleep 5
done
test -e "$d/ready" || exit 75
for model in 171; do
    sleep 3
    kill -0 "$pid" || exit 75
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || exit 75
    bash "$t/scripts/rc_p8_collect.sh" 7 d${model}b "$model" 2026121505 2026121506 2026121507 2026121508 2026121509
done
