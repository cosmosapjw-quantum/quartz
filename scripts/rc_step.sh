set -eu
t=${PWD}_run
s=$t/scripts
node=$1
./venv/bin/python -B "$s/rc_bind.py" "$node"
bash "$s/rc_close.sh" "$node" "$2" "$4" "Version alignment, frozen games, no new model. $4" <<EOF
{"parents":["$2"],"status":"DONE","verdict":"$4","commands":["rc_bind.py $node","$5"],"exit_codes":{"verification":0},"next":["$3"]}
EOF
