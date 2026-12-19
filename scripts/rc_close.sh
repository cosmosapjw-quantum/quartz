set -eu
t=${PWD}_run
node=$1 parent=$2 msg=$3
printf '%s\n' "15f3a198 and Origin165-174: controller166::choose_action_with_context remains the decision point. Observer feedback only, no tuning or distillation. $4" | bash "$t/scripts/drift_append.sh" "$node" 7 /dev/stdin
../quartz_v110_release_20261215/venv/bin/python -B "$t/scripts/make_receipt.py" "$node" 7
bash "$t/scripts/node_close.sh" "$node" 7 "$msg"
