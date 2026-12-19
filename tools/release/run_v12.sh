#!/usr/bin/env bash
# One diagnostic unit per output directory. Preserve interrupted trials.
set -euo pipefail
root=$1 unit=$2 mode=$3
shift 3
[[ $unit =~ ^[a-zA-Z0-9_-]+$ && ($mode == cpu || $mode == gpu) && $# -gt 0 ]] || exit 2
mkdir -p "$root/$unit"
exec 9>"$root/runner.lock"
flock -n 9 || exit 75
dest=$root/$unit
key=$(printf '%s\0' "$mode" "$(git rev-parse HEAD)" "$@" | sha256sum)
if [[ -e $dest/done ]]; then
    [[ $(cat "$dest/done") == "$key" ]] || exit 3
    exit 0
fi
for marker in "$dest"/trial.*/completed; do
    [[ -f $marker ]] || continue
    [[ $(cat "$marker") == "$key" ]] || exit 3
    mv "$marker" "$dest/done"
    exit 0
done
# A supervisor retains the lock and commits completion if the outer shell dies.
(
trial=$(mktemp -d "$dest/trial.XXXXXXXX")
export QUARTZ_TRIAL="$trial" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
date -u +%FT%TZ > "$trial/start"
echo $$ > "$trial/pid"
if [[ $mode == gpu ]]; then
    owner="quartz-v12-$unit-$$"
    ctxc cycle gpu-status
    ctxc cycle gpu-on "$owner"
    trap 'ctxc cycle gpu-off "$owner"' EXIT
fi
"$@" >"$trial/stdout" 2>"$trial/stderr" || { rc=$?; echo "$rc" >"$trial/exit"; exit "$rc"; }
echo 0 >"$trial/exit"
date -u +%FT%TZ >"$trial/end"
echo "$key" >"$trial/completed"
mv "$trial/completed" "$dest/done"
)
