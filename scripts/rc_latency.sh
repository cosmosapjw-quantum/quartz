set -euo pipefail
t=${PWD}_run
v=$t/attempt-7
w=$v/C08
s=$t/scripts
u=$PWD/../quartz_v110_release_20261215_run
e=$PWD/../quartz_v12_convergence_evidence_20261215
py=./venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $1 == setup ]];then
    mkdir -p "$w/cpu" "$w/analysis/primary" "$w/confirm/analysis/primary"
    cp "$v/C03/design.md" "$w/design.md"
    "$py" -B "$s/rc_bind.py" C08
    "$py" -B "$s/rc_p8_inputs.py"
    "$py" -B "$s/c08_lane.py" "$w/cpu" "$u/v12/prof/workload_vp.jsonl" "$u"/bins/*e02* "$t/bins/rc-v12"
    cp "$t/attempt-5/C08/sample_lock.json" "$w/sample_lock.json"
    cp "$w/inputs.json" "$w/confirm/"
    "$py" -B - "$w" "$s" <<'PY'
import json,hashlib,sys
from pathlib import Path
w,s=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[*s.glob('rc_*'),*s.glob('independent5*'),s/'c05_schedule.py',s/'c03_openings.py',s/'c08_confirm_check.py']
assert json.loads((w/'sample_lock.json').read_text())['n']==7
(w/'confirm/identity.json').write_text(json.dumps(dict(design=sha(w/'sample_lock.json'),scripts={p.name:sha(p) for p in files},inputs=sha(w/'inputs.json')),indent=1))
PY
    d=$e/runs/v12conv/attempt-7/C08
    mkdir -p "$d/confirm"
    cp "$w"/{inputs.json,design.md,sample_lock.json} "$d/"
    cp "$w/confirm/identity.json" "$d/confirm/"
    cp "$s"/rc_* "$e/scripts/"
    if grep -lrF "$HOME" "$d" "$e/scripts";then exit 4;fi
    git -C "$e" add scripts runs/v12conv/attempt-7/C08
    git -C "$e" commit -qm 'Bind 1.2.0 release bytes to frozen confirmation protocol before sampling'
    git -C "$e" push -q origin HEAD
    test "$(git -C "$e" rev-parse HEAD)" = "$(git -C "$e" ls-remote origin refs/heads/evidence/quartz-v1.2-convergence-20261215|cut -f1)"
    exit
fi
if [[ $1 == collect ]];then
    for model in 171 174; do
        while ! awk '$1<=10{ok=1}END{exit !ok}' /proc/loadavg || test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)";do sleep 5;done
        bash "$s/rc_p8_collect.sh" 7 "d${model}a" "$model" 2026121544 2026121545 2026121546 2026121547 2026121548
        sleep 3
    done
    bash "$s/rc_p8_shared.sh"
    sleep 5
    set -- score
fi
if [[ $1 == score ]];then
    d=$w/analysis/primary
    "$py" -B "$s/rc_p8_split_audit.py" pre
    "$py" -B "$s/rc_p8_score.py" "$w" "$d"
    "$py" -B "$s/c08_p8_check.py" "$d"
    "$py" -B "$s/c08_p8_tail.py" "$d"
    "$py" -B "$s/rc_c08_p8_report.py" "$w"
    "$py" -B - "$w" <<'PY'
import sys,json
from pathlib import Path
w=Path(sys.argv[1]); d=json.loads((w/'performance.json').read_text())
assert not d['target_violations'] and all(x['blocks_floor']<=7 for x in d['precision_only'].values())
PY
    set -- confirm
fi
if [[ $1 == confirm ]]; then
    bash "$s/rc_independent5_run.sh"
    set -- finish
fi
if [[ $1 == finish ]];then
    c=$w/confirm
    "$py" -B "$s/rc_p8_split_audit.py" post
    "$py" -B "$s/rc_independent5_score.py" "$c" "$c/analysis/primary"
    "$py" -B "$s/c08_confirm_check.py" "$c/analysis/primary"
    "$py" -B "$s/rc_independent5_finish.py" >"$c/decision.log"
    tail -17 "$c/decision.log"
    exit
fi
exit 2
