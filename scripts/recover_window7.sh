set -euo pipefail
t=${PWD}_run
s=$t/scripts
w=$t/attempt-7/C08
py=./venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
quiet(){
    local count=0
    while ((count<6));do
        if awk '$1<=12{ok=1}END{exit !ok}' /proc/loadavg && test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && test ! -e "$PWD/../quartz_v110_release_20261215_run/tmp/quiet_gate.lock";then count=$((count+1));else count=0;fi
        sleep 5
    done
}
if [[ $1 == panel ]];then
    test -e "$w/environment-1/eligibility.json"
    test ! -e "$w/confirm/raw/independent174"
    quiet
    read -ra seeds < <("$py" -B -c 'import json,sys;print(*json.load(open(sys.argv[1]))["seeds"])' "$w/sample_lock.json")
    "$py" -B "$s/gpu_ticket.py" bash "$s/rc_independent5.sh" 7 independent174 174 "${seeds[@]}"
    set -- qualify
fi
if [[ $1 == qualify ]];then
    "$py" -B - "$w" <<'PY'
import sys,gzip,json
from pathlib import Path
w=Path(sys.argv[1])
for model in ('171','174'):
    d,=(w/'confirm/raw'/('independent'+model)).glob('trial.*')
    files=sorted(d.glob('20*.jsonl.gz'))
    assert len(files)==7
    load=max(x['load'][0] for x in map(json.loads,(d/'host.jsonl').open()))
    for p in files:
        load=max(load,max(x['load'][0] for x in map(json.loads,gzip.open(p))))
    print(model,'load max',load,flush=True)
    assert load<=16
PY
    set -- gate
fi
if [[ $1 == gate ]];then
    quiet
    "$py" -B "$s/gpu_ticket.py" bash "$s/rc_p8_gate.sh"
    set -- finish
fi
if [[ $1 == finish ]];then
    bash "$s/rc_latency.sh" finish
    bash "$s/through_games.sh" C08 >"$t/tmp/games7.log" 2>&1
fi
