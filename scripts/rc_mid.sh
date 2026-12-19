set -euo pipefail
t=${PWD}_run
v=$t/attempt-7
s=$t/scripts
u=$PWD/../quartz_v110_release_20261215_run
py=./venv/bin/python
bin=$t/bins/rc-v12
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ $1 == policy ]];then
  mkdir -p "$v/M03"
  cp "$t/attempt-5/M03/"{design.md,reserve.json} "$v/M03/"
  "$py" -B "$s/rc_bind.py" M03
  for model in 171 174;do
    for i in {1..180}; do
      if awk '$1<=10{ok=1}END{exit !ok}' /proc/loadavg && test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)";then break;fi
      sleep 4
    done
    awk '$1<=10{ok=1}END{exit !ok}' /proc/loadavg
    bash "$s/rc_m03_partition.sh" 7 policy$model "$model" 2026121541 2026121542 2026121543
  done
  "$py" -B "$s/rc_m03_partition_score.py" "$v/M03"
  "$py" -B -c 'import json,sys;assert json.load(open(sys.argv[1]))["selected"]' "$v/M03/ablation.json"
  exit
fi
if [[ $1 == regression ]];then
  h=$v/C06/raw
  mkdir -p "$h/legacy"
  test -L target/release/mcts_demo
  case "$(readlink target/release/mcts_demo)" in "$t/bins/clean-v12"|"$bin") ln -sfn "$bin" target/release/mcts_demo;; *) exit 3;; esac
  bash "$s/rc_c06_rerun.sh" &
  pid=$!
  "$py" -B "$s/gpu_ticket.py" bash "$s/rc_c06_python.sh"
  wait "$pid"
  for m in audit contract full foundry release;do test "$(cat "$h/$m.exit")" = 0;done
  "$py" -B docs/research/quartz_origin173_prod_release_20261214/verify173.py >"$h/replay.log" 2>&1
  "$py" -B "$s/c06_legacy.py" ../quartz_origin165_abinitio_komi_v5eb_run_20261208/native165/mcts_demo165 "$bin" "$t/attempt-1/C06/raw/legacy" "$h/legacy" >"$h/legacy.json"
  bash "$s/rc_c06_server.sh" >"$h/server.log" 2>&1
  "$py" -B - "$h" <<'PY'
import sys,json,re
from pathlib import Path
h=Path(sys.argv[1])
r={k:(h/(k+'.log')).read_text().strip().splitlines()[-1] for k in ['audit','contract','full','foundry','release','replay']}
assert '222 evidence' in r['replay'] and '14 passed' in r['audit']
r.update(server=json.load((h/'server.json').open()),legacy=json.load((h/'legacy.json').open()))
(h.parent/'regression.json').write_text(json.dumps(r,indent=1))
PY
  exit
fi
if [[ $1 == rules ]];then
  q=$v/C07/raw
  mkdir -p "$q/cost"
  bash "$s/rc_c07_rules.sh" 7
  "$py" -B "$s/c07_fixed.py" "$q" "$u"/bins/*e02* "$bin"
  "$py" -B "$s/m02_check.py" "$q/cost" "$u/v12/prof/workload_vp.jsonl" "$u"/bins/*e02* "$bin"
  bash "$s/rc_c07_live.sh" 7 cpu
  "$py" -B "$s/gpu_ticket.py" bash "$s/rc_mid.sh" gpu
  "$py" -B "$s/rc_c07_summary.py"
  exit
fi
if [[ $1 == gpu ]];then
  bash "$s/rc_c07_run.sh" 7
  bash "$s/rc_c07_live.sh" 7 gpu
  exit
fi
exit 2
