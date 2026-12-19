set -euo pipefail
t=${PWD}_run
j=$t/attempt-7
test -s "$j/C08/confirmation.json"
./venv/bin/python -B - "$j/C08" <<'PY'
import json,sys
from pathlib import Path
w=Path(sys.argv[1])
x=json.loads((w/'confirmation.json').read_text())
assert x['c08_pass'] and json.loads((w/'split_post.json').read_text())['intersection']==0
d=json.loads((w/'performance.json').read_text())
assert d['independent']['complete']
d.update(phase='version replication',status='C08_PASS',confirmation_opened=True,confirmation=x)
d['limitations']=[l for l in d['limitations'] if not l.startswith('No confirmatory')]
d['limitations'].append('Release audit, direct games and training remain independent downstream requirements.')
(w/'performance.json').write_text(json.dumps(d,indent=1))
text=(w/'RESULT_KO.md').read_text().replace('확증 데이터는 열지 않았다.','진단과 확증을 분리했다.')
text+='\n## 분리된 저부하 확증\n\n'
for model,r in x['P8'].items():text+=f"- {model} p95 신뢰구간 {r['interval']} ms\n"
text+=f"\n기존 검색 gate의 최악 p95는 {x['P_compat']['search_p95_us']} µs이다.\n"
(w/'RESULT_KO.md').write_text(text)
PY
bash "$t/scripts/rc_close.sh" C08 C07 'Recount both strata and verify disjoint low-load confirmation and legacy search gate' 'Global request slack trades search work for lower client RTT. Replay raw key intersections and keep shared stratum separate. No default change or strength inference.' <<'EOF'
{"parents":["C07 attempt 7"],"status":"DONE","verdict":"Pass low-band P8 and P_compat on clean 1.2.0 binary only. Retain failed and withdrawn predecessor attempts.","commands":["p8_collect.sh 5","p8_split_audit.py pre","p8_score.py","c08_p8_check.py","p8_size.py","independent5_run.sh","p8_split_audit.py post","independent5_score.py","c08_confirm_check.py","independent5_finish.py"],"exit_codes":{"final_analysis":0},"next":["G01","G02"]}
EOF
