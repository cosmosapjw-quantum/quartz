set -euo pipefail
t=${PWD}_run
s=$t/scripts
y=$t/attempt-7
b=/mnt/extdrive/QuartzResearch/quartz_v12_convergence_backups
e=$PWD/../quartz_v12_convergence_evidence_20261215
py=./venv/bin/python
if test "$1" = C08;then
    bash "$t/tmp/rcnext"
    "$py" -B "$s/restore_check.py" "$b" "$e"
    set -- G01
fi
if test "$1" = G01;then
    bash "$t/tmp/rcgames" G01 >"$t/tmp/rcarena.log" 2>&1
    set -- arena
fi
if test "$1" = arena;then
    "$py" -B - "$y/G01" <<'PY'
from pathlib import Path
import sys,json
g=Path(sys.argv[1])
a=json.loads((g/'arena.json').read_text())
d=json.loads((g/'direct192.json').read_text())
assert len(d['lanes'])==9 and d['games']==3456 and d['lower95']>=.48 and d['passed']
assert len(a['suites'])==6 and len(a['spec'])==7 and len(a['tests'])>=9 and all(a['tests'].values())
assert a['negative'] and a['direct_sensitivity'] and a['bounds_sensitivity']
PY
    bash "$s/rc_step.sh" G01 C08 'G02 then C09' 'Complete 3456 same-checkpoint direct games, separate reserve diagnostic and six control suites. No superiority claim.' 'through_games.sh G01 with rcgames G01'
    set -- G02
fi
if test "$1" = G02;then
    bash "$t/tmp/rcgames" G02 >"$t/tmp/rctrain.log" 2>&1
    set -- training
fi
if test "$1" = training;then
    "$py" -B - "$y/G02" <<'PY'
from pathlib import Path
import json,sys
g=Path(sys.argv[1])
d=json.loads((g/'training.json').read_text())
assert d['finished']==d['games']==1512 and d['paired_fits']==72 and d['multigen_fits']==9 and d['nondegradation'] and d['causal_interventions']
r=[x for f in g.glob('raw/*/trial.*/fits.jsonl') if (f.parent/'exit').read_text().strip()=='0' for x in map(json.loads,f.open())]
assert len(r)==len({x['ckpt_sha256'] for x in r})==81
assert all(x['ckpt_path']==x['ckpt_sha256']+'.pt' for x in r)
(g/'models.sha256').write_text(''.join(x['ckpt_sha256']+'  models/'+x['ckpt_path']+'\n' for x in r))
PY
    (cd "$b"; sha256sum --quiet -c "$y/G02/models.sha256")
    bash "$s/rc_step.sh" G02 C08 C09 'Verify 72 paired fits and 9 Gen2 fits. Retain the shipping weights and separate the exploratory panel effects.' 'through_games.sh G02 with rcgames G02'
fi
