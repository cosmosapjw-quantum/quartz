"""Render a locked P8 run from the exact diagnostic implementation, preserving the same scorer."""
import sys,json,hashlib,os
from pathlib import Path
t=Path(str(Path.cwd())+'_run')
s=t/'scripts'
w=t/'attempt-4/C08'
lock=w/'sample_lock.json'
design=json.loads(lock.read_text())
seeds=design['seeds']
assert len(seeds)==design['n'] and set(seeds)<=set(range(2026121550,2026121600))
excl=json.loads((t/'attempt-1/C03/schema.json').read_text())['excluded_C02_move_seeds']
assert not set(seeds).intersection(excl)
c=w/'confirm'
c.mkdir(exist_ok=False)
(c/'raw').mkdir()
(c/'analysis/primary').mkdir(parents=True)
(c/'inputs.json').write_bytes((w/'inputs.json').read_bytes())
def render(name,new,old_data,new_data):
 source=(s/name).read_text()
 assert source.count(old_data)==1
 (s/new).write_text(source.replace(old_data,new_data))
render('c08_p8.py','c08_confirm.py','all(2026121514<=s<=2026121549 and s not in range(2026121530,2026121534) for s in seeds)','seeds=='+repr(seeds))
render('c08_p8_score.py','c08_confirm_score.py','[2026121527,2026121528,2026121529,*range(2026121534,2026121541)]',repr(seeds))
render('c08_p8_check.py','c08_confirm_check.py',"('shared','low')","('low',)")
shell=(s/'c08_p8.sh').read_text().replace('C08/raw','C08/confirm/raw').replace('c08_p8.py','c08_confirm.py')
(s/'c08_confirm.sh').write_text(shell)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
(c/'identity.json').write_text(json.dumps(dict(design=sha(lock),scripts={p.name:sha(p) for p in s.glob('c08_confirm*')},inputs=sha(c/'inputs.json')),indent=2))
