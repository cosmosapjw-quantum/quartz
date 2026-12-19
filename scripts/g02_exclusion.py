"""Check the proposed training starts against the complete C03 exclusion set."""
from pathlib import Path
import sys,json
from c03_openings import identity
t=Path(str(Path.cwd())+'_run')
code=(t/'scripts/c03_bank.py').read_text().split('s=subprocess.Popen(')[0]
ns={}
exec(code,ns)
prior=ns['excluded']
assert len(prior)==9274
bank=json.loads((t/'attempt-5/C03/raw/bank.json').read_text())
used={h for roles in bank.values() for group in roles.values() for h in group}
starts=json.loads(Path(sys.argv[1]).read_text())
ids={identity(lane,r['moves']) for lane,g in starts.items() for rows in g.values() for r in rows}
assert len(ids)==864
print(len(ids&prior),len(ids&used),sorted(ids&prior))
assert not ids&(prior|used)
