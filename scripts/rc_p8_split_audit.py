"""Cross-role removal test using raw wire moves before any outcomes are summarized."""
import sys,gzip,json,hashlib,collections
from pathlib import Path
from c03_openings import identity
t=Path(str(Path.cwd())+'_run')
w=t/'attempt-7/C08'
bank=json.loads((t/'attempt-5/C03/raw/bank.json').read_text())
prior=set()
for folder in ['attempt-3/C08/raw','attempt-4/M03/raw','attempt-4/C08/raw','attempt-4/C08/confirm/raw','attempt-5/M03/raw','attempt-5/C08/raw','attempt-7/M03/raw','attempt-7/C08/raw']:
 for p in (t/folder).glob('*/trial.*/20*.jsonl.gz'):
    for a in map(json.loads,gzip.open(p)):
        key=identity(a['lane'],a['request']['moves'])
        prior.add(key)
        if 'attempt-5' in str(p) or 'attempt-7' in str(p):assert key in bank[a['lane']]['exploration']
hold={k for d in bank.values() for k in d['confirmation']}
assert not hold&prior
result=dict(forbidden=len(prior),reserved=len(hold),intersection=len(hold&prior))
if sys.argv[1]=='post':
    seen=collections.defaultdict(set)
    total=0
    for p in (w/'confirm/raw').glob('*/trial.*/20*.jsonl.gz'):
        for a in map(json.loads,gzip.open(p)):
            key=identity(a['lane'],a['request']['moves'])
            assert key not in prior and key in bank[a['lane']]['confirmation']
            seen[a['lane']].add(key)
            total+=1
    assert total==json.loads((w/'sample_lock.json').read_text())['n']*2*9*102*2 and len(seen)==9
    result.update(checked_rows=total,distinct={k:len(v) for k,v in seen.items()})
print(result)
(w/('split_'+sys.argv[1]+'.json')).write_text(json.dumps(result,indent=1))
