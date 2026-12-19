import gzip,json,hashlib,collections,sys
from pathlib import Path
t=Path(str(Path.cwd())+'_run')
old=collections.defaultdict(set)
test=collections.defaultdict(set)
removed=collections.Counter()
paths=[t/'attempt-3/C08/raw',t/'attempt-4/M03/raw',t/'attempt-4/C08/raw',t/'attempt-4/C08/confirm/raw']
def oid(lane,moves):return hashlib.sha256(json.dumps([lane,moves],separators=(',',':')).encode()).hexdigest()
for base in paths:
 for f in base.glob('*/trial.*/20*.jsonl.gz'):
    for a in map(json.loads,gzip.open(f)):
        if a['side']!='cand' or a['i']<0:continue
        lane=a['lane']
        key=oid(lane,a['request']['moves'])
        if base==paths[-1]:
            test[lane].add(key)
            if key in old[lane]:removed[lane]+=1
        else:old[lane].add(key)
counts={k:[len(old[k]),len(v),len(v&old[k]),removed[k]] for k,v in test.items()}
print(counts)
dest=Path(sys.argv[1])
(dest/'overlap.json').write_text(json.dumps(dict(columns=['diagnostic_unique','confirmation_unique','overlap','excluded_candidate_requests'],counts=counts,removed={k:sorted(v&old[k]) for k,v in test.items()}),indent=1))
