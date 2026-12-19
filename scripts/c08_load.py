"""Check telemetry only. No latency or decision fields read."""
import sys,json,collections
from pathlib import Path
counts=collections.Counter()
for trial in sorted(Path(sys.argv[1]).glob('*/trial.*')):
    samples=list(map(json.loads,(trial/'host.jsonl').open()))
    for p in trial.glob('20*.json'):
        d=json.loads(p.read_text())
        a=[s['load'][0] for s in samples if d['start']['time']<=s['time']<=d['end']['time']]+[d['start']['load'][0],d['end']['load'][0]]
        counts[(trial.parent.name,p.stem.split('-')[-1],'low' if max(a)<=16 else 'shared' if min(a)>16 and max(a)<=40 else 'mixed')]+=1
print(counts)
