import json,sys,pathlib,statistics,hashlib
n=pathlib.Path(sys.argv[1])
files=sorted(n.glob('raw/staged*/trial.*/trace.jsonl'))
assert len(files)==2
for f in files:
 rows=list(map(json.loads,f.open()))
 assert len(rows)==108
 for side in ('ref','cand'):
  for lane in {r['lane'] for r in rows}:
   a,b,c=[r for r in rows if r['side']==side and r['lane']==lane and r['mode'] in ('virtual','control')]
   for k in ('move','chosen_idx','root_value','sims_total','blocks'):
    assert a['response'][k]==b['response'][k]==c['response'][k],(lane,k)
print('verified virtual work with visits on/off for both checkpoints and 9 lanes')
