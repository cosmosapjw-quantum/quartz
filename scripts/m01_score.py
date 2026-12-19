"""Independent exploratory replay. No acceptance from AutoSim admission."""
import json,sys,hashlib,math
from pathlib import Path
import numpy as np
n=Path(sys.argv[1]); raw=n/'raw'
d=np.load(raw/'cost.npz')
train=d['block_us'][d['partition']=='train']
assert train.shape==(18,8)
mult=float(json.load(open(n/'fit.json'))['scale'])
quant=float(np.quantile(train[:,1:]/train[:,:1],.99,method="higher"))
events=sorted((json.load(p.open()) for p in raw.glob("native3/attempts/*/event.json")),key=lambda e:e["iteration"])
assert len(events)==2 and events[1]["declaredParents"]==[events[0]["simulationId"]]
rows=[(r,b) for r,b in zip(json.load(open(raw/'queries.json')),map(json.loads,open(raw/'cpu.blocks')),strict=True) if r['split']]
assert len({(r['query']['game'],tuple(r['group'])) for r,_ in rows})==36
with (n/'autosim.jsonl').open('x') as out:
 for i,e in enumerate(events):
    path=raw/'native3/attempts'/e['attemptId']/'candidate.py'
    assert 'parentDeclarationWaived' not in e
    scores={}
    for split in ["val","test"]:
        y=d['block_us'][d['partition']==split]
        assert len({r['query']['game'] for r,_ in rows if r['split']==split})==9
        scores[split]={}
        for name,scale in [('persistence',1.),('residual',mult),('empirical_tail',quant)]:
            diff=y[:,1:]-scale*y[:,:1]
            scores[split][name]=dict(mean_frame_rmse_us=float(np.abs(diff).mean()),pooled_rmse_us=float(np.sqrt(np.mean(diff**2))),
                pinball99_us=float(np.maximum(.99*diff,-.01*diff).mean()),under=float((diff>0).mean()))
        if split=='val':
            actual=scores[split][['persistence','residual'][i]]['mean_frame_rmse_us']
            ref=next(json.load(p.open())['evaluation']['valRmse'] for p in raw.glob("eval-*.json") if
                (raw/'native2/attempts'/p.stem[5:]/'candidate.py').read_text().split('import numpy')[1]==path.read_text().split('import numpy')[1])
            assert math.isclose(actual,ref,rel_tol=1e-5),(actual,ref)
    print(json.dumps(dict(id=e["simulationId"],parents=e["declaredParents"],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        scale=[1.,mult][i],scores=scores,adopted=False)),file=out)
# Exploratory information proxy uses only the previous block's leader switch.
# It is not a regret or strength estimate.
def pairs(split):
    return [(int(a['top_before']!=a['top_after']),int(b['top_before']!=b['top_after'])) for r,bs in rows if r['split']==split for a,b in zip(bs[:7],bs[1:8])]
tr=pairs("train")
prior=(1+sum(y for _,y in tr))/(2+len(tr))
cond=[(1+sum(y for x,y in tr if x==j))/(2+sum(x==j for x,y in tr)) for j in [0,1]]
loss={s:[float(np.mean([(y-f[x])**2 for x,y in pairs(s)])) for f in [[prior,prior],cond]] for s in ['val','test']}
json.dump(dict(brier_constant_then_lagged_switch=loss,prior=prior,conditional=cond,claim="Leader-change proxy only. No regret or game-strength inference."),open(n/'information.json','x'),indent=2)
