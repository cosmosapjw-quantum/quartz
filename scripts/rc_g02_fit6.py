"""Fit the predeclared paired heads. Training examples are matched before optimizer initialization."""
from g02_positions import t
from pathlib import Path
import collections,sys,os,hashlib,gzip,inspect,json,tempfile
import numpy as np
import torch
from tools.quartz174 import train as tr, split as sp
sp.RUN171=t/'restore171'
root=t/'attempt-7/G02/raw'
dest=Path(os.environ['QUARTZ_TRIAL'])
store=Path(sys.argv[1])
guide=Path(sys.argv[2])
multi=sys.argv[3]=='multi'
assert sys.argv[3] in ('paired','multi')
assert tr.digest(guide)=='724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8'
def session(name):
    d=root/name
    assert (d/'done').exists()
    rows=[k.parent for k in d.glob('trial.*/exit') if k.read_text().strip()=='0']
    assert len(rows)==1
    return rows[0]
def digest(net):
    h=hashlib.sha256()
    for k,v in net.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def save(obj,path):
    with path.open('x') as f:json.dump(obj,f,allow_nan=False)
panels=collections.defaultdict(list)
for k in range(7 if multi else 5):
    p=session('self'+str(k))
    for r in map(json.loads,gzip.open(p/'data.jsonl.gz')):
        a,b,l=r['_source_tag'].split('-')
        assert int(a)==k and l==r['lane']
        panels[k,b,l].append(r)
samples={}
audit={}
selected={}
test={}
for i,l in enumerate(tr.ALL_LANES):
    ref=sp.load_origin171_gen0_rows(l)
    training=[]
    for j in range(1,5):
        f,q=panels[j,'fixed',l],panels[j,'quartz',l]
        assert {r['opening'] for r in f}=={r['opening'] for r in q} and len({r['opening'] for r in f})==16
        training.extend(f+q)
        fixed,qtz,selection=tr.match_arm_counts(f,q,2026121770+j)
        assert selection['matched_rows']>0 and selection['matched_terminal_rows']>0
        selected[str(j)+'/'+l]=selection
        samples[j,'fixed',l]=fixed
        samples[j,'quartz',l]=qtz
    ev=panels[0,'fixed',l]+panels[0,'quartz',l]
    if multi:
        training.extend(panels[5,'quartz',l])
        samples[5,'quartz',l]=panels[1,'quartz',l]+panels[5,'quartz',l]
        ev=panels[6,'quartz',l]
    assert not {r['opening'] for r in training}&{r['opening'] for r in ev}
    keep,idx,rec=sp.build_leak_free_eval_subset(l,training,ev,ref,seed=2026121780+i,exclude_opening_groups=True)
    assert len(keep)>=2 and rec['zero_leakage_verified']
    audit[l]=dict(rec,indices=idx)
    test[l]=tr.batch(keep)
save(audit,dest/'audit.json')
save(selected,dest/'selection.json')
# Estimate calibration of signed value in ten fixed bins on finished games only.
def calibration(pred,target):
    pred=pred.detach().cpu().numpy()
    target=target.detach().cpu().numpy()
    assert len(pred)>0 and np.isfinite(pred).all()
    bins=np.clip(np.floor((pred+1)*5),0,9).astype(int)
    rows=[]
    for k in range(10):
        m=bins==k
        if m.any():rows.append([k,int(m.sum()),float(pred[m].mean()),float(target[m].mean())])
    return dict(bins=rows,weighted_gap=sum(n*abs(x-y) for _,n,x,y in rows)/len(pred))
eval_source=inspect.getsource(tr.evaluate_reader_v174)
assert eval_source.count('"mse": mse(pred_t),')==1
eval_source=eval_source.replace('"mse": mse(pred_t),','"calibration":calibration(pred_t[end], b["z"][end]), "mse": mse(pred_t),')
evaluation=dict(vars(tr),calibration=calibration)
exec(compile(eval_source,'<Origin174 calibration>','exec'),evaluation)
tr.evaluate_reader_v174=evaluation['evaluate_reader_v174']
(dest/'evaluation.txt').write_text(eval_source)
base=torch.load(guide,map_location='cuda',weights_only=True)
reader=tr.Reader(int(base['cfg']['moment'])).cuda()
reader.load_state_dict(base['model_state_dict'])
metrics=tr.evaluate_reader_v174(reader,test)
save(metrics,dest/'base.json')
del reader,base
# Record the initial parameter digest and all epoch losses without changing the update rule.
src=inspect.getsource(tr.train_one_fit)
assert src.count('    opt = torch.optim.AdamW')==src.count('"loss_first": losses[0],')==1
src=src.replace('    opt = torch.optim.AdamW','    initial = state_digest(net)\n    opt = torch.optim.AdamW').replace('"loss_first": losses[0],','"initial": initial, "curve": losses, "loss_first": losses[0],')
ns=dict(vars(tr),state_digest=digest)
exec(compile(src,'<recorded Origin174 training>','exec'),ns)
(dest/'instrumented.txt').write_text(src)
store.mkdir(parents=True,exist_ok=True)
starts={}
with (dest/'fits.jsonl').open('x',buffering=1) as out, tempfile.TemporaryDirectory(dir='/dev/shm') as temp:
    for panel in ([5] if multi else range(1,5)):
        for arm in (['quartz'] if multi else ['fixed','quartz']):
            train={l:tr.batch(samples[panel,arm,l]) for l in tr.ALL_LANES}
            for seed in range(2026121791,2026121794):
                for moment,head in tr.HEADS:
                    p=Path(temp)/f'{panel}_{arm}_{seed}_{head}.pt'
                    torch.cuda.reset_peak_memory_stats()
                    rec=ns['train_one_fit'](train,test,moment=moment,head_name=head,seed=seed,ckpt_path=p,meta=dict(panel=panel,generator=arm,experiment='multi' if multi else 'paired'))
                    rec['reserved_mib']=torch.cuda.max_memory_reserved()/2**20
                    info=(rec['initial'],rec['steps'])
                    assert starts.setdefault((panel,seed,head),info)==info
                    assert len(rec['curve'])==rec['epochs'] and np.isfinite(rec['curve']).all()
                    final=store/(rec['ckpt_sha256']+'.pt')
                    if not final.exists():
                        with final.open('xb') as f:f.write(p.read_bytes())
                    assert tr.digest(final)==tr.digest(p)
                    chk=torch.load(final,map_location='cpu',weights_only=True)
                    assert chk['cfg']['teacher_free'] and chk['cfg']['seed']==seed
                    network=tr.Reader(moment)
                    network.load_state_dict(chk['model_state_dict'],strict=True)
                    assert all(torch.isfinite(x).all() for x in network.state_dict().values())
                    rec['ckpt_path']=final.name
                    rec['final']=digest(network)
                    assert rec['initial']!=rec['final']
                    print(json.dumps(rec,allow_nan=False),file=out)
                    p.unlink()
            del train
