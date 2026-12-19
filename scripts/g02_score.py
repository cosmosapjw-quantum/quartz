"""Panel is the experimental unit. Match seeds and initial weights before estimating uncertainty."""
import json,sys,hashlib,statistics,math
from pathlib import Path
root,store=map(Path,sys.argv[1:])
def read(p):return json.loads(p.read_text())
def trial(name):
    d=root/'raw'/name
    assert (d/'done').exists()
    good=[p.parent for p in d.glob('trial.*/exit') if p.read_text().strip()=='0']
    assert len(good)==1
    return good[0]
def fits(name,n):
    d=trial(name)
    audit=read(d/'audit.json')
    assert len(audit)==9 and all(v['zero_leakage_verified'] and v['eval_terminal_rows'] for v in audit.values())
    recs=list(map(json.loads,(d/'fits.jsonl').open()))
    assert len(recs)==n
    for r in recs:
        with (store/r['ckpt_path']).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['ckpt_sha256']
        assert r['metrics']['n_active_value_families']==7
    return recs
pair=fits('paired',72)
multi=fits('multi',9)
base=read(trial('multi')/'base.json')
def key(r):return (r['panel'],r['generator'],r['seed'],r['head'])
lookup={key(r):r for r in pair}
assert len(lookup)==72
out={}
for head in ('mean','spread','matched_mean'):
    delta=[]
    for panel in range(1,5):
        scores=[]
        for seed in range(2026121791,2026121794):
            f,q=[lookup[panel,arm,seed,head] for arm in ('fixed','quartz')]
            assert f['initial']==q['initial'] and f['steps']==q['steps']
            scores.append(f['metrics']['all_active_mse']-q['metrics']['all_active_mse'])
        delta.append(statistics.mean(scores))
    mean=statistics.mean(delta)
    half=3.182446305284263*statistics.stdev(delta)/2
    mg=[r for r in multi if r['head']==head]
    assert len(mg)==3 and len({r['seed'] for r in mg})==3
    g2={k:statistics.mean(r['metrics'][k] for r in mg) for k in ('all_active_mse','ce')}
    out[head]=dict(panels=delta,delta=mean,interval95=[mean-half,mean+half],unresolved=abs(mean)<=half and 2*half>.02,gen2=g2,non_degradation=all(g2[k]<=base[k] for k in g2))
assert len({r['ckpt_sha256'] for r in pair+multi})==81
guide=lookup[1,'quartz',2026121791,'mean']['ckpt_sha256']
games=[]
for k in range(7):
    data=read(trial('self'+str(k))/'games.json')
    assert data['guide']==(guide if k>4 else '724cf08dcf13ce46f82d36a75081f225ddf9faf59beb7895fc00eb444418e1a8')
    assert len(data['games'])==9*(16 if k==0 or k==5 else 8 if k==6 else 32)
    games.extend(data['games'])
iv=all(r['metrics']['slot_perm_max_dv']<=1e-4 and r['metrics']['zero_variance_finite'] for r in pair+multi)
time_match={}
for panel in range(1,5):
    for lane in {g['tag'].split('-')[-1] for g in games}:
        arms={arm:[g for g in games if g['tag']==f'{panel}-{arm}-{lane}'] for arm in ('fixed','quartz')}
        budget=min(sum(g['elapsed_ns'] for g in rows) for rows in arms.values())
        record={}
        for arm,rows in arms.items():
            elapsed=count=complete=0
            for g in rows:
                if elapsed+g['elapsed_ns']>budget:break
                elapsed+=g['elapsed_ns']
                count+=g['count']
                complete+=int(g['finished'])
            record[arm]=dict(ns=elapsed,states=count,terminal_games=complete)
        time_match[f'{panel}/{lane}']=dict(budget_ns=budget,arms=record)
(root/'equal_time.json').write_text(json.dumps(time_match,indent=1))
result=dict(peak_reserved_mib=max(r['reserved_mib'] for r in pair+multi),games=len(games),finished=sum(g['finished'] for g in games),states=sum(g['count'] for g in games),gen1_guide=guide,gen0={k:base[k] for k in ('all_active_mse','ce')},panels=4,paired_fits=len(pair),multigen_fits=len(multi),paired_delta_unit='panel mean over three shared initializations, Student t interval df=3',effects=out,causal_interventions=iv,nondegradation=all(h['non_degradation'] for h in out.values()),total_train_seconds=sum(r['train_seconds'] for r in pair+multi),models_adopted=False,release=False)
(root/'training.json').write_text(json.dumps(result,indent=1,allow_nan=False))
print(json.dumps(result))
