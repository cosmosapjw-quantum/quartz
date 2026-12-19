"""Opening clusters, censored scores, reduced-coordinate Newton BT and paired fit recount."""
import json,sys,math,hashlib,statistics,collections
from pathlib import Path
import numpy as np
g,h=map(Path,sys.argv[1:3])
def load(p):return json.loads(p.read_text())
a=load(g/'arena.json')
macros=[];lower=[];failed=0;total=0
families='tictactoe chess go9_cn:go gravity_connect4:connect4 gomoku7:gomoku gomoku15_omok:gomoku hex5:hex othello6:othello othello8:othello'
family={s.split(':')[0]:s.split(':')[-1] for s in families.split()}
for i in range(1,7):
    f,=(g/'raw/suites'/f'control{i}').glob('trial.*/suite*.json')
    s=load(f)
    ident=a['suites'][str(i)]['evaluator']
    seed=(2026121650+i)%100000
    groups=collections.defaultdict(lambda:collections.defaultdict(list))
    for p in s['pairs']:
        assert p['arm_a_eval_sha256']==p['arm_b_eval_sha256']==ident
        assert len(p['games'])==2 and p['opening_hash']
        for game in p['games']:
            groups[p['lane']][p['opening_hash']].append({'cap':.5,'win':1.,'loss':0.,'draw':.5}[game['status']])
            total+=1
    rng=np.random.default_rng(seed)
    means=[];intervals=[]
    for fam in sorted({family.get(k,'gomoku') for k in groups}):
        lanes=sorted(k for k in groups if family.get(k,'gomoku')==fam)
        fs=[];bs=[]
        for lane in lanes:
            c=list(groups[lane].values())
            x,n=np.array(list(map(sum,c))),np.array(list(map(len,c)))
            def draw(gen):
                ii=gen.integers(0,len(c),(10000,len(c)))
                return x[ii].sum(axis=1)/n[ii].sum(axis=1)
            score=x.sum()/n.sum()
            fs.append(score)
            bs.append(draw(rng))
            offset=int(hashlib.sha256(lane.encode()).hexdigest()[:16],16)%100000
            hi=np.quantile(draw(np.random.default_rng(seed+offset)),.975)
            if i<=4 and (score<.40 or hi<.5):failed+=1
        means.append(np.mean(fs))
        intervals.append(np.mean(bs,axis=0))
    assert len(means)==(7 if i<=4 else 1)
    macros.append(float(np.mean(means)))
    lower.append(float(np.quantile(np.mean(intervals,axis=0),.025)))
assert total==2560
players=['quartz_prod','budget_alloc','budget_alloc_gpu','fixed_v5eb']
M=np.eye(4)[:,:3]
X=[];w=[];n=[]
for u,v,points,games in a['league_edges']:
    assert 0<points<games
    X.append(M[players.index(u)]-M[players.index(v)])
    w.append(points);n.append(games)
for i,(win,count) in enumerate(zip(w[:2],n[:2]),2):
    stats=a['suites'][str(i)]['stats']
    assert win==stats['total_W']+.5*(stats['total_C_cap']+stats['total_D']) and count==stats['total_games']
X=np.array(X);w=np.array(w)+.5;n=np.array(n)+1
R=1e-6*(np.eye(3)-np.ones((3,3))/4)
assert np.linalg.matrix_rank(X)==3
z=np.zeros(3)
for _ in range(25):
    p=1/(1+np.exp(-X@z))
    H=X.T@np.diag(n*p*(1-p))@X
    step=np.linalg.solve(H+R,X.T@(w-n*p)-R@z)
    z+=step
    if np.max(abs(step))<1e-12:break
assert np.max(abs(step))<1e-10
elo=400/math.log(10)*z[0]
se=400/math.log(10)*math.sqrt(np.linalg.inv(H)[0,0])
d=dict(same_evaluator_verified_100pct=True,primary_gpu_suites_macro_score_min=min(macros[:4]),primary_gpu_suites_lower95_min=min(lower[:4]),primary_gpu_suites_per_lane_failures=failed,rapfi_freestyle_and_fair_score_min=min(macros[4:]),bt_mle_quartz_prod_vs_fixed_elo_min=elo,bt_mle_quartz_prod_vs_fixed_elo_ci95_lo_min=elo-1.96*se)
for k,v in d.items():assert abs(a['spec'][k]-v)<1e-4,(k,v,a['spec'][k])
f,=(h/'raw/multi').glob('trial.*/fits.jsonl')
base=load(f.parent/'base.json')
sets=list(map(json.loads,f.open()))
assert len(sets)==9
r=load(h/'training.json')
assert all(x['metrics']['n_active_value_families']==7 for x in sets)
reg=[]
for head in ('mean','spread','matched_mean'):
    selected=[x for x in sets if x['head']==head]
    assert len(selected)==len({x['seed'] for x in selected})==3
    for metric in ('all_active_mse','ce'):
        value=statistics.mean(x['metrics'][metric] for x in selected)
        assert math.isclose(value,r['effects'][head]['gen2'][metric])
        reg.append(value<=base[metric])
iv=all(x['metrics']['slot_perm_max_dv']<=1e-4 and x['metrics']['zero_variance_finite'] for x in sets)
assert all(reg)==r['nondegradation'] and iv==r['causal_interventions']
d.update(multigen_gen2_all7_non_degradation_vs_gen0=all(reg),multigen_causal_interventions_verified=iv)
print(json.dumps(d))
