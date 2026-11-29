"""Exploratory paired family-cluster bootstrap; conditional on three checkpoints."""
import json,random,collections,math
from pathlib import Path
D=Path(__file__).resolve().parent
def read(n):return json.loads((D/n).read_text())
rows=read('GAMES77.json');plan=read('PLAN77.json')
arms=list(plan['arms']);fam={j['id']:j['geometry'] for j in plan['jobs']}
keys=('games','score2','q_moves','q_cpu','q_wall','q_nn','q_budget','q_cap_sum','q_cert','q_partial','b_moves','b_cpu','b_wall','b_nn')
def sumrows(rs):return {k:sum(r[k] for r in rs) for k in keys}
def metric(s):return dict(score=s['score2']/(2*s['games']),q_nn_move=s['q_nn']/s['q_moves'],q_cpu_ms_move=s['q_cpu']/s['q_moves']/1e6,q_wall_ms_move=s['q_wall']/s['q_moves']/1e6,q_nn_game=s['q_nn']/s['games'],q_cpu_ms_game=s['q_cpu']/s['games']/1e6,q_wall_ms_game=s['q_wall']/s['games']/1e6,cap_mean=s['q_cap_sum']/s['q_budget'],budget_fraction=s['q_budget']/s['q_moves'],b_nn_move=s['b_nn']/s['b_moves'])
af={(a,f):sumrows([r for r in rows if r['arm']==a and r['family']==f]) for a in arms for f in fam}
assert all(s['games']==6 for s in af.values())
def agg(a,fs):return {k:sum(af[a,f][k] for f in fs) for k in keys}
base={a:agg(a,list(fam)) for a in arms};m={a:metric(s) for a,s in base.items()}
summary={a:dict(**m[a],**base[a],wins=sum(r['score2']==2 for r in rows if r['arm']==a),draws=sum(r['score2']==1 for r in rows if r['arm']==a),losses=sum(r['score2']==0 for r in rows if r['arm']==a)) for a in arms}
pairs=[(a,'U8') for a in arms if a!='U8']+[(a,'ADD') for a in ('AND','OR','XOR')]+[('REVIVE_G0_00','LOW_G0_00'),('REVIVE_G0_04','LOW_G0_04')]
ms=('score','q_nn_move','q_cpu_ms_move','q_wall_ms_move','q_nn_game','q_cpu_ms_game','q_wall_ms_game')
def contrasts(a,b):
 return {k:(a[k]-b[k] if k=='score' else a[k]/b[k]) for k in ms}
rng=random.Random(plan['bootstrap_seed']);groups=[[f for f,g in fam.items() if g==x] for x in ('central','whole')]
samps={p:{k:[] for k in ms} for p in pairs}
for _ in range(plan['bootstrap_reps']):
 fs=[rng.choice(g) for g in groups for _ in g];v={a:metric(agg(a,fs)) for a in arms}
 for a,b in pairs:
  for k,x in contrasts(v[a],v[b]).items():samps[a,b][k].append(x)
def quant(v,q):
 v=sorted(v);p=q*(len(v)-1);i=int(p);return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(p-i)
lookup={(r['arm'],r['seed'],r['family'],r['color']):r['score2'] for r in rows}
out={}
for a,b in pairs:
 d=contrasts(m[a],m[b]);dd=[lookup[a,s,f,c]-lookup[b,s,f,c] for s in plan['seeds'] for f in fam for c in (1,-1)]
 out[a+'/'+b]={k:dict(point=d[k],ci=[quant(samps[a,b][k],.025 if k=='score' else .05),quant(samps[a,b][k],.975 if k=='score' else .95)]) for k in ms}
 out[a+'/'+b]['episode_score_delta_counts']={str(x):dd.count(x) for x in sorted(set(dd))}
outp=dict(summary=summary,contrasts=out,seed_scores={a:{str(s):sum(r['score2'] for r in rows if r['arm']==a and r['seed']==s)/(2*24) for s in plan['seeds']} for a in arms},bootstrap=dict(unit='opening family stratified central/whole, conditional on three checkpoints',reps=plan['bootstrap_reps'],score_ci=.95,ratio_ci=.90,development_only=True))
(D/'STATS77.json').write_text(json.dumps(outp,indent=2,sort_keys=True)+'\n')
for a in arms:
 z=summary[a];print(a,'WDL',z['wins'],z['draws'],z['losses'],'score',round(z['score'],4),'NN/move',round(z['q_nn_move'],4),'CPUms/move',round(z['q_cpu_ms_move'],3),'wallms/move',round(z['q_wall_ms_move'],3),'budget',z['q_budget'],'cap',round(z['cap_mean'],3))
for a,b in pairs:
 z=out[a+'/'+b];print(a+'/'+b,'score',z['score'],'NN',z['q_nn_move'],'CPU',z['q_cpu_ms_move'],'wall',z['q_wall_ms_move'],'counts',z['episode_score_delta_counts'])
