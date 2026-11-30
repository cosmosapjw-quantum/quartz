"""Paired family bootstrap on the frozen arena. No additional fitting or credit."""
from paths95 import *
import numpy as np,collections as C
def main():
 a=read(D/'AUDIT95.json');assert a['lock']==sha(D/'ARENA_LOCK.json')
 rng=np.random.default_rng(202611309508);out={}
 for lane,fd in a['families'].items():
  base='B32' if lane=='NN' else 'B128';inc='COMPACT_GEOM' if lane=='NN' else 'Q64';price=.01 if lane=='NN' else .002
  fam=sorted(fd[base]);N=len(fam);ix=rng.integers(N,size=(8000,N))
  assert all(set(v)==set(fam) for v in fd.values())
  def vector(arm):
   v=[fd[arm][f] for f in fam]
   return np.array([[r['score']*r['games'],r['calls'],r['moves'],r['cpu_ms_game']*r['games'],r['games']] for r in v],float)
  def calc(q,b):
   s,c,n,t,g=np.moveaxis(q,-1,0);sb,cb,nb,tb,gb=np.moveaxis(b,-1,0)
   return np.stack([s/g-sb/gb,c/g-cb/gb,2*(s/g-sb/gb)-price*(c/g-cb/gb),1-(c/n)/(cb/nb),1-(t/n)/(tb/nb),1-(t/g)/(tb/gb)],axis=-1)
  labels=('score_delta','calls_game_delta','priced_net_delta','calls_move_saving','cpu_move_saving','cpu_game_saving')
  laneout={}
  for arm in fd:
   for ref in dict.fromkeys([base,inc]+(['SAFE_PRIOR0','OPTIONS'] if lane=='NN' else ['Q96'])):
    if arm==ref:continue
    q,b=vector(arm),vector(ref)
    point=calc(q.sum(0),b.sum(0));z=calc(q[ix].sum(1),b[ix].sum(1))
    qq=np.quantile(z,[.025,.975],axis=0)
    d=float(point[0]);dc=float(point[1])
    breakeven=2*d/dc if dc!=0 and 2*d/dc>=0 else None
    laneout[arm+'_vs_'+ref]=dict(metrics={k:dict(point=float(v),ci=[float(qq[0,i]),float(qq[1,i])]) for i,(k,v) in enumerate(zip(labels,point))},break_even_lambda=breakeven,price_sensitivity={str(l):float(2*d-l*dc) for l in ([0,.005,.01,.02,.05] if lane=='NN' else [0,.0005,.001,.002,.005])})
  out[lane]=dict(families=N,comparisons=laneout)
 d={}
 for mode in ('GEOM','B32'):
  r=a['diagnostic'];vals=[x['arms']['COMPACT_GEOM'][mode]['payoff']-x['arms']['SAFE_PRIOR0'][mode]['payoff'] for x in r];cost=[x['arms']['COMPACT_GEOM'][mode]['calls']-x['arms']['SAFE_PRIOR0'][mode]['calls'] for x in r]
  d[mode]=dict(n=len(vals),payoff_better=sum(x>0 for x in vals),payoff_worse=sum(x<0 for x in vals),payoff_same=sum(x==0 for x in vals),signed_payoff_delta=float(np.mean(vals)),future_calls_delta=float(np.mean(cost)),net_delta=float(np.mean(np.array(vals)-.01*np.array(cost))))
 z=dict(audit=sha(D/'AUDIT95.json'),seed=202611309508,reps=8000,scope='paired family bootstrap on frozen development-independent arena, marginal exploratory intervals; baseline mirror includes both seats; no tuning or promotion; 12 diagnostic roots intentionally selected, no CI interpretation',lanes=out,diagnostic=d)
 dump(D/'STATS95.json',z)
 for lane,pairs in [('NN',['OPTIONS_vs_COMPACT_GEOM','M3_vs_COMPACT_GEOM','M3_vs_OPTIONS','COMPACT_GEOM_vs_SAFE_PRIOR0','OPTIONS_vs_B32']),('RAPFI',['OPTIONS_vs_Q64','Q96_vs_Q64','OPTIONS_vs_B128'])]:
  for p in pairs:
   q=out[lane]['comparisons'][p];print(lane,p,{k:(round(v['point'],5),[round(x,5) for x in v['ci']]) for k,v in q['metrics'].items()},'break_even',q['break_even_lambda'])
 print('DIAG',d)
if __name__=='__main__':main()
