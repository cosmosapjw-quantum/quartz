from paths96 import *
import numpy as np
def main():
 a=read(D/'AUDIT96.json');assert a['lock']==sha(D/'ARENA_LOCK.json')
 rng=np.random.default_rng(202611309609);out={}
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
  names=('score_delta','calls_game_delta','priced_net_delta','calls_move_saving','cpu_move_saving','cpu_game_saving')
  comps={}
  for arm in fd:
   for ref in dict.fromkeys([base,inc]+(['M3_REF','O02_REF','M3_NATIVE'] if lane=='NN' else ['Q96','OPTIONS95'])):
    if arm==ref:continue
    q,b=vector(arm),vector(ref);point=calc(q.sum(0),b.sum(0));z=calc(q[ix].sum(1),b[ix].sum(1));qq=np.quantile(z,[.025,.975],axis=0)
    d,dc=map(float,point[:2]);breakeven=2*d/dc if dc!=0 and 2*d/dc>=0 else None
    comps[arm+'_vs_'+ref]=dict(metrics={k:dict(point=float(v),ci=[float(qq[0,i]),float(qq[1,i])]) for i,(k,v) in enumerate(zip(names,point))},break_even_lambda=breakeven,price_sensitivity={str(l):float(2*d-l*dc) for l in ([0,.005,.01,.02,.05] if lane=='NN' else [0,.0005,.001,.002,.005])})
  out[lane]=dict(families=N,comparisons=comps)
 dump(D/'STATS96.json',dict(audit=sha(D/'AUDIT96.json'),seed=202611309609,reps=8000,lanes=out,scope='paired opening-family bootstrap, marginal exploratory intervals; no promotion'))
 for lane,pp in [('NN',['M3_NATIVE_vs_M3_REF','O02_NATIVE_vs_O02_REF','M3_NATIVE_vs_COMPACT_GEOM','O02_NATIVE_vs_COMPACT_GEOM','MUT1_vs_COMPACT_GEOM','MUT1_vs_M3_NATIVE','M3_NATIVE_vs_B32']),('RAPFI',['Q64_vs_B128','OPTIONS95_vs_Q64','HURDLE96_vs_Q64','Q96_vs_Q64'])]:
  for k in pp:
   q=out[lane]['comparisons'][k];print(lane,k,{a:(round(v['point'],6),[round(x,6) for x in v['ci']]) for a,v in q['metrics'].items()},flush=True)
if __name__=='__main__':main()
