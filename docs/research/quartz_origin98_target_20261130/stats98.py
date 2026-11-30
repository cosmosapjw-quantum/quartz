from paths98 import *
import numpy as np
def main():
 a=read(D/'AUDIT98.json');p=read(D/'PLAN98.json');assert a['lock']==sha(D/'ARENA_LOCK.json')
 rng=np.random.default_rng(202611309808);out={}
 for lane,fd in a['families'].items():
  base='B32' if lane=='NN' else 'B128';inc='COMPACT_GEOM' if lane=='NN' else 'Q64';price=p['price_nn' if lane=='NN' else 'price_rapfi'];nu=p['time_price']
  fam=sorted(fd[base]);N=len(fam);ix=rng.integers(N,size=(8000,N))
  assert all(set(v)==set(fam) for v in fd.values())
  def vec(arm):
   v=[fd[arm][f] for f in fam]
   return np.array([[r['score']*r['games'],r['calls'],r['moves'],r['cpu_ms_game']*r['games'],r['games']] for r in v],float)
  def calc(q,b):
   s,c,n,t,g=np.moveaxis(q,-1,0);sb,cb,nb,tb,gb=np.moveaxis(b,-1,0)
   ds=s/g-sb/gb;dc=c/g-cb/gb;dt=t/g-tb/gb;du=2*ds-price*dc
   return np.stack([ds,dc,dt,du,du-nu*dt,1-(c/n)/(cb/nb),1-(t/n)/(tb/nb)],axis=-1)
  names=('score_delta','calls_game_delta','cpu_ms_game_delta','priced_net_delta','time_priced_delta','calls_move_saving','cpu_move_saving');comps={}
  for arm in fd:
   for ref in (base,inc)+(('TARGET_LEARN',) if lane=='RAPFI' else ()):
    if arm==ref:continue
    q,b=vec(arm),vec(ref);point=calc(q.sum(0),b.sum(0));z=calc(q[ix].sum(1),b[ix].sum(1));qq=np.quantile(z,[.025,.975],axis=0)
    ds,dc,dt=map(float,point[:3])
    comps[arm+'_vs_'+ref]=dict(metrics={k:dict(point=float(v),ci=[float(qq[0,i]),float(qq[1,i])]) for i,(k,v) in enumerate(zip(names,point))},price_sensitivity={str(l):float(2*ds-l*dc) for l in ([0,.005,.01,.02,.05] if lane=='NN' else [0,.0005,.001,.002,.005])},time_sensitivity={str(v):float(2*ds-price*dc-v*dt) for v in (0,.001,.002,.005)})
  out[lane]=dict(families=N,comparisons=comps)
 dump(D/'STATS98.json',dict(audit=sha(D/'AUDIT98.json'),seed=202611309808,reps=8000,lanes=out,scope='paired family marginal bootstrap; time estimates exploratory under shared host, no promotion'))
 for lane,pp in [('NN',['COMPACT_GEOM_vs_B32','M3_NATIVE_vs_COMPACT_GEOM','MUT1_vs_COMPACT_GEOM','C0_vs_COMPACT_GEOM','C1_vs_COMPACT_GEOM','C2_vs_COMPACT_GEOM','C3_vs_COMPACT_GEOM']),('RAPFI',['Q64_vs_B128','H97_vs_Q64','TARGET_ALWAYS_vs_Q64','TARGET_LEARN_vs_Q64','TARGET_COMPILED_vs_Q64','TARGET_COMPILED_vs_TARGET_LEARN'])]:
  for k in pp:
   q=out[lane]['comparisons'][k];print(lane,k,{a:(round(v['point'],6),[round(x,6) for x in v['ci']]) for a,v in q['metrics'].items()},flush=True)
if __name__=='__main__':main()
