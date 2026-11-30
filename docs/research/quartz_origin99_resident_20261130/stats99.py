from paths99 import *
import numpy as np
def main():
 a=read(D/'AUDIT99.json');m=read(D/'MULTIAUDIT99.json');p=read(D/'PLAN99.json');assert a['lock']==sha(D/'ARENA_LOCK99.json') and m['lock']==sha(D/'MULTILOCK99.json')
 rng=np.random.default_rng(202611309908);out={}
 for lane,fd in a['families'].items():
  inc='COMPACT_GEOM' if lane=='NN' else 'Q64';price=p['price_nn' if lane=='NN' else 'price_rapfi'];fam=sorted(fd[inc]);N=len(fam);ix=rng.integers(N,size=(8000,N))
  def vec(arm):return np.array([[fd[arm][k][q] for q in ('score','calls_game','cpu_ms_game','calls_move')] for k in fam])
  def val(q,b):
   d=q-b;return np.stack([d[...,0],d[...,1],d[...,2],2*d[...,0]-price*d[...,1],2*d[...,0]-price*d[...,1]-.002*d[...,2]],axis=-1)
  comps={}
  for arm in fd:
   for ref in (inc,)+(('RES_POOL','TARGET_ALWAYS','BROAD4') if lane=='RAPFI' else ()):
    if arm==ref:continue
    q,b=vec(arm),vec(ref);v=val(q.mean(0),b.mean(0));z=val(q[ix].mean(1),b[ix].mean(1));ci=np.quantile(z,[.025,.975],axis=0)
    comps[arm+'_vs_'+ref]={k:dict(point=float(v[i]),ci=list(map(float,ci[:,i]))) for i,k in enumerate(('score_delta','calls_game_delta','cpu_ms_game_delta','priced_net_delta','time_priced_delta'))}
  out[lane]=dict(families=N,comparisons=comps)
  for k,v in comps.items():
   if k in ('RES_GUARD_vs_Q64','RES_GUARD_vs_RES_POOL','RES_GUARD_vs_TARGET_ALWAYS','RES_GUARD_vs_BROAD4','RES_INC_vs_Q64','N0_vs_COMPACT_GEOM','N1_vs_COMPACT_GEOM'):print(lane,k,v)
 for lane,z in m['lanes'].items():
  f=z['families'];keys=z['complete_paired_families'];N=len(keys);cs={}
  if N:
   ix=rng.integers(N,size=(8000,N))
   for arm in ('FRESH','RES_INC','RES_POOL','RES_GUARD','BROAD4'):
    for ref in ('PL32','RES_POOL'):
     if arm==ref:continue
     d=np.array([[f[k][arm]['score_lower']-f[k][ref]['score_lower'],f[k][arm]['calls_game']-f[k][ref]['calls_game'],f[k][arm]['utility']-f[k][ref]['utility']] for k in keys]);v=d.mean(0);ci=np.quantile(d[ix].mean(1),[.025,.975],axis=0)
     cs[arm+'_vs_'+ref]={k:dict(point=float(v[i]),ci=list(map(float,ci[:,i]))) for i,k in enumerate(('score_delta','calls_game_delta','priced_net_delta'))}
  out[lane]=dict(complete_families=N,comparisons=cs,scope='complete-family subset only; full-panel score bounds in MULTIAUDIT99')
 dump(D/'STATS99.json',dict(arena=sha(D/'AUDIT99.json'),multi=sha(D/'MULTIAUDIT99.json'),reps=8000,lanes=out,scope='paired opening-family bootstrap, descriptive marginal intervals; censored full panel not imputed'))
if __name__=='__main__':main()
