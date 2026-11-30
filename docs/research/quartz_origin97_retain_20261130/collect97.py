"""Enumerated GEOM exposure and probability-sampled Rapfi actual continuation pairs."""
from paths97 import *
import arena96 as prev,live95 as old,options95 as op
from common91 import cont as fixed_cont
import gzip,collections as C,random,time,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def setup():
 p=read(D/'PLAN97.json');p96,mods,m,rp,hm=prev.load()
 assert p['models']==p96['models'] and p['rapfi_assets']==p96['rapfi_assets'] and p['rapfi_binary']==rp['binary_sha256']
 return p,m,rp,hm
def nn_worker(seed,i):
 p,m,rp,hm=setup();ev=old.load_eval(seed);ctx=old.nn_setup();path=RUN/f'NNDEV_{seed}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
 with old.SequentialResident(ev,bin=old.NATIVE) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in [j for j in p['nn'] if j['split']=='DEV'][i::2]:
   for color in j['color_order']:
    game=old.nn_game(s,j,seed,color,'COMPACT_GEOM',ctx,m);ct['games']+=1;ct['calls']+=sum(r['calls'] for r in game['rows']);roots=[];exposure=[]
    for r in game['rows']:
     if r['side']!=color:continue
     h=r['history'];eligible=r['calls']>0 and r['cap']==0
     exposure.append(dict(history=h,eligible=eligible,route=r['route'],cap=r['cap'],move=r['move'],calls=r['calls']))
     ct['own_roots']+=1
     if not eligible:continue
     ct['eligible']+=1
     # Exact forced prefix, same physical search, no learned decision at this collection stage.
     start=ev.rows;tim0=r['cpu_ns']
     def cb(x):
      go,a=old.base_decision(x,seed,ctx)
      return x['k']==0,int(a)
     t=time.process_time_ns();clk=time.clock_gettime_ns(s.clock)
     z,_=s.early(h,cb);tim1=time.process_time_ns()-t+time.clock_gettime_ns(s.clock)-clk
     assert ev.rows-start==z['actual_nn'];ct['calls']+=z['actual_nn']
     ss={str(x['k']):x for x in z['prefix87']['trace']};assert set(ss)=={'0','1'}
     a0=old.base_decision(ss['0'],seed,ctx);a1=old.base_decision(ss['1'],seed,ctx)
     assert not a0[0] and a0[1]==r['move'] and ss['0']['physical']==r['calls']
     g0,g1=int(a0[1]),int(a1[1]);pr=int(op.prior(ss['0']))
     actions=sorted({g0,g1,pr}&set(ss['1']['safe']));assert g0 in actions and pr in actions
     labels={};continuations={}
     for a in actions:
      n=ev.rows;g=fixed_cont(s,ev,h,a,'GEOM',seed,ctx)
      assert ev.rows-n==g['nn'] and g['forced']==a and g['color']==color
      labels[str(a)]=[g['payoff'],g['own_nn']]
      continuations[str(a)]=g;ct['calls']+=g['nn'];ct['continuations']+=1
     assert labels[str(g0)][0]==game['winner']*color
     ct['discordant']+=int(len(actions)>1);ct['new_readout_change']+=int(g0!=g1)
     roots.append(dict(family=json.dumps(j['family'],separators=(',',':')),seed=seed,color=color,history=h,stages=ss,readouts={'0':g0,'1':g1},prior=pr,geom=dict(k=0,a=g0,nn=r['calls']),labels=labels,continuations=continuations,root_cpu0_ns=tim0,root_cpu1_ns=tim1,inclusion=1.,prefix=z))
    f.write(json.dumps(dict(job=j,seed=seed,color=color,game=game,exposure=exposure,roots=roots),separators=(',',':'),allow_nan=False)+'\n');f.flush()
  assert ev.rows==s.checked==ct['calls']
 print('NNDEV',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='NN')
def rap_worker(i):
 p,m,rp,hm=setup();safe=old.safe;path=RUN/f'RAPDEV_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
 with safe.Server(rp['binary']) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in [j for j in p['rapfi'] if j['split']=='DEV'][i::2]:
   for color in j['color_order']:
    h=j['opening'].copy();screen=[];pairs=[];exposure=[]
    while len(h)<=p['rap_scan_max']:
     _,side,w=old.rf.e.replay(h,'freestyle')
     if w is not None:break
     own=side==color;r=safe.search(s,h,j,color,'PROBE_LOW' if own else 'Q64')
     screen.append(r);ct['calls']+=r['nn']
     if own:
      ct['own_roots']+=1
      pr=r['probe94']
      if pr is not None:
       x=safe.x(pr['prefix']);high=x[6]<.25 or x[4]>.30
       prob=p['rap_admit_high'] if high else p['rap_admit_low']
       token=hashlib.sha256(json.dumps([202611309702,j['seed'],color,h],separators=(',',':')).encode()).digest()
       u=int.from_bytes(token[:8],'big')/2**64;admit=u<prob
       exposure.append(dict(history=h.copy(),features=x,prob=prob,u=u,admitted=admit,high=high,lo_move=r['move'],lo_nn=r['nn']))
       ct['exposures']+=1;ct['high']+=int(high);ct['admitted']+=int(admit)
       if admit:
        hi=safe.search(s,h,j,color,'PROBE_ALWAYS');assert hi['probe94']['prefix']==pr['prefix'];ct['calls']+=hi['nn']
        a,b=r['move'],hi['move'];g0=safe.cont(s,h,a,j,color);g1=g0 if a==b else safe.cont(s,h,b,j,color)
        dr=hi['nn']-r['nn'];df=g1['actor_nn']-g0['actor_nn'];dy=g1['payoff']-g0['payoff'];assert dr>=0
        ct['calls']+=g0['nn']+(0 if a==b else g1['nn']);ct['continuations']+=1+int(a!=b);ct['changed']+=int(a!=b)
        pairs.append(dict(history=h.copy(),features=x,prob=prob,high=high,same=a==b,delta=[dy,dr+df],root_delta=dr,future_delta=df,lo=r,hi=hi,cont0=g0,cont1=g1))
     h.append(r['move'])
    ct['episodes']+=1;f.write(json.dumps(dict(job=j,color=color,screen=screen,exposure=exposure,pairs=pairs,history=h),separators=(',',':'),allow_nan=False)+'\n');f.flush()
 print('RAPDEV',i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='RAPFI')
def worker(a):return nn_worker(*a[1:]) if a[0]=='NN' else rap_worker(*a[1:])
def main():
 p=read(D/'PLAN97.json');jobs=[('RAPFI',0),('RAPFI',1)]+[('NN',s,i) for s in sorted(map(int,p['models'])) for i in (0,1)]
 with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,jobs))
 ct={}
 for lane in ('NN','RAPFI'):
  z=C.Counter()
  for f in fs:
   if f['lane']==lane:z.update(f['counts'])
  ct[lane]=dict(z)
 dump(D/'DEV_LOCK97.json',dict(files=fs,counts=ct,plan=sha(D/'PLAN97.json'),source=sha(Path(__file__))))
 print('DEV_COMPLETE',ct,flush=True)
if __name__=='__main__':main()
