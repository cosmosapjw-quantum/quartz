from paths98 import *
import live95 as old,arena97 as prev
from candidates98 import challenger
from common91 import cont as fixed_cont
from telescope97 import cont64
from data95 import lines
from audit95 import replay_open,add,verify_fixed,verify_game
import gzip,collections as C,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def setup():
 p=read(D/'PLAN98.json');p97,mods96,mods,m,rp,hm=prev.load()
 assert p['models']==p97['models'] and p['rapfi_assets']==p97['rapfi_assets'] and p['rapfi_binary']==rp['binary_sha256']
 return p,m,rp,hm
def nn_worker(seed,i):
 p,m,rp,hm=setup();ev=old.load_eval(seed);ctx=old.nn_setup();path=RUN/f'NNDEV_{seed}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
 with old.SequentialResident(ev,bin=old.NATIVE) as s,gzip.open(path,'wt',compresslevel=3) as f:
  for j in [j for j in p['nn'] if j['split']=='DEV'][i::2]:
   for color in j['color_order']:
    game=old.nn_game(s,j,seed,color,'COMPACT_GEOM',ctx,m);ct['games']+=1;ct['calls']+=sum(r['calls'] for r in game['rows'])
    roots=[];expo=[]
    for r in game['rows']:
     if r['side']!=color:continue
     h=r['history'];eligible=r['calls']>0 and r['cap']==0
     expo.append(dict(history=h,eligible=eligible,move=r['move'],calls=r['calls'],cap=r['cap']));ct['own_roots']+=1
     if not eligible:continue
     ct['eligible']+=1
     z,_=s.early(h,lambda x:(False,int(old.base_decision(x,seed,ctx)[1])))
     assert z['actual_nn']==r['calls'] and z['move']==r['move'] and z['cap']==0
     snap=z['prefix87']['trace'][0];b=int(r['move']);a=challenger(snap,b)
     assert a is None or a!=b
     ct['calls']+=z['actual_nn'];ct['challenger']+=int(a is not None)
     pool={b,int(old.prior(snap))}
     if a is not None:pool.add(a)
     labels={};cont={}
     for v in sorted(pool):
      g=fixed_cont(s,ev,h,v,'GEOM',seed,ctx);verify_fixed(g,h,v,color,C.Counter())
      labels[str(v)]=[g['payoff'],g['own_nn']];cont[str(v)]=g;ct['calls']+=g['nn'];ct['continuations']+=1
     assert labels[str(b)][0]==color*game['winner']
     roots.append(dict(family=json.dumps(j['family'],separators=(',',':')),seed=seed,color=color,history=h,snapshot=snap,base=b,prior=int(old.prior(snap)),challenger=a,labels=labels,cont=cont))
    f.write(json.dumps(dict(job=j,seed=seed,color=color,game=game,exposure=expo,roots=roots),separators=(',',':'),allow_nan=False)+'\n');f.flush()
  assert ev.rows==s.checked==ct['calls']
 print('NNDEV98',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='NN')
def relabel(i):
 p,m,rp,hm=setup();l=read(P97/'DEV_LOCK97.json');f=[f for f in l['files'] if f['lane']=='RAPFI'][i];src=P97/'evidence'/f['file'];assert sha(src)==f['sha256']
 path=RUN/f'ALIGN_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
 with old.safe.Server(rp['binary']) as s,gzip.open(path,'wt',compresslevel=3) as fw:
  for e in lines(src):
   j=e['job'];color=e['color'];rows=[]
   for z in e['pairs']:
    h=z['history'];a,b=z['lo']['move'],z['hi']['move'];g0=g1=None;dy=df=0
    if a!=b:
     g0=cont64(s,h,a,j,color);g1=cont64(s,h,b,j,color);dy=g1['payoff']-g0['payoff'];df=g1['actor_nn']-g0['actor_nn'];ct['calls']+=g0['nn']+g1['nn'];ct['continuations']+=2
    oldnet=z['delta'][0]-.002*z['delta'][1];newnet=dy-.002*(df+z['root_delta'])
    rows.append(dict(history=h,prob=z['prob'],high=z['high'],a=a,b=b,root=z['root_delta'],q96=z['delta'],q64=[dy,df+z['root_delta']],net96=oldnet,net64=newnet,cont0=g0,cont1=g1))
    ct['pairs']+=1;ct['changed']+=int(a!=b)
   fw.write(json.dumps(dict(job=j,color=color,exposure=e['exposure'],rows=rows),separators=(',',':'),allow_nan=False)+'\n');fw.flush()
 print('ALIGN98',i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='ALIGN')
def worker(a):return nn_worker(*a[1:]) if a[0]=='NN' else relabel(a[1])
def main():
 p,m,rp,hm=setup();jobs=[('ALIGN',0),('ALIGN',1)]+[('NN',s,i) for s in sorted(map(int,p['models'])) for i in (0,1)]
 with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,jobs))
 ct={}
 for lane in ('NN','ALIGN'):
  z=C.Counter()
  for f in fs:
   if f['lane']==lane:z.update(f['counts'])
  ct[lane]=dict(z)
 dump(D/'DEV_LOCK98.json',dict(files=fs,counts=ct,plan=sha(D/'PLAN98.json'),source=sha(Path(__file__))))
 print('DEV98',ct,flush=True)
if __name__=='__main__':main()
