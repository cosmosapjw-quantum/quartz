from paths98 import *
from native98 import *
import rap98,fit95
from collect98 import setup
from telescope97 import cont64
from data95 import lines
import gzip,collections as C,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def nn_worker(arg):
 seed,i,hs=arg;p,m,rp,hm=setup();ctx=old.nn_setup();ev=old.load_eval(seed);mods=read(D/'MODELS98.json');ct=C.Counter();path=RUN/f'PARITY_{seed}_{i}.jsonl.gz';assert not path.exists()
 with Resident98(ev,bin=NATIVE98) as s,old.SequentialResident(ev,bin=old.NATIVE) as ref,gzip.open(path,'wt',compresslevel=3) as f:
  for h in hs:
   h=list(h);b=old.nn_move(ref,h,'COMPACT_GEOM',seed,ctx,m);ct['calls']+=b['calls']
   for a,mod in mods.items():
    q=s.challenge98(h,seed,a,ctx,mod,True);z=reference(ref,h,seed,ctx,mod)
    u=[q[k] for k in ('move','actual_nn','visits','cap','kind')];v=[z[k] for k in ('move','actual_nn','visits','cap','kind')]
    assert u==v and q['cache_receipt']==z['cache_receipt'],(seed,h,a,u,v)
    tt=q.get('options96',{}).get('trace',[]);rr=z['trace98'];ss=q.get('prefix87',{}).get('trace',[]);rs=z.get('prefix87',{}).get('trace',[])
    assert ss==rs and len(tt)==len(rr)==len(ss)
    for t,r in zip(tt,rr):assert all(t[k]==r[k] for k in ('k','base','move','go','target','physical'))
    assert q['actual_nn']==b['calls'] and q['cap']==b['cap']
    if not tt or tt[0]['target']==5:assert q['move']==b['move'];ct['proof_or_delegate']+=1
    else:ct['eligible']+=1;ct['changed']+=int(q['move']!=b['move'])
    ct.update(pairs=1,calls=q['actual_nn']+z['actual_nn'],stages=len(tt),native=sum(t['native'] for t in tt))
    f.write(json.dumps(dict(seed=seed,history=h,arm=a,native=u,reference=v,base=b['move'],trace=tt),separators=(',',':'))+'\n')
  assert ev.rows==s.checked+ref.checked==ct['calls']
 print('NN_PARITY98',seed,i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='NN')
def rap_worker(i):
 p,m,rp,hm=setup();path=RUN/f'TARGETDEV_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
 with old.safe.Server(NATIVE98) as s,old.safe.Server(rp['binary']) as ref,gzip.open(path,'wt',compresslevel=3) as f:
  for j in [j for j in p['rapfi'] if j['split']=='DEV'][i::2]:
   for color in j['color_order']:
    h=j['opening'].copy();screen=[];pairs=[];expo=[]
    while len(h)<=p['rap_scan_max']:
     _,side,w=old.rf.e.replay(h,'freestyle')
     if w is not None:break
     if side!=color:
      r=old.safe.search(s,h,j,color,'Q64');ct['calls']+=r['nn'];screen.append(r);h.append(r['move']);continue
     r=rap98.move(s,h,j,(0,0));b=old.safe.search(ref,h,j,color,'Q64');rap98.root_equal(r,b);assert r['move']==b['move'] and r['calls']==b['nn']
     ct['calls']+=r['calls']+b['nn'];ct['parity']+=1;screen.append(b)
     z=r['receipt'].get('target98')
     if z and z['rival'] is not None:
      prob=.75 if z['cell']!=0 else .25
      token=hashlib.sha256(json.dumps([202611309806,j['seed'],color,h],separators=(',',':')).encode()).digest();u=int.from_bytes(token[:8],'big')/2**64;admit=u<prob
      expo.append(dict(history=h.copy(),cell=z['cell'],prob=prob,u=u,admitted=admit,inc=z['incumbent'],rival=z['rival']))
      ct['exposures']+=1
      if admit:
       q=rap98.move(s,h,j,(15,170));rap98.root_equal(q,b);t=q['receipt']['target98'];assert t['buy'] and t['incumbent']==z['incumbent'] and t['rival']==z['rival']
       a0,a1=t['incumbent'],t['rival'];g0=cont64(s,h,a0,j,color);g1=cont64(s,h,a1,j,color)
       dy=g1['payoff']-g0['payoff'];df=g1['actor_nn']-g0['actor_nn']
       ct.update(admitted=1,continuations=2,calls=q['calls']+g0['nn']+g1['nn'],switches=t['switched'],extra=t['extra_nn'])
       pairs.append(dict(history=h.copy(),cell=t['cell'],post=t['post'],prob=prob,dy=dy,df=df,extra=t['extra_nn'],actual=q,cont0=g0,cont1=g1))
     h.append(b['move'])
    ct['episodes']+=1;f.write(json.dumps(dict(job=j,color=color,screen=screen,exposures=expo,pairs=pairs,history=h),separators=(',',':'),allow_nan=False)+'\n');f.flush()
 print('RAP_TARGET_DEV',i,dict(ct),flush=True);return dict(file=path.name,sha256=sha(path),counts=dict(ct),lane='RAPFI')
def worker(a):return nn_worker(a[1:]) if a[0]=='NN' else rap_worker(a[1])
def main():
 assert sha(NATIVE98)==read(D/'BINARY98.json')['sha256']
 hs=C.defaultdict(set)
 for r in fit95.getdata():hs[r['seed']].add(tuple(r['history']))
 for f in read(D/'DEV_LOCK98.json')['files']:
  if f['lane']!='NN':continue
  assert sha(RUN/f['file'])==f['sha256']
  for e in lines(RUN/f['file']):
   for r in e['exposure']:hs[e['seed']].add(tuple(r['history']))
 jobs=[('RAPFI',i) for i in (0,1)]+[('NN',s,i,sorted(v)[i::2]) for s,v in sorted(hs.items()) for i in (0,1)]
 with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,jobs))
 ct={}
 for lane in ('NN','RAPFI'):
  z=C.Counter()
  for f in fs:
   if f['lane']==lane:z.update(f['counts'])
  ct[lane]=dict(z)
 dump(D/'TARGETDEV_LOCK98.json',dict(files=fs,counts=ct,source=sha(Path(__file__)),binary=sha(NATIVE98),plan=sha(D/'PLAN98.json')))
 print('TARGETDEV_COMPLETE',ct,flush=True)
if __name__=='__main__':main()
