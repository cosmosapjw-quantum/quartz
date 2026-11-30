"""Real frozen-binary differential on all 967 inherited development roots."""
from paths96 import *
from native96 import *
import fit95,gzip,collections as C,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def worker(arg):
 seed,i,rows=arg;p,m,rp=old.load();ctx=old.nn_setup();ev=old.load_eval(seed);mods=read(D/'MODELS96.json')
 assert sha(NATIVE96)==read(D/'BINARY96.json')['sha256']
 ct=C.Counter();path=RUN/f'PARITY_{seed}_{i}.jsonl.gz';assert not path.exists()
 with Resident96(ev,bin=NATIVE96) as s,old.SequentialResident(ev,bin=old.NATIVE) as ref,gzip.open(path,'wt',compresslevel=3) as f:
  for r in rows:
   h=r['history']
   for name,mod in mods.items():
    q=s.option96(h,seed,name,ctx,mod,True);z=old.nn_move(ref,h,'OPTIONS',seed,ctx,dict(m,nn=mod));rt=z['receipt']
    a=(q['move'],q['physical_nn'],q['visits'],q['cap'],q['kind']);b=(z['move'],z['calls'],z['visits'],z['cap'],z['route'])
    tt=q.get('options96',{}).get('trace',[]);uu=z['trace'];snap=q.get('prefix87',{}).get('trace',[]);rs=rt.get('prefix87',{}).get('trace',[])
    # Reference decision trace and exact native search/evaluation path.
    eq=dict(decision=a==b,cache=q['cache_receipt']==rt['cache_receipt'],snapshots=snap==rs,steps=len(tt)==len(uu),trace=True)
    for t,u,v in zip(tt,uu,rs):
     eq['trace'] &= all(t[k]==u[k] for k in ('k','move','go','target','physical')) and t['base']==old.base_decision(v,seed,ctx)[1]
    if tt:ct.update(stages=len(tt),native=sum(t['native'] for t in tt),fallback=sum(not t['native'] for t in tt))
    for t in tt:ct[t['reason']]+=1;ct[f'{name}:{t["reason"]}']+=1
    ct.update(queries=1,physical=q['physical_nn']+z['calls'])
    rr=dict(seed=seed,history=h,name=name,native=list(a),reference=list(b),equal=eq,trace=tt,reference_trace=uu)
    if not all(eq.values()):
     ct['mismatch']+=1;rr['native_receipt']=q;rr['reference_receipt']=rt
     print('MISMATCH',seed,i,name,h,eq,a,b,flush=True)
    f.write(json.dumps(rr,separators=(',',':'),allow_nan=False)+'\n')
  f.flush()
 print('PARITY',seed,i,dict(ct),flush=True)
 return dict(file=path.name,sha256=sha(path),counts=dict(ct),seed=seed,shard=i)
def main():
 rows=fit95.getdata();assert len(rows)==967
 args=[(seed,i,[r for r in rows if r['seed']==seed][i::2]) for seed in sorted({r['seed'] for r in rows}) for i in range(2)]
 with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 c=C.Counter()
 for f in fs:c.update(f['counts'])
 assert c['queries']==967*4
 dump(RUN/'PARITY_LOCK.json',dict(files=fs,counts=dict(c),binary=sha(NATIVE96),models=sha(D/'MODELS96.json'),source=sha(Path(__file__))))
 print('TOTAL_PARITY',dict(c),flush=True)
 assert not c['mismatch']
if __name__=='__main__':main()
