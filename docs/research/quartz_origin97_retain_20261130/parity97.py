"""Actual old/new resident comparison including inherited 96 paths, delegate and proof cases."""
from paths97 import *
from native97 import *
import fit95,fit97,arena96 as prev
from data95 import lines
import collections as C,gzip,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def worker(arg):
 seed,i,rows=arg;p,m,rp=old.load();ctx=old.nn_setup();mods=read(D/'MODELS97.json');ev=old.load_eval(seed)
 assert sha(NATIVE97)==read(D/'BINARY97.json')['sha256']
 path=RUN/f'PARITY_{seed}_{i}.jsonl.gz';assert not path.exists();ct=C.Counter()
 with Resident97(ev,bin=NATIVE97) as s,old.SequentialResident(ev,bin=old.NATIVE) as ref,gzip.open(path,'wt',compresslevel=3) as f:
  for r in rows:
   h=r['history'];b=old.nn_move(ref,h,'COMPACT_GEOM',seed,ctx,m);ct['baseline_calls']+=b['calls']
   for name,mod in mods.items():
    q=s.retain97(h,seed,name,ctx,mod,True);z=reference(ref,h,seed,ctx,mod)
    a=[q[k] for k in ('move','actual_nn','visits','cap','kind')];zz=[z[k] for k in ('move','actual_nn','visits','cap','kind')]
    assert a==zz and q['cache_receipt']==z['cache_receipt'],(seed,h,name,a,zz)
    tt=q.get('options96',{}).get('trace',[]);uu=z['trace97'];ss=q.get('prefix87',{}).get('trace',[]);rs=z.get('prefix87',{}).get('trace',[])
    assert ss==rs and len(tt)==len(uu)==len(ss),(seed,h,name)
    for t,u in zip(tt,uu):assert all(t[k]==u[k] for k in ('k','base','move','go','target','physical'))
    if tt and tt[0]['target']==5:
     assert (q['move'],q['actual_nn'],q['cap'],q['kind'])==(b['move'],b['calls'],b['cap'],b['route'])
     ct['delegated']+=1
    elif tt:
     assert b['cap']==0
     ct['eligible']+=1;ct['buy']+=int(q['cap']==1);ct['changed']+=int(q['move']!=b['move'])
    else:
     assert b['calls']==q['actual_nn']==0 and b['move']==q['move'];ct['proof']+=1
    ct.update(pairs=1,calls=q['actual_nn']+z['actual_nn'],stages=len(tt),native=sum(t['native'] for t in tt))
    f.write(json.dumps(dict(seed=seed,history=h,name=name,source=r['source'],native=a,reference=zz,baseline=[b['move'],b['calls'],b['cap'],b['route']],trace=tt),separators=(',',':'))+'\n')
  assert ev.rows==s.checked+ref.checked==ct['calls']+ct['baseline_calls']
 print('PARITY97',seed,i,dict(ct),flush=True)
 return dict(file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 rows=fit95.getdata();assert len(rows)==967
 jobs=C.defaultdict(dict)
 def put(r,source):
  k=tuple(r['history']);jobs[r['seed']].setdefault(k,dict(history=list(k),source=source))
 for r in rows:put(r,'HIST')
 for r in lines(RUN/'NNDEV97.jsonl.gz'):put(r,'DEV')
 # Include every distinct own proof/paid state reached in fresh DEV baseline games, not just eligible.
 for f in read(D/'DEV_LOCK97.json')['files']:
  if f['lane']!='NN':continue
  assert sha(RUN/f['file'])==f['sha256']
  for e in lines(RUN/f['file']):
   for r in e['exposure']:put(dict(seed=e['seed'],history=r['history']),'DEV_EXPOSURE')
 args=[(s,i,[v for k,v in sorted(jobs[s].items())][i::2]) for s in sorted(jobs) for i in (0,1)]
 with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,args))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['pairs']==4*sum(map(len,jobs.values()))==ct['delegated']+ct['eligible']+ct['proof']
 dump(D/'PARITY97.json',dict(files=fs,counts=dict(ct),roots=sum(map(len,jobs.values())),binary=sha(NATIVE97),models=sha(D/'MODELS97.json'),source=sha(Path(__file__))))
 print('TOTAL_PARITY97',dict(ct),flush=True)
if __name__=='__main__':main()
