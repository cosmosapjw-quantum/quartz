"""Single-worker interleaved timing, matched fresh-state outcomes; no tuning."""
from paths96 import *
from native96 import *
from arena96 import check
from data95 import lines
import random,gzip,collections as C,statistics,numpy as np
def main():
 p,mods,m,rp,hm,fz=check();l=read(D/'ARENA_LOCK.json');rootsets=C.defaultdict(set)
 for f in l['files']:
  if f['lane']!='NN':continue
  path=RUN/f['file'];assert sha(path)==f['sha256']
  for g in lines(path):
   a=g['arm']
   if a not in ('M3_NATIVE','O02_NATIVE'):continue
   for r in g['rows']:
    if r['arm']==a:rootsets[(g['seed'],a.removesuffix('_NATIVE'),'paid' if r['calls'] else 'proof')].add(tuple(r['history']))
 rng=random.Random(202611309608);jobs=[]
 for (seed,name,route),ss in sorted(rootsets.items()):
  seq=sorted(ss,key=lambda h:hashlib.sha256(json.dumps(h).encode()).hexdigest())[:16]
  jobs.extend(dict(seed=seed,name=name,route=route,history=list(h)) for h in seq)
 # Exact deterministic sample specified before timing; each pair order randomized.
 dump(RUN/'TIMING_PLAN.json',dict(jobs=jobs,arena=sha(D/'ARENA_LOCK.json'),repeats=3,seed=202611309608,scope='up to 16 unique arena roots per seed/policy/paid-or-proof; serial worker, not idle-host guarantee'))
 f=RUN/'TIMING.jsonl.gz';assert not f.exists();ct=C.Counter()
 with gzip.open(f,'wt',compresslevel=3) as out:
  for seed in sorted(map(int,p['models'])):
   ev=old.load_eval(seed);ctx=old.nn_setup();js=[j for j in jobs if j['seed']==seed];rng.shuffle(js)
   with Resident96(ev,bin=NATIVE96) as s,old.SequentialResident(ev,bin=old.NATIVE) as ref:
    def query(j,arm):
     h=j['history'];name=j['name'];mod=mods[name]
     if arm=='native':
      q=s.option96(h,seed,name,ctx,mod,False);r=dict(move=q['move'],calls=q['actual_nn'],visits=q['visits'],cap=q['cap'],route=q['kind'],cpu_ns=q['cpu_ns'],wall_ns=q['wall_ns'],wire_bytes=q['wire_bytes'],request_bytes=q['request_bytes'])
     else:
      z=old.nn_move(ref,h,'OPTIONS',seed,ctx,dict(m,nn=mod));r={k:z[k] for k in ('move','calls','visits','cap','route','cpu_ns','wall_ns')};r.update({k:z['receipt'][k] for k in ('wire_bytes','request_bytes')})
     ct['queries']+=1;ct['calls']+=r['calls'];return r
    # Warm both resident paths, using a paid root, so the model table is initialized.
    w=next(j for j in js if j['route']=='paid')
    for a in ('native','reference'):
     z=query(w,a);ct['warmup_queries']+=1;ct['warmup_calls']+=z['calls']
    for j in js:
     for rep in range(3):
      order=['native','reference'];rng.shuffle(order);z={a:query(j,a) for a in order}
      assert all(z['native'][k]==z['reference'][k] for k in ('move','calls','visits','cap','route'))
      assert bool(z['native']['calls'])==(j['route']=='paid')
      out.write(json.dumps(dict(job=j,rep=rep,order=order,arms=z),separators=(',',':'))+'\n')
    assert ev.rows==s.checked+ref.checked
  out.flush()
 rows=list(lines(f));assert len(rows)==3*len(jobs)
 sums={}
 for name in ('M3','O02'):
  for route in ('paid','proof','all'):
   v=[r for r in rows if r['job']['name']==name and (r['job']['route']==route or route=='all')];z={}
   for arm in ('reference','native'):
    a=[r['arms'][arm] for r in v];z[arm]={k:statistics.mean(r[k] for r in a) for k in ('cpu_ns','wall_ns','wire_bytes','request_bytes')}
    for k in ('cpu_ns','wall_ns'):z[arm]['median_'+k]=statistics.median(r[k] for r in a);z[arm]['p95_'+k]=float(np.quantile([r[k] for r in a],.95))
   sums[name+':'+route]=dict(pairs=len(v),arms=z,cpu_ratio=z['native']['cpu_ns']/z['reference']['cpu_ns'],wall_ratio=z['native']['wall_ns']/z['reference']['wall_ns'],wire_ratio=z['native']['wire_bytes']/z['reference']['wire_bytes'])
 dump(D/'TIMING96.json',dict(plan=sha(RUN/'TIMING_PLAN.json'),raw=sha(f),counts=dict(ct),summary=sums,scope='descriptive serial paired timing; includes IPC and Python evaluator, excludes offline audit; host not reserved; selected roots balanced not game distribution'))
 print('TIMING',dict(ct),[(k,v['pairs'],round(v['cpu_ratio'],4),round(v['wall_ratio'],4),round(v['wire_ratio'],4)) for k,v in sums.items()],flush=True)
if __name__=='__main__':main()
