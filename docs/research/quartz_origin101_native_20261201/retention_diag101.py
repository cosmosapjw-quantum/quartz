"""Origin101 same-state retention decomposition of authenticated Origin100 records."""
from pathlib import Path
import json,gzip,hashlib,collections,math,time
D=Path(__file__).resolve().parent;ROOT=D.parents[2]
OLD=ROOT.parent/'quartz_origin100_divergent_run_20261201'
OUT=ROOT.parent/'quartz_origin101_native_run_20261201'/'multi101'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def clamp(v,b):return max(b[0],min(b[1],v))
def interval(old,bounds,d):
 return [[clamp((d*w-2)/(d*n+2),b),clamp((d*w+2)/(d*n+2),b)] for (n,w),b in zip(old,bounds)]
def guard(old,bounds,d):
 z=interval(old,bounds,d);return z[0][0]-z[1][1]>1e-10
def readout(old,new,bounds,d,b,r):
 q=[clamp(ww/nn if d==1 else (d*w+ww-w)/(d*n+2),bd) for (n,w),(nn,ww),bd in zip(old,new,bounds)]
 return (r if q[1]>q[0] else b),q
def main():
 t=time.monotonic();OUT.mkdir(parents=True,exist_ok=True)
 sources=sorted(OLD.glob('MULTI100_*.jsonl.gz'))+sorted((OLD/'evidence').glob('RAPFI100_*.jsonl.gz'))
 contexts={};counts=collections.Counter();runtime=collections.defaultdict(collections.Counter)
 for f in sources:
  lane=f.name[len('MULTI100_'):-len('.jsonl.gz')] if f.name.startswith('MULTI100_') else 'rapfi'
  with gzip.open(f,'rt') as h:
   for lineno,line in enumerate(h,1):
    row=json.loads(line);job=row['job']
    if row.get('kind')=='root':
     rs=[(a,r,job['h'],None) for a,r in row['arms'].items()]
    else:
     rs=[(x['arm'],x['receipt'],x.get('h',x.get('history')),x) for x in row['rows']]
     runtime[lane]['games']+=1;runtime[lane]['moves']+=len(rs)
    for arm,r,hist,x in rs:
     if x is not None:
      runtime[lane]['calls']+=r.get('calls',r.get('physical_nn',r.get('NN_calls',0)))
      runtime[lane]['wall_ns']+=x.get('wall_ns',r.get('wall_ns',0))
      runtime[lane]['cpu_ns']+=x.get('cpu_ns',sum(r.get(z,0) for z in ['python_cpu_ns','rust_cpu_ns','external_cpu_ns']))
     keyname='resident100' if 'resident100' in r else 'resident99' if 'resident99' in r else None
     if not keyname:continue
     z=r[keyname]
     if z.get('mode')==4:continue
     counts['raw_receipts']+=1
     old=z['old'];bounds=z['bounds'];b,rv=z['incumbent'],z['rival']
     assert len(old)==len(bounds)==2 and b!=rv
     assert all(n>=0 and abs(w)<=n+1e-8 for n,w in old)
     d=z.get('delta',1.)
     if keyname=='resident100' or z.get('mode')==3:
      assert bool(z['skipped'])==guard(old,bounds,d)
     # Seed+history identifies actual same fresh-root search, while pair/old state
     # additionally prevents conflating differently initialized root contexts.
     ident=dict(lane=lane,fen=job.get('fen'),history=hist,seed=r.get('seed',job.get('seed')),
                old=old,bounds=bounds,incumbent=b,rival=rv)
     key=hashlib.sha256(js(ident).encode()).hexdigest()
     a=contexts.setdefault(key,dict(identity=ident,records=[]))
     a['records'].append(dict(arm=arm,delta=d,skipped=z['skipped'],new=z['new'],extra=z['extra'],
       source=f.name,line=lineno,kind=row.get('kind','game'),family=job.get('family',job['id'])))
 result=[];summary=collections.defaultdict(collections.Counter)
 for key,ct in sorted(contexts.items()):
  z=ct['identity'];old,bounds=z['old'],z['bounds'];b,rv=z['incumbent'],z['rival']
  g1,g5=guard(old,bounds,1.),guard(old,bounds,.5)
  assert not g5 or g1
  sd=summary[z['lane']];sd['contexts']+=1;sd['guard1']+=g1;sd['guard50']+=g5;sd['guard1_only']+=g1 and not g5
  paid=[x for x in ct['records'] if not x['skipped']]
  newsets={js(x['new']) for x in paid}
  # Root tree is recreated with the same seed/history; actual forced backup
  # statistics must agree before any counterfactual readout is called matched.
  assert len(newsets)<=1,(key,newsets)
  a=dict(context=key,**z,guard1=g1,guard50=g5,source_records=len(ct['records']),
         same_forced_statistics=True,paid_observed=bool(paid),family_ids=sorted({str(x['family']) for x in ct['records']}))
  if paid:
   new=paid[0]['new'];extra=paid[0]['extra']
   assert all(nn==n+2 and abs(ww-w)<=2+1e-8 for (n,w),(nn,ww) in zip(old,new))
   m1,q1=readout(old,new,bounds,1.,b,rv);m5,q5=readout(old,new,bounds,.5,b,rv)
   a.update(new=new,actual_extra_calls=extra,pooled_readout=m1,half_readout=m5,pooled_values=q1,half_values=q5,
            hybrid_readout=b if g1 else m5,pooled_guard_policy=b if g1 else m1)
   sd['paid_observed']+=1;sd['same_stats_readout_difference']+=m1!=m5
   sd['hybrid_vs_pooled_recommendation_difference']+=not g1 and m1!=m5
   sd['half_paid_but_pooled_guard_skips']+=g1 and not g5
   sd['observed_calls_avoided_vs_half_at_same_state']+=extra if g1 and not g5 else 0
   sd['half_readout_differs_in_pooled_certified_state']+=g1 and m5!=b
  result.append(a)
 raw=OUT/'retention_rows101.jsonl';raw.write_text(''.join(js(x)+'\n' for x in result))
 report=dict(schema='retention_diag101_v1',status='PASS',source_sha256={str(p):sha(p) for p in sources},
  script_sha256=sha(Path(__file__)),rows=str(raw),rows_sha256=sha(raw),counts=dict(counts),
  unique_contexts=len(result),by_lane={k:dict(v) for k,v in summary.items()},historical_runtime={k:dict(v) for k,v in runtime.items()},
  constructive_lemma='For |w|<=n,k>0 and fixed monotone clamps, L_delta nondecreasing and U_delta nonincreasing; guard eligibility nondecreasing in delta.',
  proposed_mutation='GUARD1_READ50: if fixed pooled guard certifies b, stop with b; otherwise identical two+two forced backups and delta=.5 readout.',
  scope='Same-context sufficient-statistic replay, zero new engine calls. Policy combines pooled guard with half readout; no claim that skipped half readout is invariant. Retrospective diagnostic, not new strength evidence.',
  elapsed_s=time.monotonic()-t)
 (D/'RETENTION_DIAG101.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k not in ['source_sha256']},sort_keys=True))
if __name__=='__main__':main()
