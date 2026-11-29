"""Actual checkpoint parity: frozen89/full90/compact90/Python E13."""
from paths90 import D,T,P89,read,sha
from common90 import frozen_inputs,load_eval,search
from bridge90 import CompactResident
import gzip,json,collections as C
TIMES={'cpu_ns','wall_ns','whole_ns','proof_ns','extra_cpu_ns','extra_wall_ns','wire_bytes','request_bytes'}
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k not in TIMES}
 if isinstance(x,list):return list(map(clean,x))
 return x
def compact_view(r):
 r=clean(r);r.pop('partial',None);r.pop('allocation65',None);r.pop('compact90',None)
 if 'prefix87' in r:
  z=r['prefix87'];dd=r['geom89']['decisions']
  if 'paths' not in z:z['paths']=z['trace'][-1]['paths']
  if len(z['trace'])==len(dd):z['trace']=[s for s,d in zip(z['trace'],dd) if not d['native']]
 return r
def fixtures(seed,p):
 hs=[j['opening'] for j in p['jobs'][:4]]+[[0,8,25,40]];bins=C.Counter()
 for path in sorted((T.parent/'quartz_origin89_native_run_20261130').glob(f'ARENA_{seed}_*.jsonl.gz')):
  with gzip.open(path,'rt') as f:
   for line in f:
    g=json.loads(line)['NATIVE_GEOM']
    for r in g['rows']:
     if r['arm']!='Q':continue
     key=(r['kind'],r['cap'])
     if bins[key]<3:hs.append(r['history']);bins[key]+=1
    if len(hs)>=20:break
  if len(hs)>=20:break
 seen=set();out=[]
 for h in hs:
  if tuple(h) not in seen:seen.add(tuple(h));out.append(h)
 return out
def main():
 ctx=frozen_inputs();ct=C.Counter();rows=[]
 for seed in ctx['plan']['seeds']:
  ev=load_eval(seed)
  with CompactResident(ev,bin=T/'mcts_full89') as old,CompactResident(ev) as new:
   for h in fixtures(seed,ctx['plan']):
    before=ev.rows
    a=search(old,h,'NATIVE_GEOM',seed,ctx)
    b=search(new,h,'NATIVE_GEOM',seed,ctx)
    c=search(new,h,'COMPACT_GEOM',seed,ctx)
    d=search(new,h,'GEOM',seed,ctx)
    assert clean(a)==clean(b),(seed,h,'frozen-vs-new')
    assert compact_view(b)==compact_view(c),(seed,h,'full-vs-compact')
    py=clean(d);nat=clean(b);nat.pop('geom89',None)
    assert nat==py,(seed,h,'native-vs-python')
    assert ev.rows-before==sum(r['actual_nn'] for r in (a,b,c,d))
    ct['roots']+=1;ct['physical']+=ev.rows-before;ct['native']+=int('geom89' in b)
    ct['full_bytes']+=b['wire_bytes'];ct['compact_bytes']+=c['wire_bytes']
    ct[b['kind']]+=1
    rows.append(dict(seed=seed,history=h,kind=b['kind'],cap=b['cap'],nn=b['actual_nn'],
     full_bytes=b['wire_bytes'],compact_bytes=c['wire_bytes']))
 z=dict(counts=dict(ct),rows=rows,binary=sha(T/'mcts_demo'),frozen=sha(T/'mcts_full89'),
  source=sha(D/'live90.py'),bridge=sha(D/'bridge90.py'),claim='exact tested root semantics and physical calls; no speed inference from byte size')
 (D/'LIVE90.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
 print(json.dumps(z['counts'],sort_keys=True))
if __name__=='__main__':main()
