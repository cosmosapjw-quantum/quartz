from paths89 import D,T,P87,P88,read
from data88 import rows
from collect89 import inputs,b,load_eval,native58
from bridge89 import PrefixResident
from kernel89 import check,m,sp
from early87 import action,should_go
from audit87 import check_early
import collections as C
def run():
 doc,ref,_=inputs();native58.T=T;ct=C.Counter()
 for seed in (101,41,211):
  ev=load_eval(seed)
  rs=[r for r in rows('TEST',P88) if r['seed']==seed][:6]
  with PrefixResident(ev,bin=T/'mcts_demo') as s,PrefixResident(ev,bin=T/'mcts_frozen88') as old:
   for r in rs:
    h=r['history']
    def cb(snap):
     a=action(m,snap,seed,sp,doc,ref,b);return bool(should_go(m,snap,seed,a,sp)),a
    x,dd=old.early(h,cb);y=s.native_geom(h,seed,cb)
    for z in (x,y):check_early(z,h)
    assert all(x[k]==y[k] for k in ('move','cap','visits','physical_nn','cache_receipt','prefix87','allocation65'))
    for snap,d in zip(y['prefix87']['trace'],y['geom89']['decisions']):
     z,a,go,v=check(snap,seed,doc,ref);assert (d['move'],d['go'])==(a,go)
     assert d['native']==(not z.fallback);ct['native' if d['native'] else 'fallback']+=1
    ct['cases']+=1;ct['nn']+=x['actual_nn']+y['actual_nn']
  assert ev.rows==s.checked+old.checked
 print('LIVE parity',dict(ct),flush=True)
if __name__=='__main__':run()
