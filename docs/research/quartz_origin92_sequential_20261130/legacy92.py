"""Targeted actual evaluator regression of existing opt-in and baseline modes."""
from paths92 import *
from common92 import setup,search,load_eval
from bridge91 import TeacherResident
from bridge92 import SequentialResident
import collections as C,json
def main():
 ctx=setup();live=read(D/'LIVE92.json');ct=C.Counter();rows=[]
 for seed in ctx['plan']['seeds']:
  ev=load_eval(seed);chosen=[];seen=set()
  for r in live['rows']:
   if r['seed']!=seed:continue
   key=(r['kind'],r['k'],r.get('trace',{}).get('active',False))
   if key in seen:continue
   seen.add(key);chosen.append(r['history'])
  with TeacherResident(ev,bin=T/'mcts_frozen91') as a,SequentialResident(ev) as b:
   e0=ev.rows;total=0
   for h in chosen:
    for name in ('COMPACT_GEOM','COMPACT_T','B32'):
     u=search(a,h,name,seed,ctx);v=search(b,h,name,seed,ctx)
     for k in ('history','played','kind','cap','actual_nn','cache_receipt','votes','proof','nn','visits','terminal_leaves','prefix87','geom89','teacher91'):
      assert u.get(k)==v.get(k),(name,h,k)
     ct['comparisons']+=1;ct[name]+=1;total+=u['actual_nn']+v['actual_nn'];rows.append(dict(seed=seed,history=h,arm=name,physical=u['actual_nn']+v['actual_nn'],cap=u['cap']))
   assert ev.rows-e0==total
   ct['physical']+=total
 z=dict(counts=dict(ct),rows=rows,frozen=sha(T/'mcts_frozen91'),new=sha(T/'mcts_native92'))
 (D/'LEGACY92.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('LEGACY92 PASS',ct)
if __name__=='__main__':main()
