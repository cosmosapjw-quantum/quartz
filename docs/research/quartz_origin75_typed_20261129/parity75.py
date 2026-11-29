from plan75 import D,T,P,ALL,read,sha
from eval75 import Resident,OldResident,load_eval,select,allocation
from audit75 import core66,check_native
from collections import Counter
import json
def normalize(r):
 z={k:v for k,v in r.items() if k not in ('schema','resident72','resident75','typed75')}
 if 'allocation65' in z:z['allocation65']=dict(z['allocation65'],mode=3)
 return core66.sem(z)
def main():
 p=read(D/'PLAN.json');ct=Counter()
 for seed in ALL:
  ev=load_eval(seed);j=next(j for j in p['roots'] if j['seed']==seed);h=j['history']
  with Resident(ev,bin=T/'mcts_demo') as new,OldResident(ev,bin=p['old_binary']) as old,OldResident(ev,bin=T/'mcts_demo') as legacy:
   for f in (lambda s:s.search(h,False),lambda s:select(s,h),lambda s:allocation(s,h,3),lambda s:s.resident(h,lambda p:dict(op=7))[0]):
    assert core66.sem(f(legacy))==core66.sem(f(old));ct['old_endpoint_parity']+=1
   r,_=new.resident(h,lambda p:dict(op=0));x,_=old.resident(h,lambda p:dict(op=0));assert normalize(r)==normalize(x);assert dict(r['resident75']['prefix'],type='origin72_prefix')==x['resident72']['prefix'];check_native(h,r);ct['stop_parity']+=1
   for op in (2,3):
    r,_=new.resident(h,lambda p:dict(op=op));x,_=old.resident(h,lambda p:dict(op=op+3));assert normalize(r)==normalize(x);check_native(h,r);ct['single_parity']+=1
    q,_=new.resident(h,lambda p:dict(op=op+3));check_native(h,q);assert q['allocation65']['steps'][:5]==r['allocation65']['steps'] and q['typed75']['paths'][:5]==r['typed75']['paths'];ct['double_prefix_parity']+=1
   h0=[0,8,1,9,2,16];r,c=new.resident(h0,lambda p:(_ for _ in ()).throw(AssertionError('certificate bypass')))
   x,c0=old.resident(h0,lambda p:(_ for _ in ()).throw(AssertionError('certificate bypass')))
   assert c is None and c0 is None and normalize(r)==normalize(x) and r['actual_nn']==0;ct['proof_bypass']+=1
 (T/'PARITY.json').write_text(json.dumps(dict(counts=dict(ct),new_binary=sha(T/'mcts_demo'),old_binary=p['old_binary_sha256']),indent=2,sort_keys=True)+'\n');print(dict(ct))
if __name__=='__main__':main()
