from plan72 import D,T,P,ALL,read,sha
from eval72 import Resident,OldResident,load_eval,select,allocation
from audit72 import check_native,core66,a
from collections import Counter
import json
def sem(r):return core66.sem({k:v for k,v in r.items() if k not in ('schema','resident70','resident72')})
def main():
 p=read(D/'PLAN.json');ct=Counter()
 for seed in ALL:
  ev=load_eval(seed);j=next(j for j in p['roots'] if j['seed']==seed);h=j['history']
  with Resident(ev,bin=T/'mcts_demo') as new,OldResident(ev,bin=p['old_binary']) as old:
   for f in (lambda s:s.search(h,False),lambda s:select(s,h),lambda s:allocation(s,h,3)):
    assert core66.sem(f(new))==core66.sem(f(old));ct['old_endpoint_parity']+=1
   r,c=new.resident(h,lambda p:dict(op=0));x,c0=old.resident(h,lambda p:dict(op=0));assert sem(r)==sem(x);check_native(h,r);ct['stop_parity']+=1
   for op in (5,6):
    r,c=new.resident(h,lambda p:dict(op=op));x,c0=old.resident(h,lambda p:dict(op=op))
    assert sem({k:v for k,v in r.items() if k!='operation66'})==sem({k:v for k,v in x.items() if k!='operation66'});check_native(h,r);ct['single_parity']+=1
    q,c=new.resident(h,lambda p:dict(op=op+2));check_native(h,q);assert q['allocation65']['steps'][:5]==r['allocation65']['steps'] and q['resident72']['schedule'][-1]==r['resident72']['prefix']['incumbent'];ct['pair_prefix_parity']+=1
   h0=[0,8,1,9,2,16];r,c=new.resident(h0,lambda p:(_ for _ in ()).throw(AssertionError('certificate must bypass')))
   x,c0=old.resident(h0,lambda p:(_ for _ in ()).throw(AssertionError('certificate must bypass')))
   assert c is None and c0 is None and sem(r)==sem(x) and r['actual_nn']==0;ct['proof_bypass']+=1
 (T/'PARITY.json').write_text(json.dumps(dict(counts=dict(ct),new_binary=sha(T/'mcts_demo'),old_binary=p['old_binary_sha256']),indent=2,sort_keys=True)+'\n');print(dict(ct))
if __name__=='__main__':main()
