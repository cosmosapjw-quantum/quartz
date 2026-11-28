from plan70 import D,T,P,ALL,read,sha
from eval70 import Resident,load_eval,select,allocation,operation
from audit70 import check_resident,core66,a
from collections import Counter
import json
def sem(r):
    return core66.sem({k:v for k,v in r.items() if k not in ('schema','resident70')})
def main():
    p=read(D/'PLAN.json');ct=Counter()
    for seed in ALL:
        ev=load_eval(seed);js=[j for j in p['roots'] if j['seed']==seed]
        assert js
        j=next((j for j in js if len(j['targets'])==2),js[0]);h=j['history']
        with Resident(ev,bin=T/'mcts_demo') as new,Resident(ev,bin=p['old_binary']) as old:
            for f in (lambda s:s.search(h,False),lambda s:s.early(h,4,1),lambda s:select(s,h),lambda s:allocation(s,h,3),lambda s:operation(s,h,5),lambda s:operation(s,h,6)):
                x=f(new);y=f(old);assert core66.sem(x)==core66.sem(y);ct['old_endpoint_parity']+=1
            for op in [0,*map(int,j['targets'])]:
                x,choice=new.resident(h,lambda pr:dict(op=op));y=allocation(old,h,3) if op==0 else operation(old,h,op)
                assert sem(x)==sem(y);pr=check_resident(h,x);assert pr is not None and pr['physical']==j['root_nn'];ct['resident_parity']+=1
                ct['resident_extra']+=x['actual_nn']-pr['physical']
            # certificate bypass on a known immediate four threat (black to move)
            hh=[0,8,1,9,2,16]
            x,c=new.resident(hh,lambda pr: (_ for _ in ()).throw(AssertionError('proof must bypass')))
            y=allocation(old,hh,3);assert c is None and sem(x)==sem(y) and x['actual_nn']==0;ct['proof_bypass']+=1
    out=dict(counts=dict(ct),old_binary=p['old_binary_sha256'],new_binary=sha(T/'mcts_demo'),native_audit=dict(a.CT))
    (T/'PARITY.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(out,flush=True)
if __name__=='__main__':main()
