from paths87 import D,T,read
from data83 import raw
from collect87 import load_eval,inputs,native58,b
from bridge87 import PrefixResident
from early87 import context,features,support,clean,fit_stage
from audit83 import receipt
import numpy as np
def main():
 r=next(iter(raw(T/'SMOKE_101_0.jsonl.gz')))['roots'][0];seed=r['seed'];h=r['history'];ev=load_eval(seed);doc,ref,joint=inputs();nn=0
 with PrefixResident(ev,bin=T/'mcts_demo') as s:
  for k in (0,1,2,4):
   z,d=s.early(h,lambda x:(x['k']<k,x['incumbent']))
   assert z['prefix87']['trace']==r['early']['prefix87']['trace'][:len(d)]
   assert z['actual_nn']==r['stages'][str(k)]['physical'] and z['actual_nn']==1+k
   receipt(z,h);nn+=z['actual_nn']
   for a in support(r['stages'][str(k)]):
    x=features(r['stages'][str(k)],a,seed,['CORE','INFO','GEOMETRY','SEED']);assert len(x)==42 and np.isfinite(x).all()
 with PrefixResident(ev,bin=T/'mcts_frozen86') as s:
  from collect87 import qsearch
  z,c,m=qsearch(s,h,read(D/'PLAN87.json')['arms'],'C0',doc,ref,joint)
  assert z['resident76']['prefix']==clean(r['stages']['4']) and z['resident76']['paths']==r['stages']['4']['paths'] and z['cache_receipt']==r['early']['cache_receipt'];receipt(z,h);nn+=z['actual_nn']
 assert nn==ev.rows
 print('ACTUAL NN stop0/1/2/4 and old prefix parity',nn,'calls PASS')
if __name__=='__main__':main()
