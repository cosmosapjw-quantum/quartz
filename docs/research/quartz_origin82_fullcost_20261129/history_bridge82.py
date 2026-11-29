"""Opt-in original Rust board-only root/history suffix evaluator protocol.
Independent Python plane reconstruction is checked before every actual NN call.
"""
from paths82 import D,ROOT,T,read,sha
import os,sys,time,json,collections
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',QUARTZ_NO_COMPILE='1')
from collect82 import Resident,load_eval,inputs,b,native58,outcome
from policy78 import program
import torch
import numpy as np
def planes(a,bb,p,recent):
 assert a&bb==0 and p in (-1,1) and len(recent)<=7 and len(set(recent))==len(recent)
 rank={m:i+1 for i,m in enumerate(reversed(recent))}
 x=np.zeros((17,49),np.float32)
 for m in range(49):
  color=1 if a>>m&1 else -1 if bb>>m&1 else 0
  if color:
   for t in range(rank.get(m,8)):x[2*t+int(color!=p),m]=1.
 if p==1:x[16]=1.
 return x.reshape(17,7,7)
def bitboards(h):
 return sum(1<<m for m in h[::2]),sum(1<<m for m in h[1::2])
class Bridge(Resident):
 def __init__(self,ev,bin):
  native58.T=T;super().__init__(ev,bin=bin);self.checked=0;self.deep=0;self.rows_checked=collections.Counter()
 @torch.inference_mode()
 def evaluate(self,r,h):
  a,bb,p=r['a'],r['b'],r['p'];recent=r['recent_moves'];aa,bbb=bitboards(h);rootmask=aa|bbb
  assert a&aa==aa and bb&bbb==bbb and a&bb==0
  depth=(a|bb).bit_count()-len(h);assert depth>=0 and len(recent)==min(7,depth)
  assert all(0<=m<49 and not (rootmask>>m&1) for m in recent)
  assert all(((a if p*(-1)**(len(recent)-i)==1 else bb)>>m)&1 for i,m in enumerate(recent))
  assert r['legal']==[i for i in range(49) if not (a|bb)>>i&1]
  features=np.asarray(r['features'],np.float32).reshape(17,7,7)
  assert np.array_equal(features,planes(a,bb,p,recent))
  logits,v=self.ev.model(torch.from_numpy(features).unsqueeze(0))
  # Original generic evaluator computes full-policy fp32 softmax before legal filtering.
  prob=torch.softmax(logits[0],dim=0)[r['legal']].to(torch.float64).numpy()
  prob=prob/prob.sum();value=float(v.item())
  assert np.isfinite(prob).all() and abs(prob.sum()-1)<1e-10 and -1<=value<=1
  self.checked+=1;self.deep+=int(depth>0);self.rows_checked[depth]+=1
  self.send(dict(cmd='k47_eval_reply',id=r['id'],a=a,b=bb,p=p,prior=prob.tolist(),value=value))
 def search82(self,h,name,arms,doc,ref,joint):
  q=name!='B32';self.send(dict(cmd='research_gomoku7_origin76' if q else 'research_gomoku7_k47',history=h,cap=16 if q else 32,quartz=q,cache=True,history_encoding=True,**({'allocation':3} if q else {})))
  e0=self.ev.rows;calls=0;prefix=None;c=None;start=time.perf_counter_ns()
  while True:
   r=self.read()
   if r.get('type')=='k47_eval':
    calls+=1;assert r['id']==calls;self.evaluate(r,h)
   elif r.get('type')=='origin76_prefix':
    assert q and prefix is None and r['history']==h and r['physical']==calls
    prefix=r;z=b.choose(prefix,doc,ref,b.config([],4,False),.5)
    c=program(z,arms[name],joint,.5)
    self.send(dict(cmd='origin76_choice',**{k:c[k] for k in ('visits','genes','anchor')}))
   else:break
  assert 'error' not in r,r
  assert r['history']==h and calls==self.ev.rows-e0==r['cache_receipt']['physical']
  rec=r['cache_receipt'];keys=[(a,bb,p,tuple(recent)) for a,bb,p,recent in rec['keys']]
  seen=set();hits=[]
  for i,key in enumerate(keys):
   if key in seen:hits.append(i)
   seen.add(key)
  assert len(seen)==calls and hits==rec['hit_indices'] and len(keys)==rec['logical']
  move=b.readout(r,c) if c is not None else r['move']
  assert move not in h and 0<=move<49
  if prefix is not None:assert move in prefix['safe'] and r['resident76']['prefix']==prefix
  return dict(move=move,nn=calls,logical=rec['logical'],hits=rec['hits'],wall_ns=time.perf_counter_ns()-start,kind=r['kind'],cap=r['cap'],decision=c)
