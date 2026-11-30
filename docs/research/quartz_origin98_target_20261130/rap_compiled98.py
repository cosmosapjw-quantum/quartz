"""Native post-Q64 targeted computation; physical calls include new child roots."""
from paths98 import *
import live95 as old
import time
def verify(a,q):
 z=a.get('target98')
 if z is None:
  assert a['NN_calls']==0;old.safe.verify(a,q);return
 b=dict(a,best=z['incumbent']);old.safe.verify(b,q)
 r=a['result'];bd={v[0]:(v[1],v[2]) for v in a['partial']['bounds']};inc=z['incumbent'];pri=r['candidates'][0][0];n={e['move']:e['n'] for e in r['edges']};p=dict(r['candidates']);d=old.rf.e.reach(r)
 pool=[m for m in p if m!=inc and bd[m][1]>-1 and bd[m][1]>bd[inc][0]]
 rival=max(pool,key=lambda m:(n.get(m,0),p[m],-m)) if pool else None
 cell=int(pri!=inc)+2*int(d is not None and d<=8)
 bm,sm=q['target98'];requested=rival is not None and bool(bm&(1<<cell))
 direct=bool(q.get('target98_direct') and requested and sm&(3<<(2*cell))==(3<<(2*cell)));buy=requested and not direct
 assert z.get('direct',False)==direct
 assert (z['rival'],z['cell'],z['buy'],z['prior'],z['distance'])==(rival,cell,buy,pri,d)
 assert z['buy_mask']==bm and z['switch_mask']==sm and z['n_inc']==n.get(inc,0) and z['n_rival']==(None if rival is None else n.get(rival,0))
 if buy:
  assert len(z['children'])==len(z['values'])==2
  for m,e,v in zip((inc,rival),z['children'],z['values']):
   assert 0<=e['nn']<=3 and 0<=e['visits']<=2
   if e['visits']:
    assert e['raw']==-sum(x['w'] for x in e['edges'])/e['visits']
    assert e['nn']==1+e['budget']['used_nn'] and e['visits']==e['budget']['visits']
   else:assert e['nn']==0
   assert v==max(bd[m][0],min(bd[m][1],e['raw']))
  pc=2*cell+int(z['values'][1]>z['values'][0]);sw=bool(sm&(1<<pc));assert z['post']==pc and z['switched']==sw and a['best']==(rival if sw else inc)
 else:
  assert not z['children'] and not z['values'] and z['switched']==direct and z['post'] is None and a['best']==(rival if direct else inc)
 assert z['extra_nn']==sum(c['nn'] for c in z['children'])<=6 and a['physical_nn']==a['NN_calls']+z['extra_nn']
def move(s,h,j,mask,direct=False):
 _,side,w=old.rf.e.replay(h,'freestyle');assert w is None
 q=dict(cmd='research_rapfi_k48',history=h.copy(),seed=old.rf.e.seed(j,len(h)),cap=64,horizons=None,lock=True,trace=False,budget88=True,target98=list(mask),target98_direct=direct)
 c=time.process_time_ns();t=time.perf_counter_ns();a=s.request(q);cpu=time.process_time_ns()-c+sum(a['cpu_ns']);wall=time.perf_counter_ns()-t
 assert 'error' not in a,a
 verify(a,q)
 return dict(move=a['best'],calls=a.get('physical_nn',a['NN_calls']),visits=a['visits'],side=side,history=h.copy(),route=a['cause'],cpu_ns=cpu,wall_ns=wall,receipt=a,request=q,probe=None)
def root_equal(q,a):
 r=q['receipt'];b=a['receipt'];t=r.get('target98');best=t['incumbent'] if t else r['best']
 assert best==a['move'] and r['NN_calls']==a['nn']
 for k in ('visits','cause','partial','result','original_move','replacement','cap','proof','probe'):
  if k=='partial' and r.get(k) is not None:
   def semantic(v):
    z=dict(v);z.pop('wall_ns',None);z['cold']=dict(z['cold']);z['cold'].pop('wall_ns',None);return z
   assert semantic(r[k])==semantic(b[k]),k
  else:assert r.get(k)==b.get(k),k
