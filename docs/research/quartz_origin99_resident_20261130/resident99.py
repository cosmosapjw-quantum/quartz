from paths99 import *
import live95 as old,rap_compiled98 as prev
import time,math
RAP=RUN/'mcts_native99'
MULTI=RUN/'quartz_multigame_resident99'
def stat(s,a):
 e=next((e for e in s['edges'] if e['move']==a),None)
 return [0,0.] if e is None else [e['n'],e['w']]
def close(a,b):return abs(a-b)<1e-9
def verify(z,before,mode,bounds,move,base_calls,physical):
 b,r=z['incumbent'],z['rival'];assert b!=r
 assert z['mode']==mode and z['bounds']==bounds
 old=[stat(before,b),stat(before,r)];assert old==z['old']
 clip=lambda x,j:max(bounds[j][0],min(bounds[j][1],x))
 intervals=[[clip((w-2)/(n+2),i),clip((w+2)/(n+2),i)] for i,(n,w) in enumerate(old)]
 assert all(close(a,b) for x,y in zip(intervals,z['intervals']) for a,b in zip(x,y))
 skip=mode==3 and intervals[0][0]-intervals[1][1]>1e-10
 assert z['skipped']==skip
 a=z['after'];assert a['candidates']==before['candidates']
 assert a['root_n']==before['root_n']+(0 if skip else 4)
 assert physical==base_calls+z['extra'] and a['evaluator_calls']==physical and 0<=z['extra']<=4
 new=[stat(a,b),stat(a,r)];assert new==z['new']
 if skip:assert a==before and z['chosen']==b and z['extra']==0 and not z['blocks']
 elif mode==4:assert z['chosen']==a['best'] and len(z['blocks'])==1
 else:
  for m,p in before['candidates']:
   n,w=stat(before,m);nn,ww=stat(a,m)
   if m in (b,r):assert nn==n+2 and abs(ww-w)<=2+1e-10
   else:assert (nn,ww)==(n,w)
  vals=[clip((nnw-w)/2 if mode==1 else nnw/nn,i) for i,((n,w),(nn,nnw)) in enumerate(zip(old,new))]
  assert all(close(x,y) for x,y in zip(vals,z['values'])) and z['chosen']==(r if vals[1]>vals[0] else b)
  assert [x['move'] for x in z['blocks']]==[b,r] and sum(x['calls'] for x in z['blocks'])==z['extra']
  assert all(x['visits']==2 for x in z['blocks'])
 if mode!=4:assert move==z['chosen']
def verify_rap(a,q):
 z=a.get('resident99')
 if not z:
  assert a['NN_calls']==0;old.safe.verify(a,q);return
 b=dict(a,best=z['incumbent']);old.safe.verify(b,q)
 r=a['result'];bd={v[0]:v[1:] for v in a['partial']['bounds']};inc=z['incumbent'];pri=r['candidates'][0][0];n={e['move']:e['n'] for e in r['edges']};p=dict(r['candidates']);d=old.rf.e.reach(r)
 pool=[m for m in p if m!=inc and bd[m][1]>-1 and bd[m][1]>bd[inc][0]]
 rival=max(pool,key=lambda m:(n.get(m,0),p[m],-m)) if pool else None
 cell=int(pri!=inc)+2*int(d is not None and d<=8)
 mode,mask=q['target99'];assert z['mode']==mode and z['mask']==mask and z['cell']==cell and z['rival']==rival and z['played']==a['best']
 active=rival is not None and bool(mask&(1<<cell))
 if not active:
  assert z['inactive'] and a['physical_nn']==a['NN_calls'] and a['best']==inc;return
 verify(z,r,mode,[bd[inc],bd[rival]],a['best'],a['NN_calls'],a['physical_nn'])
 assert a['best'] in p and bd[a['best']][1]>-1
def rap_move(s,h,j,mode,mask=15):
 _,side,w=old.rf.e.replay(h,'freestyle');assert w is None
 q=dict(cmd='research_rapfi_k48',history=h.copy(),seed=old.rf.e.seed(j,len(h)),cap=64,horizons=None,lock=True,trace=False,budget88=True,target99=[mode,mask])
 c=time.process_time_ns();t=time.perf_counter_ns();a=s.request(q);cpu=time.process_time_ns()-c+sum(a['cpu_ns']);wall=time.perf_counter_ns()-t
 assert 'error' not in a,a
 verify_rap(a,q)
 return dict(move=a['best'],calls=a.get('physical_nn',a['NN_calls']),visits=a['visits'],side=side,history=h.copy(),route=a['cause'],cpu_ns=cpu,wall_ns=wall,receipt=a,request=q,probe=None)
def root_equal(q,a):
 r=q['receipt'];b=a['receipt'];z=r.get('resident99');best=z['incumbent'] if z else r['best']
 assert best==a['move'] and r['NN_calls']==a['nn']
 for k in ('visits','cause','partial','result','original_move','replacement','cap','proof','probe'):
  if k=='partial' and r.get(k) is not None:
   def sem(v):
    z=dict(v);z.pop('wall_ns',None);z['cold']=dict(z['cold']);z['cold'].pop('wall_ns',None);return z
   assert sem(r[k])==sem(b[k]),k
  else:assert r.get(k)==b.get(k),k
