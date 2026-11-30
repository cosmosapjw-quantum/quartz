"""Execute the frozen options policy on native MCTS resident, never replay future snapshots."""
from paths95 import *
from options95 import Controller,prior,predict
from common94 import setup as nn_setup,search as incumbent_search,load_eval,outcome
from common92 import base_decision
from bridge92 import SequentialResident
import rapfi94 as rf
import rapfi94_safe as safe
import time
def load():
 p=read(D/'PLAN95.json');m=read(D/'MODEL95.json')
 assert m['plan']==sha(D/'PLAN95.json') and m['options']==sha(D/'options95.py') and m['fit']==sha(D/'FIT95.json') and m['mathharness']==sha(D/'WEIGHTS_FREEZE95.json')
 assert sha(NATIVE)==p['nn_binary']
 for v in p['models'].values():assert sha(v['path'])==v['sha256']
 r=rf.setup();assert r['binary_sha256']==p['rapfi_binary'] and r['assets']==p['rapfi_assets']
 return p,m,r
def nn_move(s,h,arm,seed,ctx,m):
 assert outcome(h) is None
 t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(s.clock);n=s.ev.rows
 trace=[]
 if arm in ('B32','COMPACT_GEOM'):
  z=incumbent_search(s,h,arm,seed,ctx);move=z['played']
 else:
  if arm=='SAFE_PRIOR0':
   def cb(x):return False,int(prior(x))
  elif arm=='OPTIONS':
   ctrl=Controller(m['nn'],seed,lambda x,y:base_decision(x,y,ctx));cb=ctrl
  else:raise ValueError(arm)
  z,_=s.early(h,cb);move=z['move']
  if arm=='OPTIONS':
   trace=ctrl.trace
   if trace:assert trace[-1]['move']==move and not trace[-1]['go'] and trace[-1]['k']==z['cap']
   else:assert z['actual_nn']==0
 calls=z['actual_nn'];assert s.ev.rows-n==calls and move not in h
 assert z['history']==h
 return dict(move=int(move),calls=calls,visits=z.get('visits',0),cap=z['cap'],route=z['kind'],arm=arm,history=h.copy(),cpu_ns=time.process_time_ns()-c+time.clock_gettime_ns(s.clock)-clk,wall_ns=time.perf_counter_ns()-t,trace=trace,receipt=z)
def nn_game(s,j,seed,color,arm,ctx,m):
 h=j['opening'].copy();rows=[];n=s.ev.rows
 while outcome(h) is None:
  p=1-2*(len(h)%2);a=arm if p==color else 'B32';v=nn_move(s,h,a,seed,ctx,m);v['side']=p;rows.append(v);h.append(v['move'])
 w=outcome(h);assert sum(x['calls'] for x in rows)==s.ev.rows-n
 return dict(job=j,seed=seed,color=color,arm=arm,history=h,winner=w,rows=rows)
def rap_gate(m,pre):
 return predict(m['model'],safe.x(pre),price=m['price'],gate=m['gate'])>0.
def rap_move(s,h,j,arm,m):
 own=arm!='B128';mode='PROBE_LEARN' if arm=='OPTIONS' else ('Q64' if not own else arm)
 # Existing repaired receipt wrapper; only replace the mathematical gate, per process.
 safe.gate=rap_gate
 z=safe.execute(s,h,j,own,mode,m['rapfi']);assert z['request']['history']==h and z['receipt']['history']==h
 return dict(move=z['move'],calls=z['nn'],visits=z['visits'],arm=arm,history=h.copy(),side=z['player'],route=z['receipt']['cause'],cpu_ns=z['cpu_ns'],wall_ns=z['wall_ns'],probe=z['probe94'],receipt=z['receipt'],request=z['request'])
def rap_game(s,j,color,arm,m):
 h=j['opening'].copy();rr=[]
 while True:
  _,side,w=rf.e.replay(h,'freestyle')
  if w is not None:break
  a=arm if side==color else 'B128';z=rap_move(s,h,j,a,m);assert z['side']==side and z['move'] not in h
  rr.append(z);h.append(z['move'])
 return dict(job=j,color=color,arm=arm,history=h,winner=w,rows=rr)
