from paths92 import *
from common91 import setup as old_setup,search as old_search,cont as fixed_cont,load_eval,outcome,b,teacher_gate
from common90 import root_choices
from selector89 import base
from early87 import STAGES,gate_x
import time
def setup():
 p=read(D/'PLAN92.json');ctx=old_setup()
 for f,h in p['refs'].items():assert sha(ROOT/f)==h
 assert p['frozen_binary']==sha(T/'mcts_frozen91')
 ctx['plan']=p;return ctx
def base_decision(snap,seed,ctx):return base(snap,seed,ctx['doc'],ctx['ref'],b)
def search(s,h,name,seed,ctx,model=None):
 t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(s.clock);records=[]
 if name=='PROBE1':
  def cb(x):
   go,a=base_decision(x,seed,ctx)
   return (True if x['k']==0 else False if x['k']==1 else go),a
  r,dd=s.early(h,cb);r['played']=r['move']
 elif model is not None and name in model['candidates']:
  from policy92 import callback
  state=dict(active=False,prev=None);g=model['candidates'][name]
  def cb(x):
   go,a,z=callback(g,x,seed,ctx,state);records.append(z);return go,a
  r,dd=s.early(h,cb);r['played']=r['move'];r['seq92_python']=records
 elif name in ('NATIVE_SEQ','COMPACT_SEQ'):
  from policy92 import callback,native_config
  g=model['candidates'][model['native_arm']]
  def cb(x):
   state=dict(x['seq92_state']);go,a,z=callback(g,x,seed,ctx,state);return go,a,state,z
  r=s.sequential(h,seed,native_config(g),cb,compact=name=='COMPACT_SEQ');r['played']=r['move']
 else:r=old_search(s,h,name,seed,ctx)
 assert r['history']==h and r['played'] not in h
 r['cpu_ns']=time.process_time_ns()-c+time.clock_gettime_ns(s.clock)-clk;r['wall_ns']=time.perf_counter_ns()-t
 return r
def play(s,ev,h,color,name,seed,ctx,model=None):
 h=h.copy();rows=[];e0=ev.rows
 while outcome(h) is None:
  side=1-2*(len(h)%2);own=side==color;r=search(s,h,name if own else 'B32',seed,ctx,model)
  r.update(arm='Q' if own else 'B',player=side,ply=len(h));rows.append(r);h.append(r['played'])
 w=outcome(h);n=sum(x['actual_nn'] for x in rows);assert ev.rows-e0==n
 return dict(policy=name,color=color,seed=seed,history=h,rows=rows,winner=w,payoff=color*w,score2=1+color*w,nn=n,own_nn=sum(r['actual_nn'] for r in rows if r['arm']=='Q'))
def stage_reads(ss,seed,ctx):
 out={};prev=None
 for k in STAGES:
  snap=ss[str(k)];go,a=base_decision(snap,seed,ctx)
  assert a in snap['safe'] and (prev is None or prev in snap['safe'])
  out[str(k)]=dict(a=int(a),go=bool(go),nn=snap['physical'],prev=prev)
  prev=int(a)
 return out
def initial_stop(rd):
 return next(k for k in STAGES if not rd[str(k)]['go'])
def full_teacher(ss,seed,ctx):return root_choices(ss,seed,ctx)['FULL_G']
