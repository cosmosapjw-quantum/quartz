from paths91 import *
from common90 import frozen_inputs as old_inputs,search as old_search,root_choices,old_choice,load_eval,outcome,b
from selector89 import base,callback as old_callback,score as teacher_score
from early87 import STAGES
import time,json
def setup():
 p=read(D/'PLAN91.json');ctx=old_inputs()
 for f,h in p['refs'].items():assert sha(ROOT/f)==h
 ctx['plan']=p
 g=read(D/'GA91.json')
 for x in g['children']:ctx['arms'][x['id']]=dict(genes=x['genes'],adaptive=True,mode='ORIGINAL',target=8)
 ctx['children91']=[x['id'] for x in g['children']]
 return ctx
def teacher_gate(snap,seed,a,ctx):
 g=ctx['old']['grammars'][ctx['old']['aliases']['FULL_G']]
 z=teacher_score(g['model'],snap,seed,a,g['spec'])
 return 0. if z is None else float(z['gain'])
def search(s,h,name,seed,ctx,model=None):
 t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(s.clock)
 if name in ('NATIVE_T','COMPACT_T'):
  g=ctx['old']['grammars'][ctx['old']['aliases']['FULL_G']]
  def cb(x):
   st=dict(rescue=x['rescued91']);go,a,_,_=old_callback(x,seed,g['spec'],g['model'],ctx['doc'],ctx['ref'],b,st);return go,a,st['rescue']
  r=s.teacher(h,seed,cb,compact=name=='COMPACT_T');r['played']=r['move']
 elif model is not None and name in model['candidates']:
  from policy91 import callback
  state={};records=[];g=model['candidates'][name]
  def cb(x):
   go,a,z=callback(x,seed,ctx,g,state);records.append(dict(k=x['k'],go=bool(go),move=int(a),decision=z));return go,a
  r,dd=s.early(h,cb);r['played']=r['move'];r['rescue91']=dict(records=records,mode=state.get('mode','G'))
 else:r=old_search(s,h,name,seed,ctx)
 assert r['history']==h and r['played'] not in h and 0<=r['played']<49
 r['cpu_ns']=time.process_time_ns()-c+time.clock_gettime_ns(s.clock)-clk;r['wall_ns']=time.perf_counter_ns()-t
 return r
def play(s,ev,h,color,name,seed,ctx,model=None,slim=False):
 h=h.copy();rows=[];e0=ev.rows
 while outcome(h) is None:
  side=1-2*(len(h)%2);own=side==color;r=search(s,h,name if own else 'B32',seed,ctx,model)
  r.update(arm='Q' if own else 'B',player=side,ply=len(h))
  if slim:r={k:r[k] for k in ('history','played','arm','player','ply','kind','cap','actual_nn','cpu_ns','wall_ns','wire_bytes','cache_receipt')}
  rows.append(r);h.append(r['played'])
 w=outcome(h);n=sum(x['actual_nn'] for x in rows);assert ev.rows-e0==n
 return dict(policy=name,color=color,seed=seed,history=h,rows=rows,winner=w,payoff=color*w,score2=1+color*w,nn=n,own_nn=sum(r['actual_nn'] for r in rows if r['arm']=='Q'))
def cont(s,ev,h,a,mode,seed,ctx):
 actor=1-2*(len(h)%2);r=play(s,ev,h+[a],actor,'COMPACT_T' if mode=='FULL_G' else 'COMPACT_GEOM',seed,ctx,slim=True)
 r.update(mode=mode,forced=a);return r
