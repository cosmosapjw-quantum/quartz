from paths94 import *
from common92 import setup as setup92,load_eval,outcome
from runtime93 import search as search93
from policy92 import callback as callback92
import time

def setup():
 p=read(D/'PLAN94.json');ctx=setup92()
 for f,h in p['refs'].items():assert sha(ROOT/f)==h,(f,h)
 assert sha(T/'mcts_frozen93')==p['frozen_binary']
 ctx['plan']=p;ctx['old93']=read(P93/'CANDIDATES93.json');ctx['old93']['old']=read(P92/'CANDIDATES92.json')
 return ctx

def search(s,h,name,seed,ctx,m=None):
 if m is None or name not in m['candidates']:
  return search93(s,h,name,seed,ctx,ctx['old93'])
 from policy94 import readout
 t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(s.clock)
 g=ctx['old93']['old']['candidates']['SX2'];st=dict(active=False,prev=None);records=[]
 def cb(x):
  go,a,z=callback92(g,x,seed,ctx,st)
  a1,detail=readout(name,m['candidates'][name],x,seed,z,go,a)
  records.append(dict(z,frg94=detail,played=int(a1)));return go,int(a1)
 r,_=s.early(h,cb);r['played']=r['move'];r['frg94']=records
 r['cpu_ns']=time.process_time_ns()-c+time.clock_gettime_ns(s.clock)-clk;r['wall_ns']=time.perf_counter_ns()-t
 assert r['played'] not in h and r['history']==h
 return r

def play(s,ev,h,color,name,seed,ctx,m=None):
 h=h.copy();rows=[];e0=ev.rows
 while outcome(h) is None:
  side=1-2*(len(h)%2);own=side==color;r=search(s,h,name if own else 'B32',seed,ctx,m)
  r.update(arm='Q' if own else 'B',player=side,ply=len(h));rows.append(r);h.append(r['played'])
 w=outcome(h);n=sum(r['actual_nn'] for r in rows);assert ev.rows-e0==n
 return dict(policy=name,color=color,seed=seed,history=h,rows=rows,winner=w,payoff=color*w,score2=1+color*w,nn=n,own_nn=sum(r['actual_nn'] for r in rows if r['arm']=='Q'))
