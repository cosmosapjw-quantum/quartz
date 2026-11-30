from paths93 import *
from common92 import setup as setup92,search as search92,stage_reads,base_decision,load_eval,outcome,b
from common91 import cont as fixed_cont
from policy92 import callback as callback92,native_config,prepared,run_path
import time
def setup():
 p=read(D/'PLAN93.json');ctx=setup92()
 for f,h in p['refs'].items():assert sha(ROOT/f)==h
 ctx['plan']=p;return ctx
def search(s,h,name,seed,ctx,m=None):
 if m is None or (not name.startswith(('REG_','DYN_')) and name not in ('NORETAIN','ALWAYS') and name not in m.get('candidates',{})):
  return search92(s,h,name,seed,ctx,m['old'] if m else read(P92/'CANDIDATES92.json'))
 from policy93 import readout
 old=m['old'];t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(s.clock)
 if name.startswith(('REG_','DYN_')):
  arm=name.split('_',1)[1];g=old['candidates'][arm]
  def cb(x):
   state=dict(x['seq92_state']);go,a,z=callback92(g,x,seed,ctx,state);return go,a,state,z
  r=s.sequential(h,seed,native_config(g),cb,compact=True,registered=s.model_ids[arm] if name.startswith('REG_') else None);r['played']=r['move']
 else:
  g=old['candidates']['SX2'];st=dict(active=False,prev=None);records=[];model=m['candidates'].get(name)
  def cb(x):
   go,a,z=callback92(g,x,seed,ctx,st);a1,rr=readout(name,model,x,seed,z,go,a);records.append(dict(z,retention93=rr,played=a1));return go,a1
  r,dd=s.early(h,cb);r['played']=r['move'];r['retention93']=records
 r['cpu_ns']=time.process_time_ns()-c+time.clock_gettime_ns(s.clock)-clk;r['wall_ns']=time.perf_counter_ns()-t
 assert r['played'] not in h and r['history']==h
 return r
def play(s,ev,h,color,name,seed,ctx,m=None):
 h=h.copy();rows=[];e0=ev.rows
 while outcome(h) is None:
  side=1-2*(len(h)%2);own=side==color;r=search(s,h,name if own else 'B32',seed,ctx,m)
  r.update(arm='Q' if own else 'B',player=side,ply=len(h));rows.append(r);h.append(r['played'])
 w=outcome(h);n=sum(x['actual_nn'] for x in rows);assert ev.rows-e0==n
 return dict(policy=name,color=color,seed=seed,history=h,rows=rows,winner=w,payoff=color*w,score2=1+color*w,nn=n,own_nn=sum(r['actual_nn'] for r in rows if r['arm']=='Q'))
def actual_pair(r):
 z=r.get('seq92_python',[])
 if not z:return None
 d=z[-1]
 if d['k'] not in (1,2) or not d['after'] or d['prev']==d['base']:return None
 s=r['prefix87']['trace'][-1];assert s['k']==d['k'] and d['prev'] in s['safe'] and d['base'] in s['safe']
 return s,d
