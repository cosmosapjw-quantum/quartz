from paths98 import *
import live95 as old,options95 as op,policy98 as pol
import time
IDS=['C0','C1','C2','C3']
NATIVE98=RUN/'mcts_native98'
class Resident98(old.SequentialResident):
 def challenge98(self,h,seed,name,ctx,model,audit=False):
  n=self.ev.rows;t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(self.clock);i,o=self.wire_in,self.wire_out
  self.send(dict(cmd='research_gomoku7_origin76',history=h,cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True,geom89_seed=seed,compact90=True,options96_id=8+IDS.index(name),options96_audit=audit))
  calls=0;fallback=[]
  while True:
   r=self.read()
   if r.get('type')=='k47_eval':
    calls+=1;assert r['id']==calls;self.evaluate(r,h)
   elif r.get('type')=='options96_mid':
    assert r['history']==h and r['physical']==calls==self.ev.rows-n
    z=pol.reply(r,seed,ctx,model,r['options96_state'],old.base_decision)
    fallback.append(dict(k=r['k'],base=z['base'],move=z['move'],target=z['target'],go=z['go']))
    self.send(z)
   else:break
  assert 'error' not in r,r
  assert r['history']==h and r['move'] not in h and r['compact90']
  rec=r['cache_receipt'];keys=[(a,b,p,tuple(m)) for a,b,p,m in rec['keys']];seen=set();hits=[]
  for j,k in enumerate(keys):
   if k in seen:hits.append(j)
   seen.add(k)
  assert len(seen)==calls==self.ev.rows-n==rec['physical']==r['physical_nn'] and hits==rec['hit_indices'] and len(keys)==rec['logical']
  tr=r.get('options96',{}).get('trace',[])
  if tr:
   assert [x['k'] for x in tr]==list(op.STAGES[:len(tr)]) and all(x['go']==(i<len(tr)-1) for i,x in enumerate(tr))
   assert tr[-1]['move']==r['move'] and tr[-1]['target']==r['cap']==r['visits']
   assert [dict(k=x['k'],base=x['base'],move=x['move'],target=x['target'],go=x['go']) for x in tr if not x['native']]==fallback
   if tr[0]['target']==5:assert all(x['move']==x['base'] for x in tr)
   else:assert r['cap']==0
  else:assert calls==0 and r['kind'] in ('CERTIFICATE','PARTIAL47')
  r.update(actual_nn=calls,played=r['move'],cpu_ns=time.process_time_ns()-c+time.clock_gettime_ns(self.clock)-clk,wall_ns=time.perf_counter_ns()-t,wire_bytes=self.wire_in-i,request_bytes=self.wire_out-o)
  return r
def reference(s,h,seed,ctx,model):
 ctrl=pol.Controller(model,seed,ctx,old.base_decision);n=s.ev.rows
 r,_=s.early(h,ctrl);assert r['actual_nn']==s.ev.rows-n
 r.update(trace98=ctrl.trace);return r
