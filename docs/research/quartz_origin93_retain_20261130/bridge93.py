from paths93 import T
from bridge91 import TeacherResident
import time
class RegistryResident(TeacherResident):
 def __init__(self,ev,bin=None):
  super().__init__(ev,bin=bin or T/'mcts_native93');self.registry={};self.registration=[];self.model_ids={}
 def register(self,model):
  import json
  key=json.dumps(model,sort_keys=True,separators=(',',':'),allow_nan=False)
  if key in self.registry:return self.registry[key]
  i=len(self.registry);assert i<8;t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(self.clock);a,b=self.wire_in,self.wire_out
  self.send(dict(cmd='research_seq93_register',id=i,model=model));r=self.read();assert r==dict(status='REGISTERED',id=i),r
  self.registration.append(dict(id=i,cpu_ns=time.process_time_ns()-c+time.clock_gettime_ns(self.clock)-clk,wall_ns=time.perf_counter_ns()-t,wire_bytes=self.wire_in-a,request_bytes=self.wire_out-b));self.registry[key]=i;return i
 def sequential(self,h,seed,model,choose,compact=True,registered=None):
  t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(self.clock);e0=self.ev.rows;i,o=self.wire_in,self.wire_out
  self.send(dict(cmd='research_gomoku7_origin76',history=h,cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True,geom89_seed=seed,compact90=compact,**({'seq93_id':registered} if registered is not None else {'seq92':model})))
  calls=0;mids=[];ds=[]
  while True:
   r=self.read()
   if r.get('type')=='k47_eval':
    calls+=1;assert r['id']==calls;self.evaluate(r,h)
   elif r.get('type')=='prefix87_mid':
    assert r['history']==h and r['physical']==calls==self.ev.rows-e0
    go,a,st,z=choose(r)
    assert a in r['safe'] and (r['k']!=4 or not go) and z['after']==st['active'] and z['base']==st['prev']
    mids.append(r);ds.append(dict(z,native=False));self.send(dict(cmd='prefix87_choice',go=bool(go),move=int(a),seq92_reply=z))
   else:break
  assert 'error' not in r,r
  if compact:assert r.get('compact90') is True and 'partial' not in r and 'allocation65' not in r
  rec=r['cache_receipt'];keys=[(a,b,p,tuple(m)) for a,b,p,m in rec['keys']];seen=set();hits=[]
  for j,k in enumerate(keys):
   if k in seen:hits.append(j)
   seen.add(k)
  assert len(seen)==calls==self.ev.rows-e0==rec['physical']==r['physical_nn'] and hits==rec['hit_indices'] and len(keys)==rec['logical']
  assert r['history']==h and r['move'] not in h
  if 'seq92' in r:
   z=r['seq92'];tt=z['trace'];dd=r['geom89']['decisions'];ss=r['prefix87']['trace']
   assert len(tt)==len(dd) and r['geom89']['seed']==seed
   assert (ss if compact else [s for s,d in zip(ss,dd) if not d['native']])==mids
   assert [d for d in tt if not d['native']]==ds
   assert all(all(a[k]==b[k] for k in ('k','go','move','native')) for a,b in zip(tt,dd))
   assert [d['k'] for d in tt]==list((0,1,2,4)[:len(tt)])
   for j,v in enumerate(tt):
    assert v['before']==(tt[j-1]['after'] if j else False) and v['prev']==(tt[j-1]['base'] if j else None)
    assert v['after']==(v['before'] or (v['go'] and not v['basego']))
   assert not tt[-1]['go'] and all(d['go'] for d in tt[:-1]) and r['move']==tt[-1]['move']==r['prefix87']['chosen'] and r['cap']==r['visits']==tt[-1]['k']
   assert z['active']==tt[-1]['after'] and z['prev']==tt[-1]['base']
   assert len(r['prefix87']['paths'] if compact else ss[-1]['paths'])==r['cap']
  else:assert calls==0 and r['kind'] in ('CERTIFICATE','PARTIAL47')
  r.update(actual_nn=calls,cpu_ns=time.process_time_ns()-c+time.clock_gettime_ns(self.clock)-clk,wall_ns=time.perf_counter_ns()-t,wire_bytes=self.wire_in-i,request_bytes=self.wire_out-o)
  return r
