from paths91 import T
from bridge90 import CompactResident,Resident,native58
import collections,time
class TeacherResident(CompactResident):
 def __init__(self,ev,bin=None):
  native58.T=T
  Resident.__init__(self,ev,bin=bin or T/'mcts_demo')
  self.checked=0;self.deep=0;self.rows_checked=collections.Counter()
  self.wire_in=0;self.wire_out=0
 def teacher(self,h,seed,choose,compact=True):
  t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(self.clock)
  e0=self.ev.rows;i,o=self.wire_in,self.wire_out
  self.send(dict(cmd='research_gomoku7_origin76',history=h,cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True,geom89_seed=seed,compact90=compact,teacher91=True))
  calls=0;mids=[];decisions=[]
  while True:
   r=self.read()
   if r.get('type')=='k47_eval':
    calls+=1;assert r['id']==calls;self.evaluate(r,h)
   elif r.get('type')=='prefix87_mid':
    assert r['history']==h and r['physical']==calls==self.ev.rows-e0
    go,a,flag=choose(r);assert a in r['safe'] and (r['k']!=4 or not go)
    mids.append(r);decisions.append(dict(k=r['k'],go=bool(go),move=int(a),rescued91=bool(flag)))
    self.send(dict(cmd='prefix87_choice',go=bool(go),move=int(a),rescued91=bool(flag)))
   else:break
  assert 'error' not in r,r
  if compact:assert r.get('compact90') is True and 'partial' not in r and 'allocation65' not in r
  rec=r['cache_receipt'];keys=[(a,b,p,tuple(m)) for a,b,p,m in rec['keys']];seen=set();hits=[]
  for j,k in enumerate(keys):
   if k in seen:hits.append(j)
   seen.add(k)
  assert len(seen)==calls==self.ev.rows-e0==rec['physical']==r['physical_nn'] and hits==rec['hit_indices'] and len(keys)==rec['logical']
  assert r['history']==h and r['move'] not in h
  if 'geom89' in r:
   z=r['geom89'];dd=z['decisions'];tt=r['teacher91']['trace'];ss=r['prefix87']['trace']
   assert z['seed']==seed and len(tt)==len(dd)
   assert (ss if compact else [s for s,d in zip(ss,dd) if not d['native']])==mids
   assert [{**{k:d[k] for k in ('k','go','move')},'rescued91':u['after']} for d,u in zip(dd,tt) if not d['native']]==decisions
   assert [d['k'] for d in dd]==list((0,1,2,4)[:len(dd)]) and all(x['go'] for x in dd[:-1]) and not dd[-1]['go']
   assert all(x['before']==(tt[i-1]['after'] if i else False) and (not x['before'] or x['after']) for i,x in enumerate(tt))
   assert r['teacher91']['rescued']==tt[-1]['after'] and r['move']==dd[-1]['move']==r['prefix87']['chosen'] and r['cap']==r['visits']==dd[-1]['k']
   paths=r['prefix87']['paths'] if compact else ss[-1]['paths'];assert len(paths)==r['cap']
  else:assert calls==0 and r['kind'] in ('CERTIFICATE','PARTIAL47')
  r.update(actual_nn=calls,cpu_ns=time.process_time_ns()-c+time.clock_gettime_ns(self.clock)-clk,wall_ns=time.perf_counter_ns()-t,wire_bytes=self.wire_in-i,request_bytes=self.wire_out-o)
  return r
