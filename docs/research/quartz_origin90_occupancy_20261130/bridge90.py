"""Measured wire transport with full reference and opt-in compact native receipts."""
from paths90 import T
from bridge89 import PrefixResident,Resident,native58
import os,json,time,select,collections

class CompactResident(PrefixResident):
 def __init__(self,ev,bin=None):
  native58.T=T
  Resident.__init__(self,ev,bin=bin or T/'mcts_demo')
  self.checked=0;self.deep=0;self.rows_checked=collections.Counter()
  self.wire_in=0;self.wire_out=0
 def send(self,q):
  z=(json.dumps(q,separators=(',',':'),allow_nan=False)+'\n').encode()
  self.p.stdin.write(z);self.p.stdin.flush();self.wire_out+=len(z)
 def read(self):
  until=time.monotonic()+45
  while b'\n' not in self.buf:
   dt=until-time.monotonic()
   if dt<=0 or not select.select([self.p.stdout],[],[],dt)[0]:raise RuntimeError('native90 timeout')
   z=os.read(self.p.stdout.fileno(),65536)
   if not z:raise RuntimeError('native90 EOF '+str(self.p.poll()))
   self.buf+=z
   assert len(self.buf)<16*1024*1024
  line,self.buf=self.buf.split(b'\n',1);self.wire_in+=len(line)+1
  return json.loads(line)
 def _run(self,h,choose,follow=None):
  i,o=self.wire_in,self.wire_out;r,c=super()._run(h,choose,follow)
  r.update(wire_bytes=self.wire_in-i,request_bytes=self.wire_out-o);return r,c
 def early(self,h,choose):
  i,o=self.wire_in,self.wire_out;r,d=super().early(h,choose)
  r.update(wire_bytes=self.wire_in-i,request_bytes=self.wire_out-o);return r,d
 def native_geom(self,h,seed,choose):
  i,o=self.wire_in,self.wire_out;r=super().native_geom(h,seed,choose)
  r.update(wire_bytes=self.wire_in-i,request_bytes=self.wire_out-o);return r
 def compact_geom(self,h,seed,choose):
  t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(self.clock)
  e0=self.ev.rows;i,o=self.wire_in,self.wire_out
  self.send(dict(cmd='research_gomoku7_origin76',history=h,cap=16,quartz=True,cache=True,
   allocation=3,history_encoding=True,prefix87=True,geom89_seed=seed,compact90=True))
  calls=0;mids=[];decisions=[]
  while True:
   r=self.read()
   if r.get('type')=='k47_eval':
    calls+=1;assert r['id']==calls;self.evaluate(r,h)
   elif r.get('type')=='prefix87_mid':
    assert r['history']==h and r['physical']==calls==self.ev.rows-e0
    go,a=choose(r);assert a in r['safe'] and (r['k']!=4 or not go)
    mids.append(r);decisions.append(dict(k=r['k'],go=bool(go),move=int(a)))
    self.send(dict(cmd='prefix87_choice',go=bool(go),move=int(a)))
   else:break
  assert 'error' not in r,r
  assert r.get('compact90') is True and 'partial' not in r and 'allocation65' not in r
  rec=r['cache_receipt'];keys=[(a,b,p,tuple(m)) for a,b,p,m in rec['keys']]
  seen=set();hits=[]
  for j,k in enumerate(keys):
   if k in seen:hits.append(j)
   seen.add(k)
  assert len(seen)==calls==self.ev.rows-e0==rec['physical']==r['physical_nn']
  assert hits==rec['hit_indices'] and len(keys)==rec['logical']
  assert r['history']==h and r['move'] not in h
  if 'geom89' in r:
   z=r['geom89'];dd=z['decisions']
   assert z['seed']==seed and r['prefix87']['trace']==mids
   assert len(r['prefix87']['paths'])==r['cap']
   assert [{k:d[k] for k in ('k','go','move')} for d in dd if not d['native']]==decisions
   assert [d['k'] for d in dd]==list((0,1,2,4)[:len(dd)])
   assert not dd[-1]['go'] and all(d['go'] for d in dd[:-1])
   assert r['move']==dd[-1]['move']==r['prefix87']['chosen'] and r['cap']==r['visits']==dd[-1]['k']
  else:assert calls==0 and r['kind'] in ('CERTIFICATE','PARTIAL47')
  r.update(actual_nn=calls,cpu_ns=time.process_time_ns()-c+time.clock_gettime_ns(self.clock)-clk,
   wall_ns=time.perf_counter_ns()-t,wire_bytes=self.wire_in-i,request_bytes=self.wire_out-o)
  return r
