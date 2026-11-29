"""History-aware full receipt adapter. Frozen Origin82 native binary unchanged."""
from paths89 import D,T,P82
from history_bridge82 import Bridge,Resident,native58
import collections,time
class PrefixResident(Bridge):
 def __init__(self,ev,bin=None):
  native58.T=T;Resident.__init__(self,ev,bin=bin or T/'mcts_demo')
  self.checked=0;self.deep=0;self.rows_checked=collections.Counter()
 def _run(self,h,choose,follow=None):
  q=choose is not None;t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(self.clock);e0=self.ev.rows
  self.send(dict(cmd='research_gomoku7_origin76' if q else 'research_gomoku7_k47',history=h,cap=16 if q else 32,quartz=q,cache=True,history_encoding=True,**({'allocation':3} if q else {})))
  calls=0;prefix=None;choice=None;mids=[];gos=[]
  while True:
   r=self.read()
   if r.get('type')=='k47_eval':
    calls+=1;assert r['id']==calls;self.evaluate(r,h)
   elif r.get('type')=='origin76_prefix':
    assert q and prefix is None and r['history']==h and r['physical']==calls==self.ev.rows-e0
    prefix=r;choice=choose(r);assert choice['anchor'] in r['safe'] and 4<=choice['visits']<=16
    self.send(dict(cmd='origin76_choice',**{k:choice[k] for k in ('visits','genes','anchor','target84','trace85','pair86') if k in choice}))
   elif r.get('type')=='pair86_mid':
    assert choice and 'pair86' in choice and r['pair']==list(choice['pair86']) and r['k']==len(mids)+1 and r['physical']==calls and r['logical']>=calls
    mids.append(r);go=bool(follow(prefix,choice,r)) if follow is not None else True;gos.append(go);self.send(dict(cmd='pair86_continue',go=go))
   else:break
  assert 'error' not in r,r
  rec=r['cache_receipt'];keys=[(a,b,p,tuple(m)) for a,b,p,m in rec['keys']];seen=set();hits=[]
  for i,k in enumerate(keys):
   if k in seen:hits.append(i)
   seen.add(k)
  assert len(seen)==calls==self.ev.rows-e0==rec['physical']==r['physical_nn'] and hits==rec['hit_indices'] and len(keys)==rec['logical']
  assert r['history']==h
  if prefix is not None:
   assert r['resident76']['prefix']==prefix and r['resident76']['choice']=={k:choice[k] for k in ('visits','genes','anchor')}
   if 'target84' in choice:assert r['resident76']['target84']==choice['target84'] and len(r['resident76']['paths'])==choice['visits'] and all(x[0]==choice['target84'] for x in r['resident76']['paths'][4:]) and 0<=calls-prefix['physical']<=choice['visits']-4
   if choice.get('trace85'):assert [x['k'] for x in r['resident76']['trace85']]==[k for k in (0,1,2,4) if k<=choice['visits']-4]
   if 'pair86' in choice:
    z=r['resident76'];pair=list(choice['pair86']);k=len(z['pair_trace86']);assert z['pair86']==pair and z['pair_go86']==gos and z['pair_trace86'][:len(mids)]==mids and 1<=k<=3 and r['cap']==4+k
    assert [x[0] for x in z['paths'][4:]]==[pair[0],pair[1],pair[1]][:k] and 0<=calls-prefix['physical']<=k
  elif q:assert calls==0
  r['actual_nn']=calls;r['cpu_ns']=time.process_time_ns()-c+time.clock_gettime_ns(self.clock)-clk;r['wall_ns']=time.perf_counter_ns()-t
  return r,choice
 def resident(self,h,choose,follow=None):return self._run(h,choose,follow)
 def search(self,h,q,**kw):
  assert q is False and not kw
  return self._run(h,None)[0]

 def early(self,h,choose):
  t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(self.clock);e0=self.ev.rows
  self.send(dict(cmd='research_gomoku7_origin76',history=h,cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True))
  calls=0;mids=[];decisions=[]
  while True:
   r=self.read()
   if r.get('type')=='k47_eval':
    calls+=1;assert r['id']==calls;self.evaluate(r,h)
   elif r.get('type')=='prefix87_mid':
    assert r['history']==h and r['physical']==calls==self.ev.rows-e0 and r['k']==(0,1,2,4)[len(mids)]
    mids.append(r);go,move=choose(r);assert move in r['safe'] and (r['k']!=4 or not go)
    decisions.append(dict(k=r['k'],go=bool(go),move=int(move)));self.send(dict(cmd='prefix87_choice',go=bool(go),move=int(move)))
   else:break
  assert 'error' not in r,r
  rec=r['cache_receipt'];keys=[(a,b,p,tuple(m)) for a,b,p,m in rec['keys']];seen=set();hits=[]
  for i,k in enumerate(keys):
   if k in seen:hits.append(i)
   seen.add(k)
  assert len(seen)==calls==self.ev.rows-e0==rec['physical']==r['physical_nn'] and hits==rec['hit_indices'] and len(keys)==rec['logical']
  assert r['history']==h and r['move'] not in h
  if mids:
   assert r['prefix87']['trace']==mids and r['cap']==r['visits']==mids[-1]['k'] and r['move']==decisions[-1]['move']==r['prefix87']['chosen']
   assert all(x['go'] for x in decisions[:-1]) and not decisions[-1]['go']
  else:assert calls==0 and r['kind'] in ('CERTIFICATE','PARTIAL47')
  r['actual_nn']=calls;r['cpu_ns']=time.process_time_ns()-c+time.clock_gettime_ns(self.clock)-clk;r['wall_ns']=time.perf_counter_ns()-t
  return r,decisions

 def native_geom(self,h,seed,choose):
  t=time.perf_counter_ns();c=time.process_time_ns();clk=time.clock_gettime_ns(self.clock);e0=self.ev.rows
  self.send(dict(cmd='research_gomoku7_origin76',history=h,cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True,geom89_seed=seed))
  calls=0;mids=[];decisions=[]
  while True:
   r=self.read()
   if r.get('type')=='k47_eval':
    calls+=1;assert r['id']==calls;self.evaluate(r,h)
   elif r.get('type')=='prefix87_mid':
    assert r['history']==h and r['physical']==calls==self.ev.rows-e0
    go,a=choose(r);assert a in r['safe'] and (r['k']!=4 or not go)
    mids.append(r);decisions.append(dict(k=r['k'],go=bool(go),move=int(a)));self.send(dict(cmd='prefix87_choice',go=bool(go),move=int(a)))
   else:break
  assert 'error' not in r,r
  rec=r['cache_receipt'];keys=[(a,b,p,tuple(m)) for a,b,p,m in rec['keys']];seen=set();hits=[]
  for i,k in enumerate(keys):
   if k in seen:hits.append(i)
   seen.add(k)
  assert len(seen)==calls==self.ev.rows-e0==rec['physical']==r['physical_nn'] and hits==rec['hit_indices'] and len(keys)==rec['logical']
  assert r['history']==h and r['move'] not in h
  if 'geom89' in r:
   z=r['geom89'];ss=r['prefix87']['trace'];dd=z['decisions'];assert z['seed']==seed and len(dd)==len(ss) and [s['k'] for s in ss]==[d['k'] for d in dd]
   assert [s for s,d in zip(ss,dd) if not d['native']]==mids
   assert [{k:d[k] for k in ('k','go','move')} for d in dd if not d['native']]==decisions
   assert not dd[-1]['go'] and all(d['go'] for d in dd[:-1]) and r['move']==dd[-1]['move'] and r['cap']==r['visits']==ss[-1]['k']
  else:assert calls==0 and r['kind'] in ('CERTIFICATE','PARTIAL47')
  r['actual_nn']=calls;r['cpu_ns']=time.process_time_ns()-c+time.clock_gettime_ns(self.clock)-clk;r['wall_ns']=time.perf_counter_ns()-t
  return r
