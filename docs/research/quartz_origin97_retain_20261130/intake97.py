from paths97 import *
import live95 as old,fit95,weights97 as ww
from data95 import lines,write_lines
from audit95 import replay_open,add,verify_fixed,verify_game
from collect97 import setup
import collections as C,statistics,math,random,time
def rap_cont(g,h,a,color):
 b,hh,w=replay_open(h+[a],15,5)
 for r in g['rows']:
  assert w is None and r['request']['history']==hh==r['receipt']['history']
  assert r['player']==1-2*(len(hh)%2) and r['role']==('Q' if r['player']==color else 'B')
  assert r['nn']==r['receipt']['NN_calls'] and r['move']==r['receipt']['best']
  w=add(b,hh,r['move'],15,5)
 assert hh==g['history'] and w==g['winner'] and w is not None and g['forced']==a and g['payoff']==w*color
 assert g['nn']==sum(r['nn'] for r in g['rows']) and g['actor_nn']==sum(r['nn'] for r in g['rows'] if r['role']=='Q')
def collect():
 p,m,rp,hm=setup();l=read(D/'DEV_LOCK97.json');assert l['plan']==sha(D/'PLAN97.json') and l['source']==sha(D/'collect97.py')
 nn=[];rap=[];exposures=C.Counter();audit=C.Counter()
 for f in l['files']:
  path=RUN/f['file'];assert sha(path)==f['sha256']
  for e in lines(path):
   j=e['job'];color=e['color'];assert j['split']=='DEV'
   if f['lane']=='NN':
    verify_game(e['game'],'NN',m,audit)
    own=[r for r in e['game']['rows'] if r['side']==color]
    assert [r['history'] for r in own]==[r['history'] for r in e['exposure']]
    elig=[r for r in own if r['calls']>0 and r['cap']==0]
    assert [r['history'] for r in elig]==[r['history'] for r in e['roots']]
    for z,r in zip(e['roots'],elig):
     assert z['geom']['a']==r['move'] and z['geom']['nn']==r['calls'] and z['inclusion']==1.
     for a,g in z['continuations'].items():verify_fixed(g,z['history'],int(a),color,audit);assert z['labels'][a]==[g['payoff'],g['own_nn']]
     assert z['prefix']['actual_nn']==z['stages']['1']['physical'] and z['stages']['0']['physical']==r['calls']
     audit['calls']+=z['prefix']['actual_nn']
     nn.append({k:v for k,v in z.items() if k not in ('continuations','prefix')})
   else:
    b,h,w=replay_open(j['opening'],15,5);xx={tuple(z['history']):z for z in e['exposure']};seen=set()
    for r in e['screen']:
     assert w is None and r['request']['history']==h==r['receipt']['history'] and r['nn']==r['receipt']['NN_calls']
     if r['player']==color and r['probe94'] is not None:
      key=tuple(h);z=xx[key];seen.add(key);assert z['features']==old.safe.x(r['probe94']['prefix'])
      high=z['features'][6]<.25 or z['features'][4]>.30
      assert z['high']==high and z['prob']==(.75 if high else .25)
      token=hashlib.sha256(json.dumps([202611309702,j['seed'],color,h],separators=(',',':')).encode()).digest()
      assert z['u']==int.from_bytes(token[:8],'big')/2**64 and z['admitted']==(z['u']<z['prob'])
      exposures[(j['family'],str(int(high)))]+=1
     audit['rap_calls']+=r['nn'];w=add(b,h,r['move'],15,5)
    assert h==e['history'] and seen==set(xx)
    assert {tuple(z['history']) for z in e['pairs']}=={k for k,z in xx.items() if z['admitted']}
    for z in e['pairs']:
     h=z['history'];lo=z['lo'];hi=z['hi'];a,b=lo['move'],hi['move']
     assert z['prob']==xx[tuple(h)]['prob'] and lo['probe94']['prefix']==hi['probe94']['prefix'] and z['features']==old.safe.x(lo['probe94']['prefix'])
     assert lo['request']['history']==hi['request']['history']==h
     g0,g1=z['cont0'],z['cont1'];rap_cont(g0,h,a,color)
     if a!=b:rap_cont(g1,h,b,color)
     else:assert g0==g1
     assert z['same']==(a==b)
     dr=hi['nn']-lo['nn'];df=g1['actor_nn']-g0['actor_nn'];dy=g1['payoff']-g0['payoff']
     assert z['delta']==[dy,dr+df] and z['root_delta']==dr and z['future_delta']==df
     audit['rap_calls']+=hi['nn']+g0['nn']+(0 if a==b else g1['nn'])
     rap.append(dict(family=j['family'],**{k:z[k] for k in ('features','prob','high','same','delta','root_delta','future_delta')}))
 assert audit['calls']==l['counts']['NN']['calls'] and audit['rap_calls']==l['counts']['RAPFI']['calls']
 assert len(nn)==l['counts']['NN']['eligible'] and len(rap)==l['counts']['RAPFI']['admitted'] and sum(exposures.values())==l['counts']['RAPFI']['exposures']
 oldrows=fit95.getdata();hist=[r for r in oldrows if r['geom']['k']==0]
 assert not {r['family'] for r in hist}&{r['family'] for r in nn}
 for r in hist:
  assert r['geom']['a']==r['readouts']['0'] and all(str(a) in r['labels'] for a in {r['prior'],r['readouts']['0'],r['readouts']['1']})
 write_lines(RUN/'HIST97.jsonl.gz',hist);write_lines(RUN/'NNDEV97.jsonl.gz',nn)
 dump(RUN/'RAPDEV97.json',dict(rows=rap,exposures=[dict(family=f,cell=c,n=n) for (f,c),n in sorted(exposures.items())]))
 z=dict(old_rows=len(hist),old_families=len({r['family'] for r in hist}),fresh_rows=len(nn),fresh_families=len({r['family'] for r in nn}),rap_rows=len(rap),audit=dict(audit),hist=sha(RUN/'HIST97.jsonl.gz'),nn=sha(RUN/'NNDEV97.jsonl.gz'),rap=sha(RUN/'RAPDEV97.json'),dev_lock=sha(D/'DEV_LOCK97.json'))
 dump(D/'INTAKE97.json',z);print('INTAKE',z,flush=True)
def timing():
 p,m,rp,hm=setup();nn=list(lines(RUN/'NNDEV97.jsonl.gz'));rng=random.Random(202611309703);out=[];ct=C.Counter()
 # Same full prefix transport at both horizons; three randomized pairs per eligible root.
 for seed in sorted(map(int,p['models'])):
  ev=old.load_eval(seed);ctx=old.nn_setup();roots=[r for r in nn if r['seed']==seed];rng.shuffle(roots)
  with old.SequentialResident(ev,bin=old.NATIVE) as s:
   for r in roots:
    h=r['history']
    for i in range(3):
     order=[0,1];rng.shuffle(order);z={}
     for k in order:
      def cb(x):return x['k']<k,int(old.base_decision(x,seed,ctx)[1])
      t=time.process_time_ns();c=time.clock_gettime_ns(s.clock);res,_=s.early(h,cb)
      cpu=time.process_time_ns()-t+time.clock_gettime_ns(s.clock)-c
      assert res['cap']==k and res['move']==r['readouts'][str(k)] and res['actual_nn']==r['stages'][str(k)]['physical']
      z[str(k)]=dict(cpu_ns=cpu,calls=res['actual_nn'],move=res['move']);ct['calls']+=res['actual_nn'];ct['queries']+=1
     out.append(dict(seed=seed,history=h,rep=i,order=order,arms=z))
  assert ev.rows==s.checked
 write_lines(RUN/'DEVTIME97.jsonl.gz',out)
 ds=[(z['arms']['1']['cpu_ns']-z['arms']['0']['cpu_ns'])/1e6 for z in out]
 d=max(0.,statistics.median(ds))
 dump(D/'DEVTIME97.json',dict(pairs=len(out),counts=dict(ct),median_delta_ms=d,mean_delta_ms=statistics.mean(ds),raw=sha(RUN/'DEVTIME97.jsonl.gz'),scope='same full Python prefix protocol; proxy of incremental one-visit CPU, not exact native marginal overhead'))
 print('DEV_TIME',len(out),dict(ct),d,flush=True)
if __name__=='__main__':
 collect();timing()
