"""Independent replay, receipt accounting and scoped fresh phenotype updates."""
from paths97 import *
from arena97 import check
import live95 as old,hurdle97,weights97 as ww,weights95 as mh
from audit95 import replay_open,add,measure,agg
from data95 import lines
import collections as C,statistics,math
def verify(g,lane,m,hm,mods,ct):
 n,k=(7,4) if lane=='NN' else (15,5);base='B32' if lane=='NN' else 'B128';color=g['color']
 b,h,w=replay_open(g['job']['opening'],n,k)
 for r in g['rows']:
  assert w is None and r['history']==h and r['side']==1-2*(len(h)%2)
  assert r['arm']==(g['arm'] if r['side']==color else base)
  assert min(r['calls'],r['visits'],r['cpu_ns'],r['wall_ns'])>=0
  a=r['receipt'];assert a['history']==h
  if lane=='NN':
   assert r['calls']==a['actual_nn']==a['physical_nn'] and r['move']==a.get('played',a['move'])
   assert r['visits']==a['visits']<=r['cap'] and r['calls']<=r['visits']+1
   z=a['cache_receipt'];keys=[(v[0],v[1],v[2],tuple(v[3])) for v in z['keys']];seen=set();hits=[]
   for i,key in enumerate(keys):
    if key in seen:hits.append(i)
    seen.add(key)
   assert len(seen)==r['calls']==z['physical'] and len(keys)==z['logical'] and hits==z['hit_indices']
   tr=r['trace']
   if tr:
    assert tr==a['options96']['trace'] and tr[-1]['move']==r['move'] and tr[-1]['k']==r['cap'] and tr[-1]['physical']==r['calls']
    assert [t['k'] for t in tr]==list((0,1,2,4)[:len(tr)]) and all(t['go']==(i<len(tr)-1) for i,t in enumerate(tr))
    assert all(t['base'] not in h and t['move'] not in h and t['native']==(t['reason']=='NATIVE') for t in tr)
    assert a['prefix87']['trace']==[] and len(a['prefix87']['paths'])==r['cap']
    if r['arm'] in mods:
     if tr[0]['target']==5:
      assert all(t['move']==t['base'] for t in tr) and all(t['target']==5 for t in tr[:-1]) and tr[-1]['target']==r['cap']
      ct['retained_delegate']+=1
     else:
      assert r['cap'] in (0,1) and all(t['target']==r['cap'] for t in tr)
      ct['retained_eligible']+=1;ct['retained_buys']+=int(r['cap']==1);ct['retained_changed_vs_g0']+=int(tr[-1]['move']!=tr[0]['base'])
     ct['retained_stages']+=len(tr);ct['retained_native']+=sum(t['native'] for t in tr)
    else:
     assert all(t['target']==r['cap'] for t in tr)
    ct['option_traces']+=1
   elif r['arm'] in mods:assert r['calls']==0 and r['route'] in ('CERTIFICATE','PARTIAL47');ct['retained_proof']+=1
  else:
   assert a['best']==r['move'] and a['NN_calls']==r['calls'] and a['visits']==r['visits'] and a['player']==r['side'] and r['request']['history']==h
   assert r['calls']<=a['cap'] and r['visits']<=a['cap']
   if r['probe'] is not None:
    assert r['arm'] in ('H97','OPTIONS95')
    z=old.rap_gate(m['rapfi'],r['probe']['prefix']) if r['arm']=='OPTIONS95' else hurdle97.gate(hm['model'],r['probe']['prefix'])
    assert z==r['probe']['buy']
    ct['probe:'+r['arm']]+=1;ct['buy:'+r['arm']]+=int(z)
   if r['arm']=='H96_STATIC':assert not r['request'].get('probe94') and r['probe'] is None
  w=add(b,h,r['move'],n,k);ct['moves']+=1;ct['calls']+=r['calls']
 assert w is not None and w==g['winner'] and h==g['history'];ct['games']+=1
def sig(g):return [(r['move'],r['calls'],r['visits'],r['route']) for r in g['rows']]
def main():
 p,mods96,mods,m,rp,hm,z=check();l=read(RUN/'ARENA_LOCK.json');assert l['freeze']==sha(D/'ARENA_FREEZE97.json') and l['source']==sha(D/'arena97.py')
 idx={'NN':{},'RAPFI':{}};ct=C.Counter()
 for f in l['files']:
  path=RUN/f['file'];assert sha(path)==f['sha256'];loc=C.Counter();lane=f['lane']
  for g in lines(path):
   verify(g,lane,m,hm,mods,loc);j=g['job'];assert j==p['nn' if lane=='NN' else 'rapfi'][j['id']] and j['split']=='ARENA'
   key=(j['id'],g.get('seed',0),g['arm'],g['color']);assert key not in idx[lane];idx[lane][key]=g
  for k in ('games','calls','moves'):assert loc[k]==f['counts'][k]
  ct.update(loc)
 for k in ('games','calls','moves'):assert ct[k]==l['counts'][k]
 result={};fd={};diff={}
 for lane,I in idx.items():
  price=p['price_nn' if lane=='NN' else 'price_rapfi'];base='B32' if lane=='NN' else 'B128'
  jobs=[j for j in p['nn' if lane=='NN' else 'rapfi'] if j['split']=='ARENA'];seeds=sorted(map(int,p['models'])) if lane=='NN' else [0]
  arms=z['nn_arms' if lane=='NN' else 'rapfi_arms'];out={};famdata={}
  for a in [base]+arms:
   rows=[];fam={}
   for j in jobs:
    rr=[]
    for seed in seeds:
     for c in (-1,1):
      g=I[(j['id'],seed,a,1 if a==base else c)];v=measure(g,c,price);rr.append(v);rows.append(v)
    fam[str(j['id'])]=agg(rr)
   out[a]=agg(rows);famdata[a]=fam
  assert len(I)==len(jobs)*len(seeds)*(1+2*len(arms))
  b=out[base]
  for a,q in out.items():
   q['call_saving_move']=1-q['calls_move']/b['calls_move'];q['cpu_saving_move']=1-q['cpu_ms_move']/b['cpu_ms_move']
   q['net_vs_base']=q['utility']-b['utility']
   q['time_priced_utility']=q['utility']-p['time_price']*q['cpu_ms_game']
  result[lane]=out;fd[lane]=famdata
  for a in arms:
   ref='COMPACT_GEOM' if lane=='NN' else 'Q64'
   if a==ref:continue
   n=match=0
   for k,g in I.items():
    if k[2]!=a:continue
    b=I[k[:2]+(ref,k[3])];n+=1;match+=int(g['history']==b['history'] and g['winner']==b['winner'] and sig(g)==sig(b))
   diff[a+'_vs_'+ref]=dict(games=n,matched=match)
 assert diff['H96_STATIC_vs_Q64']['matched']==diff['H96_STATIC_vs_Q64']['games']
 a=dict(lock=sha(RUN/'ARENA_LOCK.json'),counts=dict(ct),results=result,families=fd,differentials=diff,scope='all terminal; mirror physical count once, both seats for summaries; CPU price separate from call price; no tuning on ARENA')
 dump(D/'AUDIT97.json',a)
 for lane,o in result.items():
  print(lane)
  for k,v in o.items():print(k,'score',round(v['score'],6),'calls/move',round(v['calls_move'],6),'calls/game',round(v['calls_game'],6),'CPU ms/move',round(v['cpu_ms_move'],6),'net/base',round(v['net_vs_base'],6),'timepriced',round(v['time_priced_utility'],6),flush=True)
 print('DIFF',diff,'COUNTS',dict(ct),flush=True)
 # Family contrast across distinct model specs, all same families, no counting mirrors
 # as independent. Pure implementation alias H96_STATIC excluded from Rapfi credit.
 spec={a:v['spec'] for a,v in mods.items()};fs=fd['NN'];fam=sorted(fs['R0']);credit={}
 for t in mh.TOKENS:
  yes=[a for a,s in spec.items() if t in s.values()];no=[a for a in spec if a not in yes]
  if not yes or not no:continue
  vals=[statistics.mean(fs[a][f]['utility'] for a in yes)-statistics.mean(fs[a][f]['utility'] for a in no) for f in fam]
  credit[t]=dict(mean=statistics.mean(vals),families=len(vals),yes=yes,no=no,scope='fresh retained phenotype association; repeated policies not independent within family')
 eid='97:fresh_arena:'+a['lock'];ww.update(eid,credit)
 state=read(ww.P);prior=state['rapfi_policy_proposal'];r=fd['RAPFI'];rfam=sorted(r['Q64']);arms=['Q64','Q96','OPTIONS95','H97'];credits={}
 for arm in arms:
  v=[r[arm][f]['utility']-statistics.mean(r[b][f]['utility'] for b in arms if b!=arm) for f in rfam]
  prev=prior['credits']['OPTIONS95' if arm=='H97' else arm]['mass'];mu=statistics.mean(v);n=len(v)
  credits[arm]=dict(mean=mu,families=n,prior_mass=prev,mass=prev*math.exp(max(-1,min(1,mu*n/(n+8)/.05))))
 total=sum(x['mass'] for x in credits.values())
 for x in credits.values():x['probability']=x['mass']/total
 state['rapfi_policy_proposal']=dict(evidence=eid,credits=credits,prior=prior,alias={'H96_STATIC':'Q64'},scope='whole-game family association; H97 uses prior OPTIONS95 mass as declared new-operator prior; separate local prefix distribution')
 ww.save(state);print('BANK97',state['bank'],'RAPFI_CREDIT',credits,flush=True)
if __name__=='__main__':main()
