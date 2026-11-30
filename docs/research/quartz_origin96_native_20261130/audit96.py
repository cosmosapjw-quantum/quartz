"""Independent terminal replay, receipt accounting, same-policy differential and fresh weight credit."""
from paths96 import *
from arena96 import check,NN_NATIVE,NN_REF
import weights96 as w96,weights95 as mh,live95 as old,hurdle96
from audit95 import replay_open,add,measure,agg
from data95 import lines
import collections as C,statistics,math
def verify(g,lane,p,mods,m,hm,ct):
 n,k=(7,4) if lane=='NN' else (15,5);base='B32' if lane=='NN' else 'B128';color=g['color'];assert color in (-1,1)
 b,h,w=replay_open(g['job']['opening'],n,k)
 for r in g['rows']:
  assert w is None and r['history']==h and r['side']==1-2*(len(h)%2)
  assert r['arm']==(g['arm'] if r['side']==color else base)
  assert r['calls']>=0 and r['visits']>=0 and r['cpu_ns']>=0 and r['wall_ns']>=0
  a=r['receipt'];assert a['history']==h
  if lane=='NN':
   assert r['calls']==a['actual_nn']==a['physical_nn'] and r['move']==a['move']
   assert r['visits']==a['visits']<=r['cap'] and r['calls']<=r['visits']+1
   z=a['cache_receipt'];keys=[(v[0],v[1],v[2],tuple(v[3])) for v in z['keys']]
   seen=set();hits=[]
   for i,key in enumerate(keys):
    if key in seen:hits.append(i)
    seen.add(key)
   assert len(seen)==r['calls']==z['physical'] and len(keys)==z['logical'] and hits==z['hit_indices']
   tr=r['trace']
   if tr:
    assert tr[-1]['move']==r['move'] and tr[-1]['k']==r['cap'] and tr[-1]['physical']==r['calls']
    assert all(t['go']==(i<len(tr)-1) for i,t in enumerate(tr))
    assert [t['k'] for t in tr]==list((0,1,2,4)[:len(tr)]) and all(t['target']==r['cap'] for t in tr)
    if r['arm'] in NN_NATIVE:
     assert tr==a['options96']['trace'] and len(a['prefix87']['paths'])==r['cap'] and a['prefix87']['trace']==[]
     assert all(t['base'] not in h and t['move'] not in h and t['native']==(t['reason']=='NATIVE') for t in tr)
     assert r['cap']!=4 or mods[NN_NATIVE[r['arm']]]['spec']['horizon']!='SHORT'
     ct['native_stages']+=sum(t['native'] for t in tr);ct['fallback_stages']+=sum(not t['native'] for t in tr)
     for t in tr:ct['native_reason:'+t['reason']]+=1
    else:assert all(t['move'] in t['pool'] for t in tr)
    ct['option_traces']+=1
   elif r['arm'] in NN_NATIVE:assert r['calls']==0 and r['route'] in ('CERTIFICATE','PARTIAL47')
  else:
   assert a['best']==r['move'] and a['NN_calls']==r['calls'] and a['visits']==r['visits'] and a['player']==r['side'] and r['request']['history']==h
   assert r['calls']<=a['cap'] and r['visits']<=a['cap']
   if r['probe'] is not None:
    assert r['arm'] in ('OPTIONS95','HURDLE96')
    expected=old.rap_gate(m['rapfi'],r['probe']['prefix']) if r['arm']=='OPTIONS95' else hurdle96.gate(hm,r['probe']['prefix'])
    assert r['probe']['buy']==expected
    ct['rapfi_probes:'+r['arm']]+=1;ct['rapfi_buys:'+r['arm']]+=int(expected)
  w=add(b,h,r['move'],n,k);ct['moves']+=1;ct['calls']+=r['calls']
 assert w is not None and w==g['winner'] and h==g['history'];ct['games']+=1
def key_rows(g):
 return [(r['move'],r['calls'],r['visits'],r['route']) for r in g['rows']]
def main():
 p,mods,m,rp,hm,fz=check();l=read(RUN/'ARENA_LOCK.json')
 assert l['freeze']==sha(D/'ARENA_FREEZE96.json') and l['source']==sha(D/'arena96.py')
 idx={'NN':{},'RAPFI':{}};ct=C.Counter()
 for f in l['files']:
  path=RUN/f['file'];assert sha(path)==f['sha256'];loc=C.Counter();lane=f['lane']
  for g in lines(path):
   verify(g,lane,p,mods,m,hm,loc);j=g['job'];assert j==p['nn' if lane=='NN' else 'rapfi'][j['id']]
   assert lane=='NN' or j['split']=='ARENA'
   key=(j['id'],g.get('seed',0),g['arm'],g['color']);assert key not in idx[lane];idx[lane][key]=g
  for k in ('games','calls','moves'):assert loc[k]==f['counts'][k],(f['file'],k,loc[k],f['counts'][k])
  ct.update(loc)
 for k in ('games','calls','moves'):assert ct[k]==l['counts'][k]
 diffs={}
 for lane,names in [('NN',[('M3_NATIVE','M3_REF'),('O02_NATIVE','O02_REF')]),('RAPFI',[('HURDLE96','Q64')])]:
  for a,b in names:
   out=[];I=idx[lane]
   for k,g in I.items():
    if k[2]!=a:continue
    z=I[k[:2]+(b,k[3])]
    equal=g['history']==z['history'] and g['winner']==z['winner'] and key_rows(g)==key_rows(z)
    if not equal:out.append(dict(job=k[0],seed=k[1],color=k[3],native=g['history'],reference=z['history']))
   n=sum(k[2]==a for k in I);diffs[a+'_vs_'+b]=dict(games=n,matched=n-len(out),mismatches=out)
 result={};familydata={}
 for lane,I in idx.items():
  price=p['price_nn' if lane=='NN' else 'price_rapfi'];base='B32' if lane=='NN' else 'B128'
  jobs=p['nn'] if lane=='NN' else [j for j in p['rapfi'] if j['split']=='ARENA'];seeds=sorted(map(int,p['models'])) if lane=='NN' else [0]
  arms=fz['nn_arms' if lane=='NN' else 'rapfi_arms'];out={};fd={}
  for a in [base]+arms:
   rows=[];fam={}
   for j in jobs:
    rr=[]
    for seed in seeds:
     for c in (-1,1):
      g=I[(j['id'],seed,a,1 if a==base else c)];v=measure(g,c,price);rr.append(v);rows.append(v)
    fam[str(j['id'])]=agg(rr)
   out[a]=agg(rows);fd[a]=fam
  assert len(I)==len(jobs)*len(seeds)*(1+2*len(arms))
  b=out[base]
  for a,q in out.items():
   q['call_saving_move']=1-q['calls_move']/b['calls_move'] if b['calls_move'] else None
   q['call_saving_game']=1-q['calls_game']/b['calls_game'] if b['calls_game'] else None
   q['cpu_saving_move']=1-q['cpu_ms_move']/b['cpu_ms_move'] if b['cpu_ms_move'] else None
   q['net_vs_base']=q['utility']-b['utility']
  result[lane]=out;familydata[lane]=fd
 z=dict(lock=sha(RUN/'ARENA_LOCK.json'),counts=dict(ct),results=result,families=familydata,differentials=diffs,scope='all terminal; paired color; B/B mirror counted once in physical totals; same-policy timing comparison; utility=payoff-lambda*own physical calls')
 dump(D/'AUDIT96.json',z)
 for lane,out in result.items():
  print(lane)
  for a,q in out.items():print(a,'score',round(q['score'],5),'calls/move',round(q['calls_move'],5),'calls/game',round(q['calls_game'],5),'CPU ms/move',round(q['cpu_ms_move'],5),'net/base',round(q['net_vs_base'],5),'buys',q['buys'],flush=True)
 print('DIFFS',[(k,v['games'],v['matched']) for k,v in diffs.items()]);print('COUNTS',dict(ct),flush=True)
 assert not any(v['mismatches'] for v in diffs.values()),'same-policy differential failure; preserve audit before weight update'
 # Use each phenotype once: the Python/native copies are not independent evidence.
 spec={a:mods[name]['spec'] for a,name in NN_NATIVE.items()}
 fs=familydata['NN'];fam=sorted(fs['M3_NATIVE']);credit={}
 for t in mh.TOKENS:
  yes=[a for a,x in spec.items() if t in x.values()];no=[a for a in spec if a not in yes]
  if not yes or not no:continue
  vals=[statistics.mean(fs[a][f]['utility'] for a in yes)-statistics.mean(fs[a][f]['utility'] for a in no) for f in fam]
  credit[t]=dict(mean=statistics.mean(vals),families=len(vals),yes=yes,no=no)
 eid='96:fresh_arena:'+z['lock'];w96.update(eid,credit)
 # Rapfi: HURDLE96 is empirically identical to Q64, so exclude the alias from credit.
 state=read(w96.P);prior=state['rapfi_policy_proposal'];r=familydata['RAPFI'];rfam=sorted(r['Q64']);arms=['Q64','Q96','OPTIONS95'];credits={}
 for a in arms:
  vals=[r[a][f]['utility']-statistics.mean(r[b][f]['utility'] for b in arms if b!=a) for f in rfam]
  prev=prior['credits']['OPTIONS' if a=='OPTIONS95' else a]['mass'];mu=statistics.mean(vals);n=len(vals)
  credits[a]=dict(mean=mu,families=n,prior_mass=prev,mass=prev*math.exp(max(-1,min(1,mu*n/(n+8)/.05))))
 total=sum(x['mass'] for x in credits.values())
 for a in credits:credits[a]['probability']=credits[a]['mass']/total
 state['rapfi_policy_proposal']=dict(evidence=eid,credits=credits,prior=prior,alias={'HURDLE96':'Q64'},scope='whole-game family association only; local paid prefix weights separate')
 w96.save(state);print('BANK96',state['bank'],'RAPFI_CREDIT',credits,flush=True)
if __name__=='__main__':main()
