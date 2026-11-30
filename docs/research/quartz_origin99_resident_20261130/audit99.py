from paths99 import *
from arena99 import check
import audit97 as prior,rap_compiled98 as fresh,weights99 as ww,weights95 as mh,policy98 as pol
from resident99 import *
from audit95 import replay_open,add,measure,agg
from data95 import lines
import collections as C,statistics as S,math
def verify_game(g,lane,m,hm,mods,ct):
 if lane=='NN':
  prior.verify(g,lane,m,hm,{},ct)
  for r in g['rows']:
   if r['arm'] in mods:
    a=r['receipt'];tr=a['trace99']
    if tr:
     assert tr[-1]['move']==r['move'] and tr[-1]['k']==r['cap'] and not tr[-1]['go']
     if tr[0]['target']==5:assert all(x['move']==x['base'] for x in tr)
     else:assert r['cap']==0
    else:assert r['calls']==0
  return
 b,h,w=replay_open(g['job']['opening'],15,5);color=g['color']
 for r in g['rows']:
  assert w is None and h==r['history'] and r['side']==1-2*(len(h)%2) and r['arm']==(g['arm'] if r['side']==color else 'B128')
  a=r['receipt'];assert a['history']==h==r['request']['history'] and a['best']==r['move'] and r['visits']==a['visits']
  assert min(r['calls'],r['cpu_ns'],r['wall_ns'])>=0
  if r['arm']=='TARGET_ALWAYS':fresh.verify(a,r['request'])
  elif r['arm'].startswith('RES_') or r['arm']=='BROAD4':
   verify_rap(a,r['request'])
   z=a.get('resident99')
   if z and not z.get('inactive'):
    ct['active:'+r['arm']]+=1;ct['skip:'+r['arm']]+=int(z['skipped']);ct['switch:'+r['arm']]+=int(z['played']!=z['incumbent']);ct['extra:'+r['arm']]+=z['extra']
  else:old.safe.verify(a,r['request'])
  assert r['calls']==a.get('physical_nn',a['NN_calls'])
  w=add(b,h,r['move'],15,5);ct.update(calls=r['calls'],moves=1)
 assert w==g['winner'] and w is not None and h==g['history'];ct['games']+=1
def main():
 p,m,rp,hm,mods96,mods,learn,z=check();l=read(D/'ARENA_LOCK99.json');assert l['freeze']==sha(D/'ARENA_FREEZE99.json') and l['source']==sha(D/'arena99.py')
 idx={'NN':{},'RAPFI':{}};ct=C.Counter()
 for f in l['files']:
  path=RUN/f['file'];assert sha(path)==f['sha256'];loc=C.Counter();lane=f['lane']
  for g in lines(path):
   verify_game(g,lane,m,hm,mods,loc);j=g['job'];assert j==p['nn' if lane=='NN' else 'rapfi'][j['id']] and j['split']=='ARENA'
   k=(j['id'],g.get('seed',0),g['arm'],g['color']);assert k not in idx[lane];idx[lane][k]=g
  for k in ('games','calls','moves'):assert loc[k]==f['counts'][k],(f['file'],k,loc[k],f['counts'][k])
  ct.update(loc)
 for k in ('games','calls','moves'):assert ct[k]==l['counts'][k]
 result={};fd={};diff=C.Counter()
 for k,g in idx['RAPFI'].items():
  if k[2]!='RES_GUARD':continue
  a=idx['RAPFI'][k[:2]+('RES_POOL',k[3])]
  assert g['history']==a['history'] and g['winner']==a['winner']
  for x,y in zip(g['rows'],a['rows']):
   assert (x['move'],x['visits'],x['route'])==(y['move'],y['visits'],y['route'])
   delta=y['calls']-x['calls'];assert delta>=0
   zz=x['receipt'].get('resident99');zy=y['receipt'].get('resident99')
   if zz and zz.get('skipped'):
    assert delta==zy['extra'] and zy['chosen']==zz['chosen'];diff['skips']+=1
   else:assert delta==0
   diff.update(saved=delta,moves=1)
  diff['games']+=1
 for lane,I in idx.items():
  price=p['price_nn' if lane=='NN' else 'price_rapfi'];base='B32' if lane=='NN' else 'B128';jobs=[j for j in p['nn' if lane=='NN' else 'rapfi'] if j['split']=='ARENA'];seeds=sorted(map(int,p['models'])) if lane=='NN' else [0];arms=z['nn_arms' if lane=='NN' else 'rapfi_arms'];out={};famdata={}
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
   q['net_vs_base']=q['utility']-b['utility'];q['call_saving_move']=1-q['calls_move']/b['calls_move']
  result[lane]=out;fd[lane]=famdata
 out=dict(counts=dict(ct),results=result,families=fd,guard_differential=dict(diff),lock=sha(D/'ARENA_LOCK99.json'),scope='all terminal same evaluator, mirror physical once, both seats summaries')
 dump(D/'AUDIT99.json',out)
 for lane,o in result.items():
  print(lane)
  for a,v in o.items():print(a,'score',round(v['score'],6),'calls/move',round(v['calls_move'],6),'calls/game',round(v['calls_game'],6),'CPU ms/move',round(v['cpu_ms_move'],6),'net/base',round(v['net_vs_base'],6),flush=True)
 print('COUNTS',dict(ct),'GUARD_DIFF',dict(diff),flush=True)
 spec={a:v['spec'] for a,v in mods.items()};f=fd['NN'];fam=sorted(f['N0']);credit={}
 for t in mh.TOKENS:
  yes=[a for a,s in spec.items() if t in s.values()];no=[a for a in spec if a not in yes]
  if yes and no:
   vals=[S.mean(f[a][k]['utility'] for a in yes)-S.mean(f[a][k]['utility'] for a in no) for k in fam]
   credit[t]=dict(mean=S.mean(vals),families=len(vals),yes=yes,no=no,scope='fresh NN challenger phenotype association')
 eid='99:fresh_arena:'+out['lock'];ww.update(eid,credit)
 s=read(ww.P);par=s['rapfi_policy_proposal'];loc=s['rapfi_resident_proposal'];r=fd['RAPFI'];families=sorted(r['Q64']);arms=['Q64','TARGET_ALWAYS','RES_INC','RES_GUARD','BROAD4','RES_LEARN']
 pm={'Q64':par['credits']['Q64']['mass'],'TARGET_ALWAYS':par['credits']['TARGET_ALWAYS']['mass'],'RES_INC':loc['credits']['INC']['mass'],'RES_GUARD':loc['credits']['GUARD']['mass'],'RES_LEARN':loc['credits']['LEARN']['mass'],'BROAD4':par['credits']['Q96']['mass']}
 cr={}
 for a in arms:
  v=[r[a][k]['utility']-S.mean(r[b][k]['utility'] for b in arms if b!=a) for k in families];mu=S.mean(v);n=len(v)
  cr[a]=dict(mean=mu,families=n,prior_mass=pm[a],mass=pm[a]*math.exp(max(-1,min(1,mu*n/(n+8)/.05))))
 total=sum(z['mass'] for z in cr.values())
 for v in cr.values():v['probability']=v['mass']/total
 s['rapfi_policy_proposal']=dict(evidence=eid,credits=cr,prior=par,local_prior=loc,alias={'RES_POOL':'RES_GUARD preserves pooled moves and costs no more'},scope='whole-game family association, previous mass mapping recorded; no duplicate pooled twin')
 ww.save(s);print('BANK99',s['bank'],'RAPFI',cr,flush=True)
if __name__=='__main__':main()
