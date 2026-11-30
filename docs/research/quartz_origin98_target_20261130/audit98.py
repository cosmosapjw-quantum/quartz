from paths98 import *
from arena98 import check
import audit97 as prev,rap_compiled98 as rap,weights98 as ww,weights95 as mh,live95 as old
from audit95 import replay_open,add,measure,agg
from data95 import lines
import collections as C,statistics,math
def verify_target_game(g,ct):
 b,h,w=replay_open(g['job']['opening'],15,5);color=g['color']
 for r in g['rows']:
  assert w is None and r['history']==h and r['side']==1-2*(len(h)%2) and r['arm']==(g['arm'] if r['side']==color else 'B128')
  a=r['receipt'];assert a['history']==h and r['request']['history']==h and a['best']==r['move'] and a['visits']==r['visits']
  assert min(r['cpu_ns'],r['wall_ns'],r['calls'])>=0
  if r['arm'].startswith('TARGET_'):
   rap.verify(a,r['request']);assert r['calls']==a.get('physical_nn',a['NN_calls'])
   z=a.get('target98')
   if z:
    ct['target_exposure:'+r['arm']]+=1;ct['target_buy:'+r['arm']]+=int(z['buy']);ct['target_switch:'+r['arm']]+=int(z['switched']);ct['target_direct:'+r['arm']]+=int(z.get('direct',False));ct['target_extra:'+r['arm']]+=z['extra_nn']
  else:
   old.safe.verify(a,r['request']);assert r['calls']==a['NN_calls']
  w=add(b,h,r['move'],15,5);ct['calls']+=r['calls'];ct['moves']+=1
 assert w==g['winner'] and w is not None and h==g['history'];ct['games']+=1
def main():
 p,m,rp,hm,mods,mods96,rm,z=check();l=read(RUN/'ARENA_LOCK.json');assert l['freeze']==sha(D/'ARENA_FREEZE98.json') and l['source']==sha(D/'arena98.py')
 idx={'NN':{},'RAPFI':{}};ct=C.Counter()
 for f in l['files']:
  path=RUN/f['file'];assert sha(path)==f['sha256'];loc=C.Counter();lane=f['lane']
  for g in lines(path):
   if lane=='RAPFI' and g['arm'].startswith('TARGET_'):verify_target_game(g,loc)
   else:prev.verify(g,lane,m,hm,mods,loc)
   j=g['job'];assert j==p['nn' if lane=='NN' else 'rapfi'][j['id']] and j['split']=='ARENA'
   key=(j['id'],g.get('seed',0),g['arm'],g['color']);assert key not in idx[lane];idx[lane][key]=g
  for k in ('games','calls','moves'):assert loc[k]==f['counts'][k],(f['file'],k,loc[k],f['counts'][k])
  ct.update(loc)
 for k in ('games','calls','moves'):assert ct[k]==l['counts'][k]
 diffs=C.Counter();diff_rows=[]
 for k,g in idx['RAPFI'].items():
  if k[2]!='TARGET_COMPILED':continue
  b=idx['RAPFI'][k[:2]+('TARGET_LEARN',k[3])]
  assert g['history']==b['history'] and g['winner']==b['winner']
  for a,r in zip(g['rows'],b['rows']):
   assert all(a[x]==r[x] for x in ('history','move','visits','route'))
   dr=r['calls']-a['calls'];assert dr>=0
   z0=a['receipt'].get('target98');z1=r['receipt'].get('target98')
   if z0 and z0.get('direct'):
    assert z1['buy'] and z1['switched'] and dr==z1['extra_nn']==6;diffs['compiled_direct']+=1
   else:assert dr==0
   diffs['saved_calls']+=dr;diffs['moves']+=1
  diffs['games']+=1
 result={};fd={}
 for lane,I in idx.items():
  price=p['price_nn' if lane=='NN' else 'price_rapfi'];base='B32' if lane=='NN' else 'B128'
  jobs=[j for j in p['nn' if lane=='NN' else 'rapfi'] if j['split']=='ARENA'];seeds=sorted(map(int,p['models'])) if lane=='NN' else [0];arms=read(D/'ARENA_FREEZE98.json')['nn_arms' if lane=='NN' else 'rapfi_arms'];out={};famdata={}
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
   q['call_saving_move']=1-q['calls_move']/b['calls_move'];q['cpu_saving_move']=1-q['cpu_ms_move']/b['cpu_ms_move'];q['net_vs_base']=q['utility']-b['utility'];q['time_priced_utility']=q['utility']-p['time_price']*q['cpu_ms_game']
  result[lane]=out;fd[lane]=famdata
 a=dict(lock=sha(RUN/'ARENA_LOCK.json'),counts=dict(ct),results=result,families=fd,compiled_differential=dict(diffs),scope='terminal paired same evaluator; physical NN includes child targets, no double counting mirror, no post-hoc promotion')
 dump(D/'AUDIT98.json',a)
 for lane,o in result.items():
  print(lane)
  for k,v in o.items():print(k,'score',round(v['score'],6),'calls/move',round(v['calls_move'],6),'calls/game',round(v['calls_game'],6),'CPU ms/move',round(v['cpu_ms_move'],6),'net/base',round(v['net_vs_base'],6),flush=True)
 print('COUNTS',dict(ct),'COMPILED_DIFF',dict(diffs),flush=True)
 spec={a:v['spec'] for a,v in mods.items()};fs=fd['NN'];fam=sorted(fs['C0']);credit={}
 for t in mh.TOKENS:
  yes=[a for a,s in spec.items() if t in s.values()];no=[a for a in spec if a not in yes]
  if not yes or not no:continue
  vals=[statistics.mean(fs[a][f]['utility'] for a in yes)-statistics.mean(fs[a][f]['utility'] for a in no) for f in fam]
  credit[t]=dict(mean=statistics.mean(vals),families=len(vals),yes=yes,no=no,scope='fresh challenger phenotype association')
 eid='98:fresh_arena:'+a['lock'];ww.update(eid,credit)
 s=read(ww.P);prior=s['rapfi_policy_proposal'];local=s['rapfi_target_proposal'];r=fd['RAPFI'];families=sorted(r['Q64']);arms=['Q64','Q96','H97','TARGET_ALWAYS','TARGET_COMPILED'];cr={}
 for arm in arms:
  vals=[r[arm][f]['utility']-statistics.mean(r[b][f]['utility'] for b in arms if b!=arm) for f in families]
  mu=statistics.mean(vals);n=len(vals)
  pm=prior['credits'][arm]['mass'] if arm in prior['credits'] else local['credits']['ALWAYS' if arm=='TARGET_ALWAYS' else 'LEARN']['mass']
  cr[arm]=dict(mean=mu,families=n,prior_mass=pm,mass=pm*math.exp(max(-1,min(1,mu*n/(n+8)/.05))))
 total=sum(v['mass'] for v in cr.values())
 for v in cr.values():v['probability']=v['mass']/total
 s['rapfi_policy_proposal']=dict(evidence=eid,credits=cr,prior=prior,target_prior=local,alias={'TARGET_LEARN':'TARGET_COMPILED has same realized actions and lower evaluator cost'},scope='whole-game family association; duplicate readout twin not counted again')
 ww.save(s);print('BANK98',s['bank'],'RAPFI_CREDIT',cr,flush=True)
if __name__=='__main__':main()
