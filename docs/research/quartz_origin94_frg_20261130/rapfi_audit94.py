"""Independent terminal/accounting and joint-law refit audit of actual Rapfi94 data."""
from paths94 import *
from rapfi94 import *
import numpy as np

def main():
 p=setup();old,locks=e.historical();old.update(j['family'] for j in e.read('PLAN.json')['jobs'])
 for path in sorted(D.parent.glob('*/RAPFI_PLAN*.json')):
  if path.parent!=D:old.update(j['family'] for j in read(path).get('jobs',[]) if isinstance(j.get('family'),str))
 families=[j['family'] for j in p['jobs']]
 assert len(families)==len(set(families))==44 and set(families).isdisjoint(old) and len(old)==p['prior_families']
 assert all(e.family(j['opening'])==j['family'] for j in p['jobs'])
 from audit_rapfi83 import a as proofaudit
 proofs={};counts=C.Counter();records={};used=[]
 def proof_content(z):
  if isinstance(z,dict):return {k:proof_content(v) for k,v in z.items() if k!="wall_ns"}
  if isinstance(z,list):return [proof_content(v) for v in z]
  return z
 def auditrow(r,h,j):
  assert r['receipt']['history']==h and r['request']['history'][:len(h)]==h and r['request']['seed']==e.seed(j,len(h))
  counts['request_history_aliases']+=int(r['request']['history']!=h)
  verify(r['receipt'],dict(r['request'],history=h.copy()));a=r['receipt'];assert r['nn']==a['NN_calls'] and r['move']==a['best']
  assert min(r[k] for k in ('cpu_ns','wall_ns','audit_cpu_ns','audit_wall_ns'))>=0
  if a.get('partial') is not None:
   key=tuple(h)
   if key not in proofs:proofs[key]=(proofaudit.replay_proof(h,15,a['partial']),a['partial'])
   bd,part=proofs[key];assert proof_content(part)==proof_content(a['partial'])
   if a['NN_calls']>0:assert r['move']==proofaudit.v.changed(a['original_move'],e.votes(a['result']),bd,15)
  counts['checked_rows']+=1;counts['nn']+=r['nn']
 def rows(g,opening,j):
  h=opening.copy()
  for r in g['rows']:
   assert r['request']['history']==g['history'] # frozen executed runner aliases final history; native receipt remains authoritative
   assert e.replay(h,'freestyle')[2] is None and r['move'] not in h
   assert r['ply']==len(h) and r['player']==e.replay(h,'freestyle')[1]
   auditrow(r,h,j);h.append(r['move'])
  w=e.replay(h,'freestyle')[2];assert w is not None and g['history']==h and g['winner']==w and sum(r['nn'] for r in g['rows'])==g['nn']
  counts['terminal_games']+=1
  return w
 for sp in ('TRAIN','CAL','ARENA'):
  lock=read(T/f'RAPFI_{sp}_LOCK.json');assert lock['source']==sha(D/'rapfi94.py') and lock['plan']==sha(D/'RAPFI_PLAN94.json')
  eps=[]
  for f in lock['files']:
   path=T/f['file'];assert sha(path)==f['sha256'];used.append(dict(file=f['file'],sha256=f['sha256']))
   eps.extend(e.raw(path))
  assert len(eps)==len([j for j in p['jobs'] if j['split']==sp])*2
  for ep in eps:
   if sp=='ARENA':
    assert set(ep)==set(ARMS)
    for arm,g in ep.items():
     j=g['job'];assert j in p['jobs'] and j['split']==sp;w=rows(g,j['opening'],j);assert g['score2']==1+g['color']*w
     rr=[r for r in g['rows'] if r['role']=='Q'];pr=[r['probe94'] for r in rr if r['probe94']]
     records.setdefault(arm,[]).append(dict(family=j['family'],score=g['score2']/2,own_nn=sum(r['nn'] for r in rr),own_moves=len(rr),cpu=sum(r['cpu_ns'] for r in rr)/1e9,audit_cpu=sum(r['audit_cpu_ns'] for r in rr)/1e9,wall=sum(r['wall_ns'] for r in rr)/1e9,buys=sum(r['buy'] for r in pr),probes=len(pr)))
    assert all(ep['Q64'][k]==ep['PROBE_LOW'][k] for k in ('history','winner','score2','nn'))
   else:
    j=ep['job'];assert j in p['jobs'] and j['split']==sp;h=j['opening'].copy()
    target=ep['pair']['history'] if ep['pair'] else h+[r['move'] for r in ep['screen']]
    for r in ep['screen']:
     assert r['request']['history']==target
     auditrow(r,h,j);h.append(r['move'])
    z=ep['pair']
    if z:
     for k in ('lo','hi'):
      assert z[k]['request']['history']==z['history']
      auditrow(z[k],z['history'],j)
     a,b=z['lo'],z['hi'];assert a['probe94']['prefix']==b['probe94']['prefix'] and z['features']==x(a['probe94']['prefix'])
     c0,c1=z['cont0'],z['cont1'];w0=rows(c0,z['history']+[a['move']],j)
     if not z['same']:w1=rows(c1,z['history']+[b['move']],j)
     else:assert c0==c1;w1=w0
     assert c0['payoff']==ep['color']*w0 and c1['payoff']==ep['color']*w1
     assert z['root_delta']==b['nn']-a['nn'] and z['future_delta']==c1['actor_nn']-c0['actor_nn']
     assert z['delta']==[c1['payoff']-c0['payoff'],z['root_delta']+z['future_delta']]
     assert all(c['actor_nn']==sum(r['nn'] for r in c['rows'] if r['role']=='Q') for c in (c0,c1))
     assert z['same']==(a['move']==b['move']) and z['root_delta']>=0
     assert z['nn']==a['nn']+b['nn']+c0['nn']+(0 if z['same'] else c1['nn'])
     counts[sp+'_pairs']+=1;counts[sp+'_changed']+=not z['same']
  expected=lock['counts'];assert len(eps)==expected['episodes']
  if sp=='ARENA':assert sum(g['nn'] for ep in eps for g in ep.values())==expected['nn']
  else:assert sum(sum(r['nn'] for r in ep['screen']) for ep in eps)==expected['screen_nn'] and sum(ep['pair']['nn'] if ep['pair'] else 0 for ep in eps)==expected['pair_nn']
 tr=pairs('TRAIN');ca=pairs('CAL');ct=C.Counter(f for f,z in tr);refit=fit([(z['features'],z['delta'],1/ct[f]) for f,z in tr],['PROBE94_FIRST'])
 frozen=read(D/'RAPFI_TRAIN_MODEL94.json');m=read(D/'RAPFI_MODEL94.json');assert refit==frozen['model']==m['model']
 assert m['cal']=={a:stat(ca,refit,a) for a in ('Q64','PROBE_ALWAYS','PROBE_LEARN')}
 assert m['train_model']==sha(D/'RAPFI_TRAIN_MODEL94.json') and m['cal_lock']==sha(T/'RAPFI_CAL_LOCK.json')
 rng=np.random.default_rng(9494);fam=sorted({z['family'] for z in records['Q64']});idx=rng.integers(0,len(fam),(4000,len(fam)))
 fields=('score','own_nn','own_moves','cpu','audit_cpu','wall','buys','probes');mat={a:np.array([[sum(z[k] for z in rs if z['family']==f)/2 for k in fields] for f in fam]) for a,rs in records.items()}
 stats={}
 for a,arr in mat.items():
  z=arr.mean(0);stats[a]={k:float(v) for k,v in zip(fields,z)};stats[a]['nn_per_move']=float(z[1]/z[2]);stats[a]['games']=len(records[a])
 comparisons={}
 for a,b in [('PROBE_LEARN','Q64'),('PROBE_ALWAYS','Q64'),('SELECT','Q96'),('Q64','Q96'),('PROBE_LOW','Q64')]:
  x0,y0=mat[a],mat[b];x1=x0[idx].mean(1);y1=y0[idx].mean(1)
  delta=x1[:,0]-y1[:,0];saving=1-(x1[:,1]/x1[:,2])/(y1[:,1]/y1[:,2]);net=2*delta-PRICE*(x1[:,1]-y1[:,1])
  ci=lambda x:list(map(float,np.quantile(x,[.025,.975])))
  comparisons[a+'_vs_'+b]=dict(score_difference=float(x0[:,0].mean()-y0[:,0].mean()),score_ci=ci(delta),nn_per_move_saving=float(1-(x0[:,1].mean()/x0[:,2].mean())/(y0[:,1].mean()/y0[:,2].mean())),nn_per_move_saving_ci=ci(saving),signed_net_difference=float(2*(x0[:,0]-y0[:,0]).mean()-PRICE*(x0[:,1]-y0[:,1]).mean()),signed_net_ci=ci(net),scope='paired family percentile bootstrap, marginal exploratory intervals, no simultaneous/P2 certificate')
 z=dict(status='pass_scoped',selected=m['selected'],counts=dict(counts),unique_proof_histories=len(proofs),raw=used,stats=stats,comparisons=comparisons,train=m['train'],cal=m['cal'],prior_family_nonoverlap_verified=True,source=sha(D/'rapfi94.py'),auditor=sha(D/'rapfi_audit94.py'),binary=sha(T/'mcts_rapfi94'),timing='execution excludes independent receipt/proof audit; CPU sum parent+engine+bridge; per own root',P2='unresolved original A1 anchor and separate preregistered NI gate')
 (D/'RAPFI_AUDIT94.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('RAPFI94 AUDIT',json.dumps(dict(selected=z['selected'],counts=z['counts'],stats=stats,comparisons=comparisons),sort_keys=True),flush=True)
if __name__=='__main__':main()
