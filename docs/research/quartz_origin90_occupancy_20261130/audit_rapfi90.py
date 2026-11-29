"""Frozen same-evaluator Rapfi audit: proof, wave budgets, full games and paired families."""
from paths90 import D,T,P88,ROOT,read,sha
from data83 import raw
from audit_rapfi88 import row,a
from rapfi90 import setup,e
import collections as C,json,subprocess,numpy as np,hashlib,time
FREEZE='922e7733c3b5a20f5ef398ba3d50ff4572b82128'
METRICS=['score_difference','nn_saving_per_game','nn_saving_per_move']

def frozen():
 p=setup();lock=read(T/'RAPFI_ARENA_LOCK.json')
 assert lock['model']==sha(P88/'RAPFI_MODEL88.json')==p['model']
 assert lock['source']==sha(D/'rapfi90.py') and lock['plan']==sha(D/'RAPFI_PLAN90.json')
 assert p['table']==read(P88/'RAPFI_MODEL88.json')['table']
 assert p['arms']==['Q64','Q96','ADAPT']
 for name in ('RAPFI_PLAN90.json','rapfi90.py'):
  rel=str((D/name).relative_to(ROOT))
  assert subprocess.check_output(['git','show',FREEZE+':'+rel],cwd=ROOT)==(D/name).read_bytes()
 tree=subprocess.check_output(['git','ls-tree','-r','--name-only',FREEZE,str(D.relative_to(ROOT))],cwd=ROOT,text=True)
 assert not any('/RAPFI_ARENA_' in x for x in tree.splitlines())
 prior,locks=e.historical();prior.update(j['family'] for j in e.read('PLAN.json')['jobs'])
 for path in sorted(D.parent.glob('*/RAPFI_PLAN*.json')):
  if path.parent==D:continue
  n=len(prior);prior.update(j['family'] for j in read(path).get('jobs',[]) if isinstance(j.get('family'),str))
  if len(prior)>n:locks.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),added=len(prior)-n))
 assert locks==p['prior_locks'] and len(prior)==p['prior_families']
 for q in p['prior_locks']:assert sha(ROOT/q['path'])==q['sha256']
 families=set()
 for j in p['jobs']:
  assert j['split']=='ARENA' and len(j['opening'])==6 and j['family']==e.family(j['opening'])
  assert j['family'] not in prior and j['family'] not in families
  assert sorted(j['color_order'])==[-1,1] and set(j['arm_order'])==set(p['arms'])
  families.add(j['family'])
 assert len(families)==len(p['jobs'])==64
 return p,lock,dict(fresh_families=64,prior_families=len(prior),canonical_overlap=0,canonical_reconstructed=True)

def main():
 started=time.monotonic();p,l,overlap=frozen();a.CT.clear()
 print('FROZEN',json.dumps(overlap),flush=True)
 fam=C.defaultdict(lambda:C.defaultdict(C.Counter));total=C.Counter();same=C.Counter();discord=C.Counter();seen=set();provenance=[]
 for f in l['files']:
  runtime=T/f['file'];assert sha(runtime)==f['sha256']
  archived=D/f['file']
  if archived.exists():assert sha(archived)==f['sha256']
  ct=C.Counter()
  for ep in raw(runtime):
   assert set(ep)==set(p['arms']);g0=ep['Q96'];j,color=g0['job'],g0['color'];key=(j['id'],color)
   assert j in p['jobs'] and key not in seen and color in (-1,1);seen.add(key)
   for k,g in ep.items():
    assert g['mode']==g['policy']==k and g['job']==j and g['color']==color
    h=j['opening'].copy();c=C.Counter();cap=p['table'] if k=='ADAPT' else int(k[1:])
    for r in g['rows']:
     side=1-2*(len(h)%2);q=side==color
     if r.get('native') is not None:assert r['native']['seed']==e.seed(j,len(h))
     c.update(row(r,h,color,cap))
     if q and r['nn']>0:c['cap'+str(r['selected_cap'])]+=1
     assert r['move'] not in h;h.append(r['move'])
    aa,bb,w=a.v.replay(h,15)
    assert w==g['winner'] and (w or aa|bb==a.v.G[15][1])
    assert h==g['history'] and g['score2']==1+color*w and g['nn']==c['Qnn']+c['Bnn']
    c['games']=1;c['score2']=g['score2'];c['wins']=int(color*w==1);c['draws']=int(w==0);c['losses']=int(color*w==-1)
    fam[j['id']][k].update(c);ct['games']+=1;ct['moves']+=c['moves'];ct['nn']+=g['nn']
    same[k]+=all(g[z]==g0[z] for z in ('history','score2','nn'));discord[k]+=g['score2']!=g0['score2']
   ct['episodes']+=1
  assert dict(ct)==f['counts'];total.update(ct)
  provenance.append(dict(file=f['file'],sha256=f['sha256'],counts=dict(ct),archive_present=archived.exists()))
  print('SHARD',f['file'],json.dumps(dict(ct)),flush=True)
 assert dict(total)==l['counts'] and len(seen)==128 and len(fam)==64
 assert seen=={(j['id'],color) for j in p['jobs'] for color in (-1,1)}
 assert all(fam[i][k]['games']==2 for i in fam for k in p['arms'])
 def stat(c):
  return dict(games=c['games'],score=c['score2']/2/c['games'],wins=c['wins'],draws=c['draws'],losses=c['losses'],
   nn_game=c['Qnn']/c['games'],nn_move=c['Qnn']/c['Qmoves'],own_nn=c['Qnn'],own_moves=c['Qmoves'],
   cpu_ms_game=c['Qcpu_ns']/c['games']/1e6,wall_ms_game=c['Qwall_ns']/c['games']/1e6,
   cap_hist={str(k):c['cap'+str(k)] for k in (64,96)})
 totals={k:sum((fam[i][k] for i in fam),C.Counter()) for k in p['arms']}
 stats={k:stat(c) for k,c in totals.items()}
 ids=sorted(fam);arms=p['arms'];columns=['score2','games','Qnn','Qmoves']
 x=np.array([[[fam[i][k][v] for v in columns] for i in ids] for k in arms],dtype=float)
 def metrics(weights):
  z=np.einsum('df,afc->dac',weights,x)
  score=z[:,:,0]/2/z[:,:,1];ng=z[:,:,2]/z[:,:,1];nm=z[:,:,2]/z[:,:,3]
  ref=arms.index('Q96')
  return {k:np.stack((score[:,j]-score[:,ref],1-ng[:,j]/ng[:,ref],1-nm[:,j]/nm[:,ref]),axis=1) for j,k in enumerate(arms) if k!='Q96'}
 point={k:v[0].tolist() for k,v in metrics(np.ones((1,64))).items()}
 rng=np.random.default_rng(2026113090)
 weights=rng.multinomial(64,np.full(64,1/64),size=4000)
 boot=metrics(weights)
 ci={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in boot.items()}
 brng=np.random.default_rng(2026113091);bayes=metrics(brng.dirichlet(np.ones(64),size=4000))
 posterior={}
 for k,v in bayes.items():
  ni=v[:,0]>-.05;save=v[:,2]>=.30
  posterior[k]=dict(credible_interval95=np.quantile(v,[.025,.975],axis=0).tolist(),
   prob_score_noninferior=float(ni.mean()),prob_nn_move_saving30=float(save.mean()),
   prob_joint=float((ni&save).mean()))
 out=dict(arena=dict(total),stats=stats,same_q96=dict(same),discord=dict(discord),
  point=point,ci=ci,metrics=METRICS,bootstrap=dict(draws=4000,seed=2026113090,unit='opening family with both seats retained',interval='pointwise percentile95'),
  bayesian_bootstrap=dict(draws=4000,seed=2026113091,prior='Dirichlet(1,...,1) over64 observed families',
   interpretation='Conditional empirical-family uncertainty; no model of unseen families or deterministic evaluator misspecification',results=posterior),
  proof=dict(a.CT),opening_nonoverlap=overlap,frozen_model=p['model'],frozen_binary=p['binary_sha256'],
  frozen_bridge=p['bridge_sha256'],freeze_commit=FREEZE,plan=sha(D/'RAPFI_PLAN90.json'),runner=sha(D/'rapfi90.py'),
  audit_source=sha(D/'audit_rapfi90.py'),raw_lock=sha(T/'RAPFI_ARENA_LOCK.json'),raw_files=provenance,
  reused_audit_sources={str(path.relative_to(ROOT)):sha(path) for path in (P88/'audit_rapfi88.py',D.parent/'quartz_origin83_action_20261129/audit_rapfi83.py',D.parent/'quartz_kinetic58_stop_20261128/audit58.py')},
  validation_scope='All9982 move receipts: independent coordinate legality/proofs, native vote/wave budgets,seed consistency,terminal whole games,actual NNUE totals. Rapfi format contains no per-leaf cache-key log.',
  fitting=False,new_games=0,elapsed_seconds=time.monotonic()-started)
 (D/'RAPFI_AUDIT90.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('RAPFI AUDIT',json.dumps(out,sort_keys=True,allow_nan=False),flush=True)
if __name__=='__main__':main()
