"""Receipt-first final audit and paired family inference. No model refitting."""
from paths90 import D,T,ROOT,P89,read,sha,family
from common90 import outcome
from policy90 import delta,metrics,choose_root
from arena90 import compare_games
import json,gzip,collections as C
import numpy as np

def rows(path):
 with gzip.open(path,'rt') as f:
  for line in f:yield json.loads(line)

def checked_rows(split,arena=False):
 lock=read(T/f'{split}_LOCK.json');assert lock['plan']==sha(D/'PLAN90.json')
 checks={'runner':'arena90.py' if arena else 'collect90.py','common':'common90.py','bridge':'bridge90.py'}
 for k,f in checks.items():assert lock[k]==sha(D/f),(split,k)
 assert lock['binary']==sha(T/'mcts_demo')
 if arena:assert lock['model']==sha(D/'MODEL90.json') and lock['policy']==sha(D/'policy90.py')
 else:assert lock['ga']==sha(D/'GA90.json')
 for z in lock['files']:
  assert sha(T/z['file'])==z['sha256']
  yield from rows(T/z['file'])

def check_game(g,start,ct):
 h=start.copy();own=0;alln=0
 for r in g['rows']:
  assert outcome(h) is None and r['history']==h and len(set(h))==len(h)
  side=1-2*(len(h)%2);assert r['player']==side and (r['arm']=='Q')==(side==g['color'])
  assert r['played'] not in h and 0<=r['played']<49
  cc=r['cache_receipt'];keys=[(a,b,p,tuple(m)) for a,b,p,m in cc['keys']]
  unique=set();hits=[]
  for i,k in enumerate(keys):
   if k in unique:hits.append(i)
   unique.add(k)
  assert len(unique)==cc['physical']==r['actual_nn'] and hits==cc['hit_indices']
  assert len(keys)==cc['logical'] and cc['logical']==cc['physical']+cc['hits']
  alln+=r['actual_nn'];own+=r['actual_nn'] if r['arm']=='Q' else 0
  h.append(r['played']);ct['move_receipts']+=1;ct['cache_keys']+=len(keys)
 assert h==g['history'] and outcome(h)==g['winner'] and g['payoff']==g['color']*g['winner']
 assert g['score2']==1+g['payoff']
 assert own==g['own_nn'] and alln==g['nn']
 ct['terminal_games']+=1;ct['move_physical']+=alln

def dataset(split):
 p=read(D/'PLAN90.json');ct=C.Counter();root_rows=[];seen=set();tel=[];rootstat={}
 for ep in checked_rows(split):
  j=ep['job'];key=(j['id'],ep['seed'],ep['color']);assert key not in seen;seen.add(key)
  assert j in p['jobs'] and j['split']==split and ep['seed'] in p['seeds']
  base,full=ep['base_game'],ep['full_game'];check_game(base,j['opening'],ct);check_game(full,j['opening'],ct)
  own=[r for r in base['rows'] if r['arm']=='Q']
  covered=[tuple(r['history']) for r in ep['roots']]+[tuple(r['history']) for r in ep['zero_contributions']]
  assert len(covered)==len(set(covered))==len(own)
  assert set(covered)=={tuple(r['history']) for r in own}
  sums=C.Counter();cost=0
  for r in ep['roots']:
   assert r['family']==ep['family'] and r['color']==ep['color'] and r['seed']==ep['seed']
   for a,cont in r['cont'].items():
    for mode,g in cont.items():
     assert g['forced']==int(a) and g['actor']==ep['color'] and g['color']==ep['color']
     assert g['mode']==mode and int(a) not in r['history'];check_game(g,r['history']+[int(a)],ct)
   assert r['label_nn']==sum(g['nn'] for cont in r['cont'].values() for g in cont.values())
   expected=r['full_prefix_receipt']['actual_nn']+sum(v['actual_nn'] for v in r['native_receipts'].values())+r['label_nn']
   assert r['collection_nn']==expected;cost+=expected
   for mode in ('GEOM','FULL_G','C0'):
    for name in r['choices']:
     if name=='GEOM':continue
     dy,dn=delta(r,name,mode);assert r['contrasts'][mode][name]==dict(d=dy,n=dn)
    dy,dn=delta(r,'FULL_G',mode);sums[mode]+=100*dy-dn
   for name in ('NEXT','FULL','FULL_G'):
    d,n=delta(r,name,'GEOM');d0,n0=delta(r,name,'C0');z=100*d-n;z0=100*d0-n0
    q=rootstat.setdefault(name,C.Counter());q['roots']+=1;q['positive_net']+=int(z>0);q['negative_net']+=int(z<0)
    q['payoff_gains']+=int(d>0);q['payoff_losses']+=int(d<0);q['sign_reversal_C0']+=int(z*z0<0)
    q['payoff_label_disagreement_C0']+=int(d!=d0);q['integer_net_sum']+=z
   root_rows.append(r)
  lhs=100*(full['payoff']-base['payoff'])-(full['own_nn']-base['own_nn'])
  assert lhs==sums['FULL_G']==ep['telescope']['lhs_int']==ep['telescope']['rhs_int']
  assert dict(sums)==ep['telescope']['surrogate_int'] or all(sums[k]==v for k,v in ep['telescope']['surrogate_int'].items())
  program=sum(r['full_prefix_receipt']['actual_nn']+sum(v['actual_nn'] for v in r['native_receipts'].values()) for r in ep['roots'])
  program+=sum(z['nn'] for z in ep['zero_contributions'] if z['kind']=='COMMON_STAGE4')
  continuation=sum(r['label_nn'] for r in ep['roots']);game=base['nn']+full['nn']
  observed=dict(program_nn=program,continuation_nn=continuation,game_nn=game,verification_nn=0,physical=program+continuation+game,
   games=2+sum(len(v) for r in ep['roots'] for v in r['cont'].values()),native_programs=sum(len(r['native_receipts']) for r in ep['roots']))
  assert all(ep['counts'][k]==v for k,v in observed.items()),(split,key,observed,ep['counts'])
  for k in ('program_nn','continuation_nn','game_nn','physical','native_programs'):ct[k]+=observed[k]
  ct['episodes']+=1;ct['own_turns']+=len(own);ct['eligible_roots']+=len(ep['roots']);ct['zero_roots']+=len(ep['zero_contributions'])
  ct['nonzero_episode_delta']+=int(lhs!=0);ct['payoff_changed_games']+=int(full['payoff']!=base['payoff'])
  ct['C0_telescope_mismatch']+=int(lhs!=sums['C0']);ct['GEOM_telescope_mismatch']+=int(lhs!=sums['GEOM'])
  tel.append(dict(job=j['id'],seed=ep['seed'],color=ep['color'],lhs=lhs,sums=dict(sums)))
 expected={(j['id'],s,c) for j in p['jobs'] if j['split']==split for s in p['seeds'] for c in (1,-1)}
 assert seen==expected
 lock=read(T/f'{split}_LOCK.json')['counts']
 assert all(ct[k]==lock[k] for k in ('episodes','zero_roots','program_nn','continuation_nn','game_nn','physical','native_programs'))
 assert ct['eligible_roots']==lock['roots'] and ct['terminal_games']==lock['games']
 assert ct['move_physical']==ct['continuation_nn']+ct['game_nn']
 model=read(D/'MODEL90.json');result={a:metrics(root_rows,[choose_root(g['model'],r,g['spec'])[0] for r in root_rows]) for a,g in model['grammars'].items()}
 result.update({a:metrics(root_rows,[a]*len(root_rows)) for a in ['GEOM','NEXT','FULL','FULL_G',model['native']]})
 return dict(counts=dict(ct),root_diagnostics={k:dict(v) for k,v in rootstat.items()},root_metrics=result,
  eligible_families=len({r['family'] for r in root_rows}),root_count=len(root_rows),telescope=tel)

FIELDS=('games','score','nn','moves','cpu_ms','wall_ms','bytes')
def game_vector(g):
 own=[r for r in g['rows'] if r['arm']=='Q']
 return np.array([1,g['score2']/2,g['own_nn'],len(own),sum(r['cpu_ns'] for r in own)/1e6,
  sum(r['wall_ns'] for r in own)/1e6,sum(r['wire_bytes'] for r in own)],float)
def aggregate(a):
 g,score,nn,moves,cpu,wall,size=map(float,a)
 return dict(games=int(g),score=score/g,own_nn=int(nn),own_moves=int(moves),nn_per_move=nn/moves,
  nn_per_game=nn/g,cpu_ms_per_game=cpu/g,wall_ms_per_game=wall/g,bytes_per_game=size/g)
def effect(a,b):
 return np.stack([a[...,1]/a[...,0]-b[...,1]/b[...,0],1-(a[...,2]/a[...,0])/(b[...,2]/b[...,0]),
  1-(a[...,2]/a[...,3])/(b[...,2]/b[...,3]),1-(a[...,4]/a[...,0])/(b[...,4]/b[...,0]),
  1-(a[...,5]/a[...,0])/(b[...,5]/b[...,0]),1-(a[...,6]/a[...,0])/(b[...,6]/b[...,0])],axis=-1)

def infer(groups,names,reference_pairs,p):
 ids=sorted(groups);a=np.array([[groups[f][k] for k in names] for f in ids]);n=len(ids)
 rng=np.random.default_rng(p['bootstrap_seed']);ix=rng.integers(n,size=(p['bootstrap_reps'],n))
 boot=a[ix].sum(axis=1);weights=rng.exponential(size=(p['bootstrap_reps'],n));weights/=weights.sum(axis=1,keepdims=True)
 bayes=np.einsum('rf,fak->rak',weights,a)*n
 out={}
 for name,ref in reference_pairs:
  i,j=names.index(name),names.index(ref);delta=effect(a.sum(axis=0)[i],a.sum(axis=0)[j])
  bs=effect(boot[:,i],boot[:,j]);bb=effect(bayes[:,i],bayes[:,j]);lo,hi=np.quantile(bs,[.025,.975],axis=0)
  def utility_diff(x,y):return 2*(x[...,1]/x[...,0]-y[...,1]/y[...,0])-p['price']*(x[...,2]/x[...,0]-y[...,2]/y[...,0])
  unet=utility_diff(a.sum(axis=0)[i],a.sum(axis=0)[j]);ubs=utility_diff(boot[:,i],boot[:,j]);ubb=utility_diff(bayes[:,i],bayes[:,j])
  out[name+'_vs_'+ref]=dict(point=delta.tolist(),ci95_low=lo.tolist(),ci95_high=hi.tolist(),
   priced_utility=dict(point=float(unet),ci95=np.quantile(ubs,[.025,.975]).tolist(),prob_positive=float(np.mean(ubb>0)),
    units='signed terminal payoff minus price times own physical NN calls, per game',price=p['price'],
    scope='descriptive held-out comparison using frozen price; no post-test model selection; marginal intervals, not multiplicity-adjusted'),
   bayesian_bootstrap=dict(prob_score_NI=float(np.mean(bb[:,0]>=-p['ni_margin'])),
    prob_NNmove_saving30_and_scoreNI=float(np.mean((bb[:,0]>=-p['ni_margin'])&(bb[:,2]>=p['saving_min']))),
    scope='conditional Bayesian bootstrap over observed independent opening-family support; not a population guarantee'))
 return dict(families=n,fields=['score_difference','nn_per_game_saving','nn_per_move_saving','cpu_saving','wall_saving','wire_saving'],comparisons=out,
  totals={k:aggregate(a.sum(axis=0)[i]) for i,k in enumerate(names)},family_sums={str(k):{n:v.tolist() for n,v in q.items()} for k,q in groups.items()})

def arena():
 p=read(D/'PLAN90.json');m=read(D/'MODEL90.json');names=m['arena_arms'];groups={};ct=C.Counter();seen=set();wins={k:C.Counter() for k in names}
 for ep in checked_rows('ARENA',True):
  assert set(ep)==set(names);g=ep['GEOM'];j=g['job'];key=(j['id'],g['seed'],g['color']);assert key not in seen;seen.add(key)
  assert j in p['jobs'] and j['split']=='ARENA';compare_games(ep)
  for name,g in ep.items():
   assert g['job']==j and g['seed']==key[1] and g['color']==key[2];check_game(g,j['opening'],ct)
   groups.setdefault(j['id'],{}).setdefault(name,np.zeros(7));groups[j['id']][name]+=game_vector(g)
   wins[name][str(g['score2'])]+=1
   for r in g['rows']:
    if r['arm']=='Q' and r.get('rescue90',{}).get('rescued'):ct[name+'_rescues']+=1
    if name=='COMPACT_GEOM' and r['arm']=='Q' and 'geom89' in r:
     ct['native_decisions']+=len(r['geom89']['decisions']);ct['fallback_decisions']+=sum(not d['native'] for d in r['geom89']['decisions'])
  ct['paired_episodes']+=1
 expected={(j['id'],s,c) for j in p['jobs'] if j['split']=='ARENA' for s in p['seeds'] for c in (1,-1)}
 assert seen==expected
 lock=read(T/'ARENA_LOCK.json')['counts']
 assert ct['paired_episodes']==lock['episodes'] and ct['terminal_games']==lock['games']
 assert ct['move_receipts']==lock['moves'] and ct['move_physical']==lock['physical']
 pairs=[('COMPACT_GEOM','NATIVE_GEOM'),('COMPACT_GEOM','GEOM'),('COMPACT_GEOM','KX5'),('FULL_G','GEOM'),(m['native'],'GEOM')]
 pairs.extend((a,'GEOM') for a in names if a not in ('GEOM','NATIVE_GEOM','COMPACT_GEOM','KX5','FULL_G',m['native']))
 out=infer(groups,names,pairs,p);out.update(counts=dict(ct),outcomes={k:dict(v) for k,v in wins.items()})
 return out

def overlap():
 p=read(D/'PLAN90.json');prior=set()
 for f,h in p['prior_locks'].items():
  assert sha(ROOT/f)==h
  js=read(ROOT/f).get('jobs',[])
  if not isinstance(js,list):continue
  for j in js:
   x=j.get('opening') if isinstance(j,dict) else None
   if isinstance(x,list) and len(x)==4 and all(type(a)==int and 0<=a<49 for a in x):prior.add(family(x))
 current=[family(j['opening']) for j in p['jobs']]
 assert len(set(current))==len(current)==104 and not prior&set(current)
 return dict(historical=len(prior),current=len(current),overlap=0)

def main():
 out=dict(overlap=overlap(),splits={split:dataset(split) for split in ('TRAIN','CAL','TEST')},arena=arena(),
  sources={name:sha(D/name) for name in ('PLAN90.json','MODEL90.json','BINARY90.json','policy90.py','fit90.py','collect90.py','arena90.py','common90.py','bridge90.py','audit90.py')})
 (D/'AUDIT90.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('AUDIT90 exact receipts PASS',out['overlap'])
 for split,x in out['splits'].items():print(split,x['counts'],'root_families',x['eligible_families'])
 print('ARENA',json.dumps(out['arena']['totals'],sort_keys=True))
 print('COMPARISONS',json.dumps(out['arena']['comparisons'],sort_keys=True))
if __name__=='__main__':main()
