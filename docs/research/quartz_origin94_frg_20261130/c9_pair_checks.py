from pathlib import Path
import sys,json,gzip,hashlib,collections
R=Path('/home/cosmosapjw/quantum/research/quartz_origin77_context_20261129');D=R/'docs/research/quartz_origin94_frg_20261130';T=R.parent/'quartz_origin94_frg_run_20261130'
sys.path.insert(0,str(D));import paths94
from rapfi94 import x as probe_features
rd=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
counts=collections.Counter();out={}
plan=rd(D/'PLAN94.json');cand=rd(D/'CANDIDATES94.json')
for sp in ('CAL','ARENA'):
 lock=rd(T/(sp+'_LOCK.json'));seen=set()
 for shard in lock['files']:
  f=T/shard['file'];assert sha(f)==shard['sha256']
  with gzip.open(f,'rt') as stream:
   for line in stream:
    ep=json.loads(line);base=ep['COMPACT_GEOM'];j=base['job'];key=(j['id'],base['seed'],base['color'])
    assert key not in seen and set(ep)==set(cand['arms']);seen.add(key)
    assert j in plan['jobs'] and j['split']==sp
    for arm,g in ep.items():
     assert g['job']==j and g['seed']==base['seed'] and g['color']==base['color'] and g['policy']==arm
     h=j['opening'].copy()
     for r in g['rows']:
      assert r['history']==h and r['played'] not in h
      assert r['arm']==('Q' if r['player']==g['color'] else 'B')
      h.append(r['played'])
     assert h==g['history'] and g['payoff']==g['color']*g['winner'] and g['score2']==1+g['payoff']
     counts['NN_'+sp+'_paired_games']+=1;counts['NN_'+sp+'_rows']+=len(g['rows'])
 expected={(j['id'],s,c) for j in plan['jobs'] if j['split']==sp for s in plan['seeds'] for c in (1,-1)}
 assert seen==expected
 out['NN_'+sp]=dict(episodes=len(seen),exact_pair_identity=True)
rp=rd(D/'RAPFI_PLAN94.json');rm=rd(D/'RAPFI_MODEL94.json');arms={'Q64','Q96','PROBE_LOW','PROBE_ALWAYS','PROBE_LEARN','SELECT'};seen=set()
lock=rd(T/'RAPFI_ARENA_LOCK.json')
for shard in lock['files']:
 f=T/shard['file'];assert sha(f)==shard['sha256']
 with gzip.open(f,'rt') as stream:
  for line in stream:
   ep=json.loads(line);base=ep['Q64'];j=base['job'];key=(j['id'],base['color'])
   assert key not in seen and set(ep)==arms;seen.add(key);assert j in rp['jobs'] and j['split']=='ARENA'
   for arm,g in ep.items():
    assert g['job']==j and g['color']==base['color'] and g['policy']==arm
    mode=rm['selected'] if arm=='SELECT' else arm;assert g['mode']==mode
    h=j['opening'].copy()
    for r in g['rows']:
     own=r['player']==g['color'];assert r['role']==('Q' if own else 'B')
     assert r['receipt']['history']==h and r['request']['history']==g['history']
     assert r['move']==r['receipt']['best'] and r['nn']==r['receipt']['NN_calls']
     assert r['mode']==(mode if own else 'B128')
     pre=r['probe94']
     if pre:
      assert own and mode.startswith('PROBE')
      xf=probe_features(pre['prefix']);M=rm['model']['M'];scale=rm['model']['scale']
      mu=[sum(xf[i]*M[i][c] for i in range(len(xf)))*scale[c] for c in range(2)]
      expected_buy=(mode=='PROBE_ALWAYS') or (mode=='PROBE_LEARN' and mu[0]>=0 and mu[0]-.002*mu[1]>0)
      assert pre['buy']==expected_buy
      counts['Rapfi_probe_decisions_replayed']+=1
     h.append(r['move'])
    assert h==g['history'] and g['score2']==1+g['color']*g['winner']
    counts['Rapfi_paired_games']+=1;counts['Rapfi_rows']+=len(g['rows'])
expected={(j['id'],c) for j in rp['jobs'] if j['split']=='ARENA' for c in (1,-1)}
assert seen==expected
out['Rapfi_ARENA']=dict(episodes=len(seen),exact_pair_identity=True,score_means_recomputed_without_predict=True,feature_decoder='frozen rapfi94.x reused; model arithmetic independently evaluated')
out['counts']=dict(counts);out['scope']='cross-arm episode identity, trajectory, role, model-choice and frozen source inspection only; does not repeat terminal proof or bootstrap'
print('PAIR_RESULT_JSON='+json.dumps(out,sort_keys=True))
