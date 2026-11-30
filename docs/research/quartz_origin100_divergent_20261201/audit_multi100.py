"""Replay, receipts, censor-aware family comparisons for frozen Origin100 games.
Families, not moves or role-swaps, are the resampling unit. Hex evaluator twins
share roots and are reported separately. No pooled overall superiority claim.
"""
from multi100 import *
import copy
def records(path):
 with gzip.open(path,'rt') as f:
  for line in f:
   if line.strip():yield json.loads(line)
def quantile(x,q):
 x=sorted(x);i=(len(x)-1)*q;k=int(i)
 return x[k]*(1-i+k)+x[min(k+1,len(x)-1)]*(i-k)
def bootstrap_bounds(families,seed=2026120110005,n=8192):
 """Bayesian bootstrap of fixed family payoff/cost intervals; not IID games."""
 rng=random.Random(seed);lo=[];hi=[]
 for _ in range(n):
  weights=[rng.expovariate(1.) for x in families];den=sum(weights)
  lo.append(sum(w*x['utility_delta_bounds'][0] for w,x in zip(weights,families))/den)
  hi.append(sum(w*x['utility_delta_bounds'][1] for w,x in zip(weights,families))/den)
 return dict(method='Bayesian bootstrap, Dirichlet(1,...,1) family weights; censor bounds propagated',
  independent_units=len(families),draws=n,mean_lower=sum(lo)/n,mean_upper=sum(hi)/n,
  lower_distribution_quantiles={str(q):quantile(lo,q) for q in (.025,.5,.975)},
  upper_distribution_quantiles={str(q):quantile(hi,q) for q in (.025,.5,.975)},
  posterior_probability_positive_bounds=[sum(v>0 for v in lo)/n,sum(v>0 for v in hi)/n],
  scope='Exploratory empirical-family posterior; no unseen-game population or general strength guarantee.')
def own_cost(g,color):
 keys=('calls','wall_ns','python_cpu_ns','rust_cpu_ns','external_cpu_ns','inner_work','rule_requests')
 return {k:sum(r['receipt'][k] for r in g['rows'] if r['player']==color) for k in keys}
def payoff_bounds(g,color):return [g['returns'][color]]*2 if g['terminal'] else [-1.,1.]
def game_difference(g,b,price):
 color=g['color'];cg,cb=own_cost(g,color),own_cost(b,color)
 p,q=payoff_bounds(g,color),payoff_bounds(b,color);cost=price*(cb['calls']-cg['calls'])
 return dict(color=color,terminal=g['terminal'],censor=g['censor'],payoff_bounds=p,
  baseline_payoff_bounds=q,own_cost=cg,mirror_own_cost=cb,
  utility_low=p[0]-price*cg['calls'],utility_high=p[1]-price*cg['calls'],
  baseline_utility_low=q[0]-price*cb['calls'],baseline_utility_high=q[1]-price*cb['calls'],
  net_delta_low=p[0]-q[1]+cost,net_delta_high=p[1]-q[0]+cost,
  payoff_delta_bounds=[p[0]-q[1],p[1]-q[0]],
  utility_delta_bounds=[p[0]-q[1]+cost,p[1]-q[0]+cost],
  realized_call_delta=cg['calls']-cb['calls'])
def family_aggregate(i,pairs,lane,price):
 # One B32 selfmirror supplies both roles. Their final signed payoffs sum to
 # zero, including an unresolved continuation. Do not treat two censor bounds
 # as independent unknown baseline outcomes when averaging the roles.
 avg=lambda k:sum(x[k] for x in pairs)/2
 baseline_cost=sum(x['mirror_own_cost']['calls'] for x in pairs)/2
 candidate_cost=sum(x['own_cost']['calls'] for x in pairs)/2
 low,high=avg('utility_low'),avg('utility_high')
 base=-price*baseline_cost
 return dict(id=i,family_group=gamekey(lane),roles=pairs,
  utility_low=low,utility_high=high,baseline_utility_low=base,baseline_utility_high=base,
  baseline_paired_cost=baseline_cost,candidate_paired_cost=candidate_cost,
  baseline_zero_sum_cancellation=True,net_delta_low=low-base,net_delta_high=high-base,
  utility_delta_bounds=[low-base,high-base],
  payoff_delta_bounds=[sum(x['payoff_bounds'][j] for x in pairs)/2 for j in (0,1)],
  loose_rolemean_utility_delta_bounds=[sum(x['utility_delta_bounds'][j] for x in pairs)/2 for j in (0,1)],
  mean_call_delta=candidate_cost-baseline_cost)
def audit_game(lane,g,plan,game):
 j=g['job'];assert j==plan['jobs'][j['id']] and j['id'] in plan['game_ids']
 h=j['h'].copy();s=br.replay(game,h,j['fen']);color=g['color']
 assert color in (0,1) and g['arm'] in ARMS
 for r in g['rows']:
  assert r['h']==h and r['player']==s.current_player()
  expected=g['arm'] if s.current_player()==color else 'B32';assert r['arm']==expected
  inspect(game,h,j,r['receipt'],r['arm']);a=r['receipt']['move'];assert a in s.legal_actions()
  for k in ('calls','wall_ns','python_cpu_ns','rust_cpu_ns','external_cpu_ns','inner_work','rule_requests'):assert r['receipt'][k]>=0
  h.append(a);s.apply_action(a)
 assert h==g['history']
 terminal,censor=terminal_status(lane,s,h,len(g['rows']),plan['horizon'])
 assert terminal==g['terminal'] and censor==g['censor']
 if terminal:assert g['returns']==s.returns() and abs(sum(g['returns']))<1e-12
 else:assert g['returns'] is None
 return s
def audit_lane(lane):
 p=read(PLAN);lp=p['lanes'][lane];lock=read(lane_lock(lane));path=lane_path(lane)
 assert lock['status']=='completed' and lock['freeze']==sha(FREEZE) and lock['sha256']==sha(path)
 game=br.pyspiel.load_game(p['games'][gamekey(lane)]);roots=[];games={};counts=C.Counter();routes=C.Counter();controllers=C.Counter()
 for row in records(path):
  if row['kind']=='root':
   j=row['job'];assert j==lp['jobs'][j['id']]
   class Q:pass
   q=Q();q.g=game;root_verify(q,j,row['arms']);roots.append(j['id'])
   assert set(row['old_checks'])=={'B32','PL32','GUARD99','BROAD4'}
   for a,z in row['old_checks'].items():assert z=={k:row['arms'][a][k] for k in z}
   counts.update(root_queries=len(row['arms']),old_queries=len(row['old_checks']))
   continue
  assert row['kind']=='game';audit_game(lane,row,lp,game)
  k=(row['job']['id'],row['arm'],row['color']);assert k not in games;games[k]=row
  counts.update(games=1,terminal=int(row['terminal']),censored=int(not row['terminal']),moves=len(row['rows']),
   game_calls=sum(x['receipt']['calls'] for x in row['rows']))
  for x in row['rows']:
   routes[x['receipt']['route']]+=1
   for key in ('resident99','resident100'):
    z=x['receipt'].get(key)
    if z:
     a=x['arm'];controllers[a+':active']+=1
     controllers[a+':skip']+=int(z['skipped']);controllers[a+':switch']+=int(z['chosen']!=z['incumbent'])
     controllers[a+':extra_calls']+=z['extra']
 assert sorted(roots)==list(range(len(lp['jobs'])))
 assert counts['games']==len(lp['game_ids'])*11
 for k in ('games','moves','game_calls','terminal','censored'):assert counts[k]==lock['counts'].get(k,0),(lane,k)
 summaries={};endpoint_pairs=0
 for i in lp['game_ids']:
  j=lp['jobs'][i];first=br.replay(game,j['h'],j['fen']).current_player()
  assert (i,'B32',first) in games
  for c in (first,1-first):
   x,y=games[i,'D100',c],games[i,'GUARD99',c]
   assert x['history']==y['history'] and x['returns']==y['returns'] and x['censor']==y['censor']
   for u,v in zip(x['rows'],y['rows']):
    for k in ('move','calls','visits','route','original','root','inner_work','inner_work_unit','rule_requests'):
     assert u['receipt'].get(k)==v['receipt'].get(k),(lane,i,c,k)
   endpoint_pairs+=1
 for a in ARMS[1:]:
  families=[];outcome=C.Counter()
  for i in lp['game_ids']:
   j=lp['jobs'][i];first=br.replay(game,j['h'],j['fen']).current_player();mirror=games[i,'B32',first]
   pairs=[]
   for c in (first,1-first):
    g=games[i,a,c];pairs.append(game_difference(g,mirror,p['prices'][lane]))
    if not g['terminal']:outcome['censored']+=1
    else:outcome[{-1.:'loss',0.:'draw',1.:'win'}[g['returns'][c]]]+=1
   families.append(family_aggregate(i,pairs,lane,p['prices'][lane]))
  n=len(families);summaries[a]=dict(outcomes=dict(outcome),families=families,
   mean_utility_delta_bounds=[sum(x['utility_delta_bounds'][j] for x in families)/n for j in (0,1)],
   mean_payoff_delta_bounds=[sum(x['payoff_delta_bounds'][j] for x in families)/n for j in (0,1)],
   mean_realized_own_call_delta=sum(x['mean_call_delta'] for x in families)/n,
   bayesian_bootstrap=bootstrap_bounds(families))
 return dict(lane=lane,counts=dict(counts),routes=dict(routes),controller_events=dict(controllers),
  endpoints_same_paths_and_calls=endpoint_pairs,arms=summaries,source_trace=lock,
  price=p['prices'][lane],price_unit='signed payoff per own evaluator call',
  cost_scope='Realized cost up to termination or frozen horizon; post-censor costs unobserved and not inferred.',
  censor_counts=dict(C.Counter(g['censor'] for g in games.values() if not g['terminal'])),
  independent_family_group=gamekey(lane),same_evaluator_per_pair=True,
  family_bounds_basis='Rolewise intervals are valid but loose; one zero-sum B32 selfmirror has exactly zero role-averaged payoff, even when censored. Its role-averaged utility is minus realized paired cost.')
def selftest():
 root=dict(root_n=8,evaluator_calls=9,candidates=[[0,.5],[1,.5],[2,0.]],edges=[dict(move=0,n=6,w=5.),dict(move=1,n=2,w=0.)],best=0)
 z=dict(delta=.5,guard=True,audit=False,incumbent=0,rival=1,ranks=[0,1],old=[[6,5.],[2,0.]],new=[[8,6.],[4,2.]],
  bounds=[[-1.,1.],[-1.,1.]],intervals=[[.1,.9],[-2/3,2/3]],skipped=False,values=[.7,2/3],
  extra=4,block_calls=[2,2],chosen=0,root_n_before=8,root_n_after=12,nn_before=9,nn_after=13)
 r=dict(original=0,move=0,calls=13);compact_verify(z,root,r,.5)
 rejected=[]
 for field,value in [('new',[[8,6.],[3,2.]]),('extra',3),('chosen',1),('intervals',[[0.,.9],[-2/3,2/3]]),('values',[.7]),('nn_after',12),('ranks',[1,0])]:
  bad=copy.deepcopy(z);bad[field]=value
  try:compact_verify(bad,root,r,.5)
  except AssertionError:rejected.append(field)
  else:raise AssertionError(('bad receipt accepted',field))
 assert len(rejected)==7
 # Both baseline roles are unresolved, but their zero-sum payoffs cancel.
 def synthetic(color,terminal,payoff,calls):
  keys=('calls','wall_ns','python_cpu_ns','rust_cpu_ns','external_cpu_ns','inner_work','rule_requests')
  rows=[dict(player=c,receipt={k:(calls[c] if k=='calls' else 0) for k in keys}) for c in (0,1)]
  return dict(color=color,terminal=terminal,censor=None if terminal else 'new_ply_horizon',returns=payoff,rows=rows)
 mirror=synthetic(0,False,None,[10,20])
 pairs=[game_difference(synthetic(0,True,[1.,-1.],[4,0]),mirror,.01),game_difference(synthetic(1,False,None,[0,6]),mirror,.01)]
 family=family_aggregate(0,pairs,'hex_rollout',.01)
 assert close(family['baseline_utility_low'],-.15) and family['baseline_utility_low']==family['baseline_utility_high']
 assert all(close(x,y) for x,y in zip(family['utility_delta_bounds'],[.1,1.1]))
 assert all(close(x,y) for x,y in zip(family['loose_rolemean_utility_delta_bounds'],[-.9,2.1]))
 out=dict(status='PASS',accepted=1,tamper_rejected=rejected,synthetic_zero_sum_censor=dict(tight=family['utility_delta_bounds'],loose=family['loose_rolemean_utility_delta_bounds'],baseline_utility=family['baseline_utility_low']),source=sha(Path(__file__)),bridge=sha(D/'multi100.py'))
 save(D/'MULTISELFTEST100.json',out);print(json.dumps(out))
def main():
 a=argparse.ArgumentParser();a.add_argument('command',choices=['selftest','audit']);a.add_argument('--lanes',nargs='*');z=a.parse_args()
 if z.command=='selftest':selftest();return
 check_freeze();p=read(PLAN);lanes=z.lanes or list(p['lanes']);reports={}
 for lane in lanes:
  report=audit_lane(lane);save(D/f'MULTIAUDIT100_{lane}.json',report);reports[lane]=report
  print('MULTIAUDIT100',lane,report['counts'],flush=True)
 out=dict(schema='multiaudit100_v1',status='PASS',freeze=sha(FREEZE),lanes=reports,
  independent_unit='opening family within game; Hex rollout/MoHex paired evaluators share families, never pool',
  evidence_status='implementation-verified prospective exploratory arena; no general strength claim',
  total_games=sum(x['counts']['games'] for x in reports.values()),
  total_moves=sum(x['counts']['moves'] for x in reports.values()),
  total_game_calls=sum(x['counts']['game_calls'] for x in reports.values()))
 save(D/'MULTIAUDIT100.json',out)
if __name__=='__main__':main()
