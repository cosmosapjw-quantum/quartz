"""Audit source-reconstructed A1 versus frozen SELECT against common AZ96."""
from paths83 import D,ROOT,T,sha,read,family
from data83 import raw
from audit83 import scalar_score,inputs,b,winner
from action83 import pool
from policy83 import context_vector
import collections as C,json,random,math,subprocess
def main():
 p=read(D/'A1_PLAN83.json');l=read(D/'A1_LOCK83.json');m=read(D/'MODEL83.json');nn=read(D/'PLAN83.json')
 assert l['plan']==sha(D/'A1_PLAN83.json') and l['source']==sha(D/'a1_parity83.py') and p['model']==sha(D/'MODEL83.json') and p['source_plan']==sha(D/'PLAN83.json') and p['binary']==sha(T/'mcts_demo')
 assert p['source_anchor']==read(D.parent/'quartz_origin81_bayes_20261129'/'A1_COLD81.json')['anchor']
 for k,v in p['models'].items():assert sha(v['path'])==v['sha256']
 assert len({tuple(family(j['opening'])) for j in p['jobs']})==len(p['jobs'])
 assert not ({tuple(family(j['opening'])) for j in p['jobs']}&{tuple(family(j['opening'])) for j in nn['jobs']})
 assert subprocess.check_output(['git','show','25de33ec604d10719808ff99cb544fce6235e26e:'+str(D.relative_to(ROOT))+'/A1_PLAN83.json'])==(D/'A1_PLAN83.json').read_bytes()
 total=C.Counter();fam={j['id']:{k:C.Counter() for k in ('A1','SELECT')} for j in p['jobs']};seen=set();excess=C.Counter();maxerr=C.Counter();decisions=C.Counter()
 def generic(r,k):
  b0=r['budget'];man=r['manifest']
  assert man['benchmark_safe'] and man['requested_iteration_limit']==p['iters'] and b0['evaluator_calls']==r['nn'] and r['nn']==r['root_rows']+r['leaf_rows']
  assert b0['realized_iterations']>=0 and r['nn']>=0 and r['wall_ns']>=0
  excess[k+'_moves']+=1;excess[k+'_rows']+=r['nn'];excess[k+'_over97']+=r['nn']>97;excess[k+'_over96visits']+=b0['realized_iterations']>96
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'] and sha(D/f['preflight'])==f['preflight_sha256']
  pf=read(D/f['preflight']);seed=pf['seed'];assert seed in p['seeds'] and len(pf['rows'])==4
  ct=C.Counter()
  for r in pf['rows']:
   g=r['result'];generic(g,'PREFLIGHT_'+r['tag']);assert r['history'] in [j['opening'] for j in p['jobs']]
   ct['preflight_nn']+=g['nn'];ct['generic_root_rows']+=g['root_rows'];ct['generic_leaf_rows']+=g['leaf_rows']
  assert ct['preflight_nn']==pf['reference_rows'];ct['parity_reference_rows']=pf['reference_rows']
  for k,threshold in [('logit',2e-4),('value',2e-5),('legal_prior',2e-5)]:
   assert pf['max_abs_error'][k]<threshold;maxerr[k]=max(maxerr[k],pf['max_abs_error'][k])
  for ep in raw(D/f['file']):
   assert set(ep)=={'A1','SELECT'};e=ep['A1'];j=e['job'];c=e['color'];key=(j['id'],seed,c)
   assert j in p['jobs'] and c in (-1,1) and key not in seen;seen.add(key)
   for arm,g in ep.items():
    assert g['job']==j and g['seed']==seed and g['color']==c and g['arm']==arm
    h=j['opening'].copy();z=C.Counter()
    for r in g['rows']:
     side=1-2*(len(h)%2);q=side==c;tag='Q' if q else 'B';engine=arm if q else 'AZ'
     assert winner(h) is None and r['player']==side and r['role']==tag and r['engine']==engine and r['move'] not in h and 0<=r['move']<49
     if engine in ('AZ','A1'):
      generic(r,engine);ct['generic_root_rows']+=r['root_rows'];ct['generic_leaf_rows']+=r['leaf_rows']
     else:
      rec=r['cache_receipt'];assert rec['physical']==r['nn']==rec['logical']-rec['hits'];ct['resident_nn']+=r['nn']
      v=r['gate'];d=r['decision']
      if v:
       spec=m['grammars'][d['grammar83']]['spec'];assert d['grammar83']==m['selected'] and v['chosen']==r['move'] and v['changed']==(r['move']!=d['anchor'])
       sc=v['scores'];assert r['move']==min(map(int,sc),key=lambda k:(-round(sc[str(k)],12),k!=d['anchor'],k));decisions['changed']+=v['changed'];decisions['paid']+=v['physical_extra']>0;decisions['decisions']+=1
      else:assert r['native_kind'] in ('CERTIFICATE','PARTIAL47')
     z[tag+'nn']+=r['nn'];z[tag+'wall_ns']+=r['wall_ns'];z[tag+'moves']+=1;h.append(r['move'])
    w=winner(h);assert w is not None and h==g['history'] and w==g['winner'] and g['score2']==1+c*w and g['nn']==z['Qnn']+z['Bnn']
    z['score2']=g['score2'];z['games']=1;fam[j['id']][arm].update(z)
    ct['games']+=1;ct['moves']+=len(g['rows']);ct['physical']+=g['nn']
   ct['episodes']+=1
  assert dict(ct)==f['counts'],(ct,f['counts']);total.update(ct)
 assert dict(total)==l['counts'] and seen=={(j['id'],s,c) for j in p['jobs'] for s in p['seeds'] for c in (-1,1)}
 assert total['physical']+total['preflight_nn']==total['generic_root_rows']+total['generic_leaf_rows']+total['resident_nn']
 def agg(ix):
  c={k:C.Counter() for k in ('A1','SELECT')}
  for i in ix:
   for k in c:c[k].update(fam[i][k])
  return c
 def stat(c):return dict(score=c['score2']/(2*c['games']),nn_game=c['Qnn']/c['games'],nn_move=c['Qnn']/c['Qmoves'],wall_ms_game=c['Qwall_ns']/c['games']/1e6,opponent_nn_move=c['Bnn']/c['Bmoves'])
 def diff(s):return [s['SELECT']['score']-s['A1']['score'],1-s['SELECT']['nn_move']/s['A1']['nn_move'],1-s['SELECT']['nn_game']/s['A1']['nn_game']]
 ids=list(fam);c=agg(ids);s={k:stat(v) for k,v in c.items()};ds=[];rng=random.Random(202611298311)
 strata=[[j['id'] for j in p['jobs'] if j['geometry']==geo] for geo in ('central','whole')]
 for i in range(4000):ds.append(diff({k:stat(v) for k,v in agg([j for a in strata for j in rng.choices(a,k=len(a))]).items()}))
 out=dict(counts=dict(total),arms={k:dict(v) for k,v in c.items()},metrics=s,paired=dict(delta=diff(s),ci95=[[sorted(v[i] for v in ds)[99],sorted(v[i] for v in ds)[3899]] for i in range(3)]),max_preflight_error=dict(maxerr),generic_budget=dict(excess),selector_decisions=dict(decisions),scope='source-reconstructed A1 versus frozen SELECT, separately against identical generic AZ96, history features verified, not historical P2 or identical cap/path')
 (D/'A1_SUMMARY83.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('A1_AUDIT_PASS',json.dumps(out),flush=True)
if __name__=='__main__':main()
