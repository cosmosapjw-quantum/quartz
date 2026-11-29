from paths84 import D,T,P83,ROOT,read,sha
from data83 import raw
from audit_rapfi83 import row as oldrow,terminal
from rapfi84 import prefeature,pregate,from_pair,features,PRICE,e
from policy83 import fit
from audit83 import winner
import collections as C,random,json,subprocess,numpy as np,math
def locked(name,commit):
 assert subprocess.check_output(['git','show',commit+':'+str((D/name).relative_to(ROOT))])==(D/name).read_bytes()
def row(r,h,color,mode,m):
 t=r.get('target');p=r.get('purchase84')
 if p:
  pre=p['prefix'];assert r['role']=='Q' and pre['history']==h
  assert p['buy']==(mode in ('SCREEN','TARGET') or (mode=='PRE' and pregate(m['model'],prefeature(pre))))
  assert pre['incumbent']!=pre['rival'] and pre['incumbent'] not in h and pre['rival'] not in h
  if p['buy']:
   assert t and t['incumbent']==pre['incumbent'] and t['rival']==pre['rival'] and r['nn']==pre['root_nn']+t['extra_nn']
  else:assert not t and r['nn']==pre['root_nn'] and r['move']==pre['incumbent']
 c=oldrow(r,h,color,'TARGET' if t else 'Q96',m)
 c['opportunities']+=int(bool(p));c['purchases']+=int(bool(p and p['buy']))
 return c
def stat(c):return dict(games=c['games'],score=c['score2']/2/c['games'],nn_game=c['Qnn']/c['games'],nn_move=c['Qnn']/c['Qmoves'],own_nn=c['Qnn'],own_moves=c['Qmoves'],opportunities=c['opportunities'],purchases=c['purchases'])
def rapfi():
 p=read(D/'RAPFI_PLAN84.json');m=read(D/'RAPFI_MODEL84.json')
 locked('RAPFI_MODEL84.json','1c83c30beb623755d241d8d5709e631f7732347e')
 assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 for a in p['prior_locks']:assert sha(ROOT/a['path'])==a['sha256']
 pairs={};totals={};seen=set()
 for sp in ('TRAIN','CAL'):
  l=read(D/f'RAPFI_{sp}_LOCK.json');assert l['source']==sha(D/'rapfi84.py') and l['plan']==sha(D/'RAPFI_PLAN84.json') and m[sp.lower()+'_lock']==sha(D/f'RAPFI_{sp}_LOCK.json')
  total=C.Counter();pairs[sp]=[]
  for f in l['files']:
   assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
   for x in raw(D/f['file']):
    j,color=x['job'],x['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']==sp and key not in seen;seen.add(key)
    h=j['opening'].copy();z=x['pair'];found=False
    for i,r in enumerate(x['screen']):
     row(r,h,color,'SCREEN',m);ct['screen_nn']+=r['nn'];ct['screen_moves']+=1;t=r.get('target')
     if t and t['rival'] is not None:
      assert i==len(x['screen'])-1 and z and h==z['history'];found=True;break
     h.append(t['incumbent'] if t else r['move'])
    assert h==x['history'] and found==bool(z)
    if z:
     lo,de=z['low'],z['decline'];oldrow(lo,h,color,'Q96',m);oldrow(de,h,color,'Q96',m)
     assert not de['purchase84']['buy'] and lo['move']==de['move']==t['incumbent'] and lo['nn']==de['nn']==r['root_nn'] and lo['votes']==de['votes']==r['votes']
     assert z['pre']==r['purchase84']['prefix'] and z['extra']==t['extra_nn'] and z['native_switch']==(t['chosen']==t['rival']) and z['features']==features(h,r)
     cc=[]
     for name,k in [('incumbent','incumbent'),('challenger','rival')]:
      g=z[name];assert g['forced']==t[k];v=terminal(g,h+[g['forced']],color,'Q96',m);assert g['payoff']==color*g['winner'] and g['actor_nn']==v['Qnn'];cc.append(v)
      ct['continuations']+=1;ct['continuation_nn']+=g['nn'];ct['continuation_moves']+=len(g['rows'])
     assert z['delta']==[cc[1]['score2']-cc[0]['score2'],cc[1]['Qnn']-cc[0]['Qnn']]
     ct['pairs']+=1;ct['control_nn']+=lo['nn']+de['nn'];pairs[sp].append((j['id'],z))
    ct['episodes']+=1
   assert dict(ct)==f['counts'];total.update(ct)
  assert dict(total)==l['counts'];totals[sp]=dict(total);print('RAPFI AUDIT',sp,dict(total),flush=True)
 hist=[]
 for sp in ('TRAIN','CAL'):
  for f in read(P83/f'RAPFI_{sp}_LOCK.json')['files']:
   path=P83/f['file'];assert sha(path)==f['sha256']==m['history_locks'][str(path.relative_to(ROOT))]
   for x in raw(path):
    if x['pair']:
     z=x['pair'];r=x['screen'][-1];hist.append((10000+x['job']['id'],dict(z,pre=from_pair(z,r),native_switch=r['target']['chosen']==r['target']['rival'])))
 def label(z):
  d,f=z['delta'] if z['native_switch'] else (0,0);return [d,(f+z['extra'])/8]
 allr=hist+pairs['TRAIN'];ct=C.Counter(i for i,z in allr);model=fit([(prefeature(z['pre']),label(z),1/ct[i]) for i,z in allr],['RAPFI_PRE']);assert model==m['model']
 l=read(D/'RAPFI_ARENA_LOCK.json');assert l['model']==sha(D/'RAPFI_MODEL84.json') and l['source']==sha(D/'rapfi84.py') and l['plan']==sha(D/'RAPFI_PLAN84.json')
 fam=C.defaultdict(lambda:C.defaultdict(C.Counter));total=C.Counter();same=C.Counter()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)=={'Q96','TARGET','PRE','SELECT'};g0=ep['Q96'];j,color=g0['job'],g0['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']=='ARENA' and key not in seen;seen.add(key)
   for k,g in ep.items():
    mode=m['selected'] if k=='SELECT' else k;assert g['mode']==mode and g['job']==j and g['color']==color
    h=j['opening'].copy();c=C.Counter()
    for r in g['rows']:
     c.update(row(r,h,color,mode,m));h.append(r['move'])
    aa,bb,w=e.replay(h,'freestyle');assert w==g['winner'] and g['history']==h and g['score2']==1+color*w and g['nn']==c['Qnn']+c['Bnn']
    c['games']=1;c['score2']=g['score2'];fam[j['id']][k].update(c)
    ct['games']+=1;ct['moves']+=c['moves'];ct['nn']+=g['nn'];ct['target_events']+=c['target_events'];ct['opportunities']+=c['opportunities'];ct['purchases']+=c['purchases']
    same[k]+=all(g[f]==g0[f] for f in ('history','score2','nn'))
   ct['episodes']+=1
  assert dict(ct)==f['counts'];total.update(ct)
 assert dict(total)==l['counts'];assert len(seen)==len(p['jobs'])*2
 def agg(ids):
  a=C.defaultdict(C.Counter)
  for i in ids:
   for k,v in fam[i].items():a[k].update(v)
  return {k:stat(v) for k,v in a.items()}
 ids=list(fam);s=agg(ids);rng=random.Random(84);ds={k:[] for k in ('TARGET','PRE','SELECT')}
 for i in range(4000):
  u=agg(rng.choices(ids,k=len(ids)))
  for k in ds:ds[k].append([u[k]['score']-u['Q96']['score'],1-u[k]['nn_game']/u['Q96']['nn_game'],1-u[k]['nn_move']/u['Q96']['nn_move']])
 return dict(root=totals,arena=dict(total),stats=s,same_q96=dict(same),paired_ci={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in ds.items()},fit_replayed=True)
def a1():
 p=read(D/'A1_PLAN84.json');l=read(D/'A1_LOCK84.json');assert l['plan']==sha(D/'A1_PLAN84.json') and l['source']==sha(D/'a1_ablation84.py');locked('A1_PLAN84.json','059669c570707de0c611393095a41defba1a863e')
 totals=C.Counter();arm=C.defaultdict(C.Counter);seen=set()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'] and sha(D/f['preflight'])==f['preflight_sha256'];pf=read(D/f['preflight'])
  assert pf['max_abs_error']['logit']<2e-4 and pf['max_abs_error']['value']<2e-5 and pf['max_abs_error']['legal_prior']<2e-5
  ct=C.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)=={'A1','A1_GATE','C0','CHOSEN'}
   for k,g in ep.items():
    j,s,color=g['job'],g['seed'],g['color'];assert j in p['jobs'] and s==pf['seed'] and (j['id'],s,color,k) not in seen;seen.add((j['id'],s,color,k))
    h=j['opening'].copy();nn=0;c=arm[k]
    for r in g['rows']:
     q=1-2*(len(h)%2)==color;assert winner(h) is None and r['role']==('Q' if q else 'B') and r['player']==1-2*(len(h)%2)
     move=r['move'];assert 0<=move<49 and move not in h
     if 'manifest' in r:
      assert r['manifest']['benchmark_safe'] and r['manifest']['requested_iteration_limit']==96
      gn=r['generic_nn'] if 'generic_nn' in r else r['nn'];assert gn==r['budget']['evaluator_calls']
     if q and k=='A1_GATE':
      assert r['nn']==r['screen_nn']+r['generic_nn']
      if r['screen_nn']==0:assert r['generic_nn']==0 and r['native_kind'] in ('CERTIFICATE','PARTIAL47')
      else:assert r['screen']['nn']==r['screen_nn'] and r['generic_nn']>0
      c['bypass']+=int(r['screen_nn']==0);c['screen_nn']+=r['screen_nn']
     if q:c['Qnn']+=r['nn'];c['Qmoves']+=1
     nn+=r['nn'];h.append(move)
    w=winner(h);assert w is not None and h==g['history'] and w==g['winner'] and g['score2']==1+color*w and nn==g['nn']
    c['games']+=1;c['score2']+=g['score2'];ct['games']+=1;ct['moves']+=len(g['rows']);ct['physical']+=nn
   ct['episodes']+=1
  for k,v in ct.items():assert v==f['counts'][k]
  totals.update(ct);totals['parity_reference_rows']+=pf['reference_rows'];totals['preflight_nn']+=f['counts']['preflight_nn']
 assert len(seen)==48
 return dict(counts=dict(totals),stats={k:dict(stat(v),bypass=v['bypass'],screen_nn=v['screen_nn']) for k,v in arm.items()},scope='2 opening families; no inferential generalization; different realized budgets')
if __name__=='__main__':
 a=a1();print('A1_AUDIT',json.dumps(a),flush=True)
 r=rapfi();out=dict(a1=a,rapfi=r);(D/'AUX_AUDIT84.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('RAPFI_AUDIT',json.dumps(r),flush=True)
