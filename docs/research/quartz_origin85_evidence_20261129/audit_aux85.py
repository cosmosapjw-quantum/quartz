from paths85 import D,T,P84,P83,ROOT,read,sha
from data83 import raw
from audit_rapfi83 import row as oldrow,terminal
from rapfi85 import prefeature,pregate,postgate,from_pair,features,PRICE,e
from policy83 import fit
from audit83 import winner
import collections as C,random,json,subprocess,numpy as np,math
def locked(name,commit):
 assert subprocess.check_output(['git','show',commit+':'+str((D/name).relative_to(ROOT))])==(D/name).read_bytes()
def row(r,h,color,mode,m,stratum='ANY'):
 t=r.get('target');p=r.get('purchase84')
 if p:
  pre=p['prefix'];assert r['role']=='Q' and pre['history']==h
  expect=(mode in ('TARGET','POST') or (mode=='PRE84' and pregate(m['old_pre'],prefeature(pre))) or (mode=='PREPOST' and pregate(m['pre'],prefeature(pre))) or (mode=='SCREEN' and (stratum=='ANY' or (stratum=='EARLY' and len(h)<16) or (stratum=='LATE' and len(h)>=16))))
  assert p['buy']==expect,(mode,p['buy'],expect)
  assert pre['incumbent']!=pre['rival'] and pre['incumbent'] not in h and pre['rival'] not in h
  if p['buy']:
   assert t and t['incumbent']==pre['incumbent'] and t['rival']==pre['rival'] and r['nn']==pre['root_nn']+t['extra_nn']
  else:assert not t and r['nn']==pre['root_nn'] and r['move']==pre['incumbent']
 u=r
 if 'post85' in r:
  z=r['post85'];assert mode in ('POST','PREPOST') and t and t['rival'] is not None and z['features']==features(h,r)
  # independent scalar mean projection using stored coefficients
  mod=m['post'];x=z['features'];mu=[sum(a*b[k] for a,b in zip(x,mod['M']))*mod['scale'][k] for k in (0,1)]
  switch=mu[0]-PRICE*8*mu[1]>0
  assert z['switch']==switch==postgate(mod,x) and r['move']==(t['rival'] if switch else t['incumbent'])
  assert z['native_move']==t['chosen'];u=dict(r,move=z['native_move'])
 elif mode in ('POST','PREPOST') and t:assert t['rival'] is None
 c=oldrow(u,h,color,'TARGET' if t else 'Q96',m)
 c['opportunities']+=int(bool(p));c['purchases']+=int(bool(p and p['buy']));c['post_switch']+=int(r.get('post85',{}).get('switch',False))
 return c
def stat(c):return dict(games=c['games'],score=c['score2']/2/c['games'],nn_game=c['Qnn']/c['games'],nn_move=c['Qnn']/c['Qmoves'],own_nn=c['Qnn'],own_moves=c['Qmoves'],opportunities=c['opportunities'],purchases=c['purchases'],post_switch=c['post_switch'])
def rapfi():
 p=read(D/'RAPFI_PLAN85.json');m=read(D/'RAPFI_MODEL85.json')
 locked('RAPFI_MODEL85.json','f737ab4845074a8afe835222f1c223535a4e661e')
 assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 for a in p['prior_locks']:assert sha(ROOT/a['path'])==a['sha256']
 pairs={};totals={};seen=set()
 for sp in ('TRAIN','CAL'):
  l=read(D/f'RAPFI_{sp}_LOCK.json');assert l['source']==sha(D/'rapfi85.py') and l['plan']==sha(D/'RAPFI_PLAN85.json') and m[sp.lower()+'_lock']==sha(D/f'RAPFI_{sp}_LOCK.json')
  total=C.Counter();pairs[sp]=[]
  for f in l['files']:
   assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
   for x in raw(D/f['file']):
    j,color=x['job'],x['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']==sp and key not in seen;seen.add(key)
    h=j['opening'].copy();z=x['pair'];found=False
    for i,r in enumerate(x['screen']):
     row(r,h,color,'SCREEN',m,j['stratum']);ct['screen_nn']+=r['nn'];ct['screen_moves']+=1;t=r.get('target')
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
 for origin,folder in ((83,P83),(84,P84)):
  for sp in ('TRAIN','CAL'):
   for f in read(folder/f'RAPFI_{sp}_LOCK.json')['files']:
    path=folder/f['file'];assert sha(path)==f['sha256']==m['history_locks'][str(path.relative_to(ROOT))]
    for x in raw(path):
     if x['pair']:
      z=x['pair'];r=x['screen'][-1];hist.append((origin*10000+x['job']['id'],dict(z,pre=z.get('pre',from_pair(z,r)),native_switch=r['target']['chosen']==r['target']['rival'])))
 allr=hist+pairs['TRAIN'];ct=C.Counter(i for i,z in allr)
 def postfit(rs):
  cc=C.Counter(i for i,z in rs);return fit([(z['features'],[z['delta'][0],z['delta'][1]/8],1/cc[i]) for i,z in rs],['RAPFI_POST'])
 post=postfit(allr);assert post==m['post']
 labs=[]
 for fold in range(3):
  mm=postfit([(i,z) for i,z in allr if i%3!=fold])
  for i,z in allr:
   if i%3!=fold:continue
   d,f=z['delta'] if postgate(mm,z['features']) else (0,0)
   labs.append((prefeature(z['pre']),[d,(f+z['extra'])/8],1/ct[i]))
 pre=fit(labs,['RAPFI_PREPOST']);assert pre==m['pre']==m['model']
 assert m['old_pre']==read(P84/'RAPFI_MODEL84.json')['model']
 def calc(rs,mode):
  rr=[]
  for i,z in rs:
   use=mode in ('TARGET','POST') or (mode=='PREPOST' and pregate(pre,prefeature(z['pre']))) or (mode=='PRE84' and pregate(m['old_pre'],prefeature(z['pre'])))
   sw=z['native_switch'] if mode in ('TARGET','PRE84') else postgate(post,z['features'])
   d,f=z['delta'] if use and sw else (0,0);c=z['extra'] if use else 0
   rr.append((d,f,c,d-PRICE*(f+c),use,sw and use))
  n=len(rr);return dict(n=n,d=sum(x[0] for x in rr)/n,f=sum(x[1] for x in rr)/n,root=sum(x[2] for x in rr)/n,net=sum(x[3] for x in rr)/n,buy=sum(x[4] for x in rr),switch=sum(x[5] for x in rr))
 for sp in ('TRAIN','CAL'):assert {k:calc(pairs[sp],k) for k in ('Q96','TARGET','PRE84','POST','PREPOST')}==m[sp.lower()]
 valid=[k for k in ('PREPOST','POST') if m['cal'][k]['d']>=0 and m['cal'][k]['net']>0]
 assert m['selected']==(max(valid,key=lambda k:m['cal'][k]['net']) if valid else 'Q96')
 l=read(D/'RAPFI_ARENA_LOCK.json');assert l['model']==sha(D/'RAPFI_MODEL85.json') and l['source']==sha(D/'rapfi85.py') and l['plan']==sha(D/'RAPFI_PLAN85.json')
 fam=C.defaultdict(lambda:C.defaultdict(C.Counter));total=C.Counter();same=C.Counter()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)=={'Q96','TARGET','PRE84','POST','PREPOST','SELECT'};g0=ep['Q96'];j,color=g0['job'],g0['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']=='ARENA' and key not in seen;seen.add(key)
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
 ids=list(fam);s=agg(ids);rng=random.Random(84);ds={k:[] for k in ('TARGET','PRE84','POST','PREPOST','SELECT')}
 for i in range(4000):
  u=agg(rng.choices(ids,k=len(ids)))
  for k in ds:ds[k].append([u[k]['score']-u['Q96']['score'],1-u[k]['nn_game']/u['Q96']['nn_game'],1-u[k]['nn_move']/u['Q96']['nn_move']])
 return dict(root=totals,arena=dict(total),stats=s,same_q96=dict(same),paired_ci={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in ds.items()},fit_replayed=True)
def a1():
 p=read(D/'A1_PLAN85.json');l=read(D/'A1_LOCK85.json');assert l['plan']==sha(D/'A1_PLAN85.json') and l['source']==sha(D/'a1_ablation85.py');locked('A1_PLAN85.json','050b942382b97bf6292a0d0b9a621cc25e043735')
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
 assert len(seen)==96
 return dict(counts=dict(totals),stats={k:dict(stat(v),bypass=v['bypass'],screen_nn=v['screen_nn']) for k,v in arm.items()},scope='4 opening families; no inferential generalization; different realized budgets')
if __name__=='__main__':
 a=a1();print('A1_AUDIT',json.dumps(a),flush=True)
 r=rapfi();out=dict(a1=a,rapfi=r);(D/'AUX_AUDIT85.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('RAPFI_AUDIT',json.dumps(r),flush=True)
