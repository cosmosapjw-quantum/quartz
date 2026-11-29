from paths86 import D,T,P85,P84,P83,ROOT,read,sha
from data83 import raw
from audit_rapfi83 import row as oldrow,terminal
from rapfi86 import prefeature,pregate,postgate,newgate,signcost_predict,from_pair,features,PRICE,e,history,fit_data
from policy83 import fit
from audit83 import winner
import collections as C,random,json,subprocess,numpy as np,math
def locked(name,commit):
 assert subprocess.check_output(['git','show',commit+':'+str((D/name).relative_to(ROOT))])==(D/name).read_bytes()
def row(r,h,color,mode,m,stratum='ANY'):
 t=r.get('target');p=r.get('purchase84')
 if p:
  pre=p['prefix'];assert r['role']=='Q' and pre['history']==h
  expect=(mode in ('TARGET','POST85','POSTNEW') or (mode=='PRE85' and pregate(m['old_pre'],prefeature(pre))) or (mode=='PRENEW' and pregate(m['pre'],prefeature(pre))) or (mode=='SCREEN' and (stratum=='ANY' or (stratum=='EARLY' and len(h)<16) or (stratum=='LATE' and len(h)>=16))))
  assert p['buy']==expect,(mode,p['buy'],expect)
  assert pre['incumbent']!=pre['rival'] and pre['incumbent'] not in h and pre['rival'] not in h
  if p['buy']:
   assert t and t['incumbent']==pre['incumbent'] and t['rival']==pre['rival'] and r['nn']==pre['root_nn']+t['extra_nn']
  else:assert not t and r['nn']==pre['root_nn'] and r['move']==pre['incumbent']
 u=r
 if 'post86' in r:
  z=r['post86'];assert mode in ('POST85','PRE85','POSTNEW','PRENEW') and t and t['rival'] is not None and z['features']==features(h,r)
  x=z['features']
  if mode in ('POST85','PRE85'):
   mod=m['old_post'];mu=[sum(a*b[k] for a,b in zip(x,mod['M']))*mod['scale'][k] for k in (0,1)]
   switch=mu[0]-PRICE*8*mu[1]>0
   assert switch==postgate(mod,x)
  else:
   mod=m['post'];key=str((int(x[1]>=16/225),int(x[6]>0)));L=mod['local'].get(key,dict(count=[0.]*5,cost=[0.]*5))
   c=mod['count'];f=mod['cost'];n=sum(c)
   pp=[(nn+4*(cc+.5)/(n+2.5))/(sum(L['count'])+4) for nn,cc in zip(L['count'],c)]
   assert abs(sum(pp)-1)<1e-12
   dd=sum(p*d for p,d in zip(pp,mod['vals']))
   ff=sum(p*(v+3*fc/(cc+1))/(nn+3) for p,v,fc,cc,nn in zip(pp,L['cost'],f,c,L['count']))
   assert np.allclose([dd,ff],signcost_predict(mod,x),rtol=1e-12,atol=1e-12)
   switch=dd>=0 and dd-PRICE*ff>0
   assert switch==newgate(mod,x)
  assert z['switch']==switch and r['move']==(t['rival'] if switch else t['incumbent'])
  assert z['native_move']==t['chosen'];u=dict(r,move=z['native_move'])
 elif mode in ('POST85','PRE85','POSTNEW','PRENEW') and t:assert t['rival'] is None
 c=oldrow(u,h,color,'TARGET' if t else 'Q96',m)
 c['opportunities']+=int(bool(p));c['purchases']+=int(bool(p and p['buy']));c['post_switch']+=int(r.get('post86',{}).get('switch',False))
 return c
def stat(c):return dict(games=c['games'],score=c['score2']/2/c['games'],nn_game=c['Qnn']/c['games'],nn_move=c['Qnn']/c['Qmoves'],own_nn=c['Qnn'],own_moves=c['Qmoves'],opportunities=c['opportunities'],purchases=c['purchases'],post_switch=c['post_switch'])
def rapfi():
 p=read(D/'RAPFI_PLAN86.json');m=read(D/'RAPFI_MODEL86.json')
 locked('RAPFI_MODEL86.json','0798d30430520a987c4280951b7a208c0eaa9f51')
 assert sha(p['binary'])==p['binary_sha256'] and sha(p['bridge'])==p['bridge_sha256']
 for a in p['assets']:assert sha(a['path'])==a['sha256']
 for a in p['prior_locks']:assert sha(ROOT/a['path'])==a['sha256']
 pairs={};totals={};seen=set()
 for sp in ('TRAIN','CAL'):
  l=read(D/f'RAPFI_{sp}_LOCK.json');assert l['source']==sha(D/'rapfi86.py') and l['plan']==sha(D/'RAPFI_PLAN86.json') and m[sp.lower()+'_lock']==sha(D/f'RAPFI_{sp}_LOCK.json')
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
 hist,locks=history();assert locks==m['history_locks']
 old=read(P85/'RAPFI_MODEL85.json');fit=fit_data(pairs['TRAIN'],pairs['CAL'],hist,old)
 assert all(fit[k]==m[k] for k in fit)
 l=read(D/'RAPFI_ARENA_LOCK.json');assert l['model']==sha(D/'RAPFI_MODEL86.json') and l['source']==sha(D/'rapfi86.py') and l['plan']==sha(D/'RAPFI_PLAN86.json')
 fam=C.defaultdict(lambda:C.defaultdict(C.Counter));total=C.Counter();same=C.Counter()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];ct=C.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)=={'Q96','TARGET','POST85','PRE85','POSTNEW','PRENEW','SELECT'};g0=ep['Q96'];j,color=g0['job'],g0['color'];key=(j['id'],color);assert j in p['jobs'] and j['split']=='ARENA' and key not in seen;seen.add(key)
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
 ids=list(fam);s=agg(ids);rng=random.Random(86);ds={k:[] for k in ('TARGET','POST85','PRE85','POSTNEW','PRENEW','SELECT')}
 for i in range(4000):
  u=agg(rng.choices(ids,k=len(ids)))
  for k in ds:ds[k].append([u[k]['score']-u['Q96']['score'],1-u[k]['nn_game']/u['Q96']['nn_game'],1-u[k]['nn_move']/u['Q96']['nn_move']])
 return dict(root=totals,arena=dict(total),stats=s,same_q96=dict(same),paired_ci={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in ds.items()},fit_replayed=True)

if __name__=='__main__':
 z=rapfi();(D/'RAPFI_AUDIT86.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('RAPFI_AUDIT',json.dumps(z),flush=True)
