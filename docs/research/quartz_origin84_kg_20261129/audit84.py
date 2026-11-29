"""Locked data, scalar readout, realized cost, and paired family audit."""
from paths84 import D,T,P83,ROOT,read,sha
from data84 import rows,labels,historical,raw
from audit83 import root,receipt,scalar_score,screen_check,boardkey,winner,move_check
from action83 import pool,snapshot
from fit84 import fit_all,evaluate,oldeval,choose_pre,metrics,fixed_results
from arena84 import decide
from collect84 import inputs,b,load_eval,continuation,native58
from bridge84 import TargetResident
from kg84 import observation,obsfeature
from policy82 import PREFIX,prefix_move
import numpy as np,collections as C,json,subprocess,math,random
def eq(a,b):
 if isinstance(a,dict):return a.keys()==b.keys() and all(eq(a[k],b[k]) for k in a)
 if isinstance(a,(list,tuple)):return isinstance(b,(list,tuple)) and len(a)==len(b) and all(eq(x,y) for x,y in zip(a,b))
 if isinstance(a,float):return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
 return a==b
def target_check(pre,r,a,h):
 leaf=receipt(r,h);z=r['resident76'];paths=z['paths']
 assert z['prefix']==pre and z['target84']==a and len(paths)==8 and all(x[0]==a for x in paths[4:])
 assert 0<=r['actual_nn']-pre['physical']<=4
 return leaf
def main():
 p=read(D/'PLAN84.json');m=read(D/'MODEL84.json');old=read(P83/'MODEL83.json');doc,ref,joint=inputs();bi=read(D/'BINARY84.json')
 assert sha(T/'mcts_demo')==bi['binary'] and sha(T/'libreadout84.so')==bi['readout']
 assert subprocess.check_output(['git','show','f25b90f758ca558a0576e45b3fc0eb58e5f37dff:'+str((D/'MODEL84.json').relative_to(ROOT))])==(D/'MODEL84.json').read_bytes()
 totals={};xs={};keys={};exact={}
 for sp in ('TRAIN','CAL','TEST'):
  l=read(D/f'{sp}_LOCK.json');assert sha(D/f'{sp}_LOCK.json')==sha(T/f'{sp}_LOCK.json')
  ct=C.Counter()
  for f in l['files']:
   assert sha(D/f['file'])==f['sha256'];part=C.Counter();pl=0
   for x in raw(D/f['file']):
    screen_check(x,p);part['screened']+=1;part['eligible']+=len(x['roots']);part['screen_nn']+=x['screen_nn']
    for r in x['roots']:
     pl+=root(r,p,doc,ref,joint);pre=r['prefix'];h=r['history'];a0=r['arms']['C0']['chosen'];basepaths=r['arms']['C0']['result']['resident76']['paths']
     assert set(map(int,r['targets']))==set(pool(pre,a0))-{a0}
     for aa,v in r['targets'].items():
      a=int(aa);z=v['result'];pl+=target_check(pre,z,a,h);assert z['resident76']['paths'][:4]==basepaths and aa in r['continuations']
      assert v['extra']==z['actual_nn']-pre['physical'] and v['obs']==observation(pre,snapshot(pre,z),a)
     assert r['target_nn']==sum(v['result']['actual_nn'] for v in r['targets'].values())
     part['targets']+=len(r['targets']);part['target_nn']+=r['target_nn'];part['programs']+=len(r['arms']);part['program_nn']+=r['program_nn'];part['continuation_nn']+=r['continuation_nn'];part['actions']+=len(r['continuations']);part['continuations']+=sum(len(q) for q in r['continuations'].values());part['continuation_moves']+=sum(len(v['rows']) for q in r['continuations'].values() for v in q.values())
   part['feature_rows']=sum(part[k] for k in ('screen_nn','program_nn','target_nn','continuation_nn'));part['leaf_rows']=f['counts']['leaf_rows']
   assert pl<=part['leaf_rows']<=pl+part['screen_nn']+part['continuation_nn'];assert dict(part)==f['counts'];ct.update(part)
  assert dict(ct)==l['counts'];totals[sp]=dict(ct);xs[sp]=rows(sp,D);keys[sp]={boardkey(r['history']) for r in xs[sp]};exact[sp]={(r['seed'],tuple(sorted(r['history'][::2])),tuple(sorted(r['history'][1::2]))) for r in xs[sp]}
  print('ROOT',sp,dict(ct),flush=True)
 overlaps={f'{a}/{b}':len(keys[a]&keys[b]) for a,b in [('TRAIN','CAL'),('TRAIN','TEST'),('CAL','TEST')]};exactover={f'{a}/{b}':len(exact[a]&exact[b]) for a,b in [('TRAIN','CAL'),('TRAIN','TEST'),('CAL','TEST')]};assert not any(exactover.values())
 tr,ca,te=[labels(s,D) for s in ('TRAIN','CAL','TEST')]
 fit=fit_all(tr,ca,historical(),p,read(D/'GA84.json'),old);assert all(eq(v,m[k]) for k,v in fit.items())
 z={a:[evaluate(g['model'],m['obs'],r,g['spec']) for r in te] for a,g in m['grammars'].items()}
 z['SELECT83']=[oldeval(old['grammars'][old['selected']],r) for r in te];z['E0083']=[oldeval(old['grammars']['E00'],r) for r in te]
 for a in ('C0','U8'):z[a]=fixed_results(te,a)
 for a,aa in m['aliases'].items():z[a]=z[aa]
 test={k:metrics(te,v) for k,v in z.items()}
 d=[];kgs=[];rmse=[]
 for r in te:
  g=m['grammars']['K01'];ids,mu,K,t,vs=choose_pre(g['model'],m['obs'],r['pre'],r['base'],r['seed'],g['spec'])
  for a,tg in r['targets'].items():
   u=r['labels'][a]['z'][0]-.01*r['labels'][a]['z'][1];pred=sum(x*y for x,y in zip(obsfeature(r['pre'],r['base'],int(a)),m['obs']['intercept']))+m['obs']['beta']*u;rmse.append((tg['obs']-pred)**2)
   kgs.append(vs[a]['kg'])
 # A1-style utility contrasts are not claimed for independently selected test variants.
 l=read(D/'ARENA_LOCK.json')
 for k,f in [('model','MODEL84.json'),('plan','PLAN84.json'),('runner','arena84.py'),('collect','collect84.py'),('policy','kg84.py'),('bridge','bridge84.py')]:assert l[k]==sha(D/f)
 fam=C.defaultdict(lambda:C.defaultdict(C.Counter));cts=C.Counter();seen=set();same=C.Counter();paid=C.Counter();changed=C.Counter();decisions=0
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];part=C.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)==set(m['arena_arms']);g0=ep['C0'];key=(g0['job']['id'],g0['seed'],g0['color']);assert key not in seen;seen.add(key)
   for a,g in ep.items():
    j,s,color=g['job'],g['seed'],g['color'];assert (j['id'],s,color)==key and j in p['jobs'] and j['split']=='ARENA'
    h=j['opening'].copy();nn=0;c=fam[j['id']][a]
    for r in g['rows']:
     assert winner(h) is None and r['history']==h and r['ply']==len(h);side=1-2*(len(h)%2);q=side==color;assert r['player']==side and r['arm']==('Q' if q else 'B')
     move=r['played'];assert type(move) is int and 0<=move<49 and move not in h
     part['leaf_rows']+=receipt(r,h);nn+=r['actual_nn']
     if 'voc84' in r:
      assert q;v=r['voc84'];d=v['decision'];pre=r['resident76']['prefix'];base=b.choose(pre,doc,ref,b.config([],4,False),.5);expected=decide(pre,doc,ref,joint,p['arms'],a,m,old,s);assert eq(expected,d)
      kind=d['kind84'];which=d['program84']
      if kind=='NEW':
       spec=m['grammars'][d['grammar84']]['spec'];model=m['grammars'][d['grammar84']]['model'];ids=d['ids84']
       mu=[scalar_score(model,pre,base,i,s,0,dict(groups=spec['groups'],gate='MEAN'),m['price']) for i in ids];assert eq(mu,d['mu84'])
       if d['paid84']:
        t=d['target84'];target_check(pre,r,t,h);i=ids.index(t);K=d['K84'];o=m['obs'];beta=o['beta'];y=observation(pre,snapshot(pre,r),t);bias=sum(x*y for x,y in zip(obsfeature(pre,base,t),o['intercept']));mu=[u+beta*K[k][i]/(beta**2*K[i][i]+o['noise'])*(y-bias-beta*mu[i]) for k,u in enumerate(mu)];assert y==v['observation']
       else:assert v['observation'] is None
       sc=dict(zip(map(str,ids),mu))
      elif kind=='OLD':
       z0=old['grammars'][d['grammar84']];spec=z0['spec'];snap=snapshot(pre,r if d['paid84'] else None)
       sc={str(i):scalar_score(z0['model'],snap,base,i,s,int(d['paid84']),spec,m['price']) for i in pool(snap,base['anchor'],spec['pool'])}
      else:
       sc=None;d0=dict(d,program78=which)
       move_check(pre,r,d0,move if which not in PREFIX else d['anchor'],p['arms'][which],which,ref,joint,base)
       if which in PREFIX:assert move==prefix_move(pre,d['anchor'],which)
      if sc is not None:
       assert eq(sc,v['scores']);assert move==min(map(int,sc),key=lambda i:(-round(sc[str(i)],12),i!=base['anchor'],i))
      assert v['chosen']==move and v['changed']==(move!=d['anchor']) and v['physical_extra']==r['actual_nn']-pre['physical']>=0
      decisions+=1;paid[a]+=int(v['physical_extra']>0);changed[a]+=int(v['changed'])
     else:assert move==r['move'] and ((not q and r['cap']==32) or (q and r['kind'] in ('CERTIFICATE','PARTIAL47')))
     if q:c['nn']+=r['actual_nn'];c['moves']+=1;c['cpu']+=r['cpu_ns'];c['wall']+=r['wall_ns']
     h.append(move)
    w=winner(h);assert w is not None and w==g['winner'] and h==g['history'] and g['score2']==1+color*w and nn==g['actual_nn']
    c['games']+=1;c['score2']+=g['score2'];part['games']+=1;part['moves']+=len(g['rows']);part['physical']+=nn
    for b0 in ('CHOSEN','SELECT83'):
     same[f'{a}/{b0}']+=all(g[k]==ep[b0][k] for k in ('history','score2','actual_nn'))
   part['episodes']+=1
  part['feature_rows']=part['physical'];assert dict(part)==f['counts'];cts.update(part)
 assert dict(cts)==l['counts'];assert len(seen)==72
 assert same['NATIVE83/SELECT83']==72
 def stat(c):return dict(games=c['games'],score=c['score2']/(2*c['games']),nn_game=c['nn']/c['games'],nn_move=c['nn']/c['moves'],cpu_ms_game=c['cpu']/1e6/c['games'],wall_ms_game=c['wall']/1e6/c['games'],own_nn=c['nn'],own_moves=c['moves'])
 def agg(ids):
  out={a:C.Counter() for a in m['arena_arms']}
  for j in ids:
   for a,c in fam[j].items():out[a].update(c)
  return {a:stat(c) for a,c in out.items()}
 ids=list(fam);s=agg(ids);rng=random.Random(84);bb={a:[] for a in ('C0','U8','SELECT83','FORCE')}
 for _ in range(4000):
  u=agg(rng.choices(ids,k=len(ids)))
  for a,v in bb.items():v.append([u['CHOSEN']['score']-u[a]['score'],1-u['CHOSEN']['nn_game']/u[a]['nn_game'],1-u['CHOSEN']['nn_move']/u[a]['nn_move']])
 ci={a:np.quantile(v,[.025,.975],axis=0).tolist() for a,v in bb.items()}
 out=dict(root=totals,canonical_overlap=overlaps,exact_overlap=exactover,fit_replayed=True,test=test,test_obs_rmse=math.sqrt(sum(rmse)/len(rmse)),test_kg_max=max(kgs),arena=dict(cts),arena_stats=s,paired_ci=ci,paid=dict(paid),changed=dict(changed),same=dict(same),decisions=decisions)
 (D/'AUDIT84.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('AUDIT',json.dumps({k:out[k] for k in ('canonical_overlap','exact_overlap','test_obs_rmse','test_kg_max','arena','paid','same','paired_ci')}),flush=True)
 print('TEST',json.dumps({a:test[a] for a in ('C0','U8','SELECT83','CHOSEN','CORR','DIAG','MI','FORCE')}),flush=True)
 print('ARENA_STATS',json.dumps(s),flush=True)
if __name__=='__main__':main()
