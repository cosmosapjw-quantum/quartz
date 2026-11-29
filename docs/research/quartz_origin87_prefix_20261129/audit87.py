"""Independent receipt reconstruction, scalar posterior and actual same-tree replay."""
from paths87 import D,T,P86,P85,P84,P83,ROOT,read,sha
from data87 import rows,labels,historical,raw
from audit83 import root as oldroot,receipt,boardkey,winner,check_cont,scalar_score,move_check
from audit84 import eq
from action83 import pool,snapshot
from fit87 import fit_all,one,base,metrics,fixed_results
from early87 import clean,margin,support,features,context,gate_x,frozen_move,action,should_go,PRICE
from collect87 import inputs,b,load_eval,native58,qsearch
from bridge87 import PrefixResident
from arena84 import decide as decide84
from policy82 import PREFIX,prefix_move
from kg84 import observation
import numpy as np,collections as C,json,subprocess,math,random
def scalar(mod,xx,risk=False):
 if mod is None:return 0.
 mu=[sum(t*M[i] for t,M in zip(xx,mod['M']))*mod['scale'][i] for i in (0,1)]
 q=sum(xx[i]*mod['P'][i][j]*xx[j] for i in range(len(xx)) for j in range(len(xx)))
 v=[mod['scale'][0],-.01*mod['scale'][1]];var=max(0.,q*sum(v[i]*mod['Sigma'][i][j]*v[j] for i in (0,1) for j in (0,1)))
 return mu[0]-.01*mu[1]-(math.sqrt(var) if risk else 0.)
def check_early(r,h):
 leaf=receipt(r,h)
 if 'prefix87' not in r:
  assert r['kind'] in ('CERTIFICATE','PARTIAL47') and r['actual_nn']==0
  return leaf
 z=r['prefix87'];ss=z['trace'];cap=r['cap'];assert cap in (0,1,2,4) and cap==r['visits'] and z['chosen']==r['move'] and r['move'] in ss[-1]['safe']
 assert [s['k'] for s in ss]==[k for k in (0,1,2,4) if k<=cap] and r['actual_nn']==ss[-1]['physical']
 s0=ss[0];assert s0['physical']==s0['logical']==1 and all(e[1]==0 and e[2]==0 for e in s0['edges'])
 for s in ss:
  k=s['k'];assert s['history']==h and s['safe']==s0['safe'] and s['bounds']==s0['bounds'] and s['geometry']==s0['geometry'] and s['incumbent'] in s['safe']
  assert len(s['paths'])==len(s['steps'])==k and s['paths']==ss[-1]['paths'][:k] and s['steps']==ss[-1]['steps'][:k]
  ct=C.Counter();w=C.defaultdict(float);term=0
  for step,path in zip(s['steps'],s['paths']):
   assert step[0]==path[0] and step[0] in s['safe'] and len(set(h+path))==len(h)+len(path);ct[step[0]]+=1;w[step[0]]+=step[1];term+=int(step[2])
  assert s['logical']==1+k-term
  if k:assert s['physical']==s['steps'][-1][4] and s['logical']==s['steps'][-1][3]
  assert all(e[1]==ct[e[0]] and abs(e[2]-w[e[0]])<1e-12 and e[3]==ee[3] for e,ee in zip(s['edges'],s0['edges']))
 assert r['allocation65']['steps']==ss[-1]['steps'] and r['allocation65']['edges']==ss[-1]['edges']
 return leaf
def screen_check(ep,p):
 j=ep['job'];h=j['start'].copy();seen={};cost=0
 for i,x in enumerate(ep['screen']):
  assert x['history']==h and winner(h) is None and len(h)<=p['scan_max_ply'];r=x['receipt'];check_early(r,h);assert r['actual_nn']==x['nn'];cost+=x['nn']
  phase='early' if len(h)<p['late_cut'] else 'late';assert x['phase']==phase
  ss=r.get('prefix87',{}).get('trace',[])
  elig=bool(ss and len(ss[0]['safe'])>=2);assert x['safe']==(len(ss[0]['safe']) if elig else 0)
  if elig:
   assert x['margin']==margin(ss[0]);seen.setdefault(phase,[]).append((i,x['margin']))
  else:assert x['margin'] is None and not x['selected']
  if 'baseline_move' in x:
   a=x['baseline_move'];assert a not in h and 0<=a<49;cost+=x['baseline_nn'];h.append(a)
  else:assert i==len(ep['screen'])-1
 expected=[min(v,key=lambda t:(t[1],t[0]))[0] if j['stress'] else v[0][0] for v in seen.values()]
 assert expected==[i for i,x in enumerate(ep['screen']) if x['selected']]
 assert [ep['screen'][i]['history'] for i in expected]==[r['history'] for r in ep['roots']]
 assert cost==ep['screen_nn']
def main():
 p=read(D/'PLAN87.json');m=read(D/'MODEL87.json');old86=read(P86/'MODEL86.json');old84=read(P84/'MODEL84.json');old83=read(P83/'MODEL83.json');doc,ref,joint=inputs();bi=read(D/'BINARY87.json')
 assert sha(T/'mcts_demo')==bi['binary'] and sha(T/'mcts_frozen86')==bi['old']
 for f,h in {**p['refs'],**p['prior_locks']}.items():assert sha(ROOT/f)==h
 commit='07c39ecfa53098035a1d81e2d1a4b4b84319c972';assert subprocess.check_output(['git','show',commit+':'+str((D/'MODEL87.json').relative_to(ROOT))])==(D/'MODEL87.json').read_bytes()
 assert not any('/TEST_' in x or '/ARENA_' in x for x in subprocess.check_output(['git','ls-tree','-r','--name-only',commit,str(D.relative_to(ROOT))],text=True).splitlines())
 hist=historical();oldkeys={boardkey(r['history']) for r in hist};keys={};totals={};xs={}
 for sp in ('TRAIN','CAL','TEST'):
  l=read(D/f'{sp}_LOCK.json');ct=C.Counter();seen=set()
  for f in l['files']:
   assert sha(D/f['file'])==f['sha256'];part=C.Counter();pl=0
   for ep in raw(D/f['file']):
    j,s=ep['job'],ep['seed'];assert j in p['jobs'] and j['split']==sp and (j['id'],s) not in seen;seen.add((j['id'],s));screen_check(ep,p)
    part['screened']+=1;part['eligible']+=len(ep['roots']);part['screen_nn']+=ep['screen_nn']
    for r in ep['roots']:
     h=r['history'];pre=r['prefix'];a0=r['arms']['C0']['chosen'];ss=r['stages'];assert pre==clean(ss['4']) and r['early']['prefix87']['trace']==[ss[str(k)] for k in (0,1,2,4)]
     pl+=check_early(r['early'],h)
     assert r['early_nn']==r['early']['actual_nn']==r['arms']['C0']['result']['actual_nn'] and ss['4']['paths']==r['arms']['C0']['result']['resident76']['paths']
     acts={z['chosen'] for z in r['arms'].values()}|set(pool(pre,a0))|set(pool(snapshot(pre,r['arms']['U8']['result']),a0))
     old=dict(r,continuations={str(a):r['continuations'][str(a)] for a in acts});old['continuation_nn']=sum(z['nn'] for q in old['continuations'].values() for z in q.values())
     pl+=oldroot(old,p,doc,ref,joint)
     new={a for s0 in ss.values() for a in support(s0)}|{frozen_move(ss['4'],s,doc,ref,b,k) for k in ('KX5','VX2')}
     assert set(map(int,r['continuations']))==acts|new
     for a in new-acts:
      for mode,z in r['continuations'][str(a)].items():check_cont(z,h,a,mode)
     assert r['continuation_nn']==sum(z['nn'] for q in r['continuations'].values() for z in q.values())
     part['early_nn']+=r['early_nn'];part['stage_views']+=4;part['programs']+=len(r['arms']);part['program_nn']+=r['program_nn'];part['continuation_nn']+=r['continuation_nn'];part['actions']+=len(r['continuations']);part['continuations']+=sum(len(q) for q in r['continuations'].values());part['continuation_moves']+=sum(len(z['rows']) for q in r['continuations'].values() for z in q.values())
   part['feature_rows']=sum(part[k] for k in ('screen_nn','early_nn','program_nn','continuation_nn'));part['leaf_rows']=f['counts']['leaf_rows'];assert pl<=part['leaf_rows']<=pl+part['screen_nn']+part['continuation_nn']
   assert dict(part)==f['counts'];ct.update(part)
  assert dict(ct)==l['counts'] and seen=={(j['id'],s) for j in p['jobs'] if j['split']==sp for s in p['seeds']};totals[sp]=dict(ct);xs[sp]=rows(sp,D);keys[sp]={boardkey(r['history']) for r in xs[sp]};print('ROOT',sp,dict(ct),flush=True)
 overlap={f'{a}/{b}':len(keys[a]&keys[b]) for a,b in [('TRAIN','CAL'),('TRAIN','TEST'),('CAL','TEST')]};prior={s:len(k&oldkeys) for s,k in keys.items()}
 tr,ca,te=[labels(s,D) for s in ('TRAIN','CAL','TEST')]
 fit=fit_all(tr,ca,hist,p,old86,doc,ref);assert all(eq(v,m[k]) for k,v in fit.items())
 z={a:[one(g['model'],r,g['spec'],doc,ref) for r in te] for a,g in m['grammars'].items()}
 for a in ('KX5','VX2'):z[a]=[base(r,a,doc,ref) for r in te]
 for a in ('C0','U8',m['native']):z[a]=fixed_results(te,a)
 for a,aa in m['aliases'].items():z[a]=z[aa]
 test={a:metrics(te,v) for a,v in z.items()};dist={a:dict(C.Counter(str(v.get('k',4)) for v in rr)) for a,rr in z.items()}
 stress={}
 for sp,rs in [('TRAIN',tr),('CAL',ca),('TEST',te)]:
  stress[sp]={str(k):dict(roots=len(v),families=len({r['family'] for r in v}),mean_margin=sum(margin(r['stages']['0']) for r in v)/len(v) if v else None) for k in (False,True) for v in [[r for r in rs if r['stress']==k]]}
 test_strata={str(k):{a:metrics([r for r in te if r['stress']==k],[v for r,v in zip(te,rr) if r['stress']==k]) for a,rr in z.items()} for k in (False,True) if any(r['stress']==k for r in te)}
 l=read(D/'ARENA_LOCK.json');assert l['model']==sha(D/'MODEL87.json')
 for k,f in [('plan','PLAN87.json'),('runner','arena87.py'),('collect','collect87.py'),('policy','early87.py'),('bridge','bridge87.py')]:assert l[k]==sha(D/f)
 fam=C.defaultdict(lambda:C.defaultdict(C.Counter));cts=C.Counter();seen=set();same=C.Counter();outcomes=C.Counter();stops=C.defaultdict(C.Counter);decisions=0;callbacks=0
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];part=C.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)==set(m['arena_arms']);g0=ep['C0'];key=(g0['job']['id'],g0['seed'],g0['color']);assert key not in seen;seen.add(key)
   for a,g in ep.items():
    j,s,color=g['job'],g['seed'],g['color'];assert (j['id'],s,color)==key and j in p['jobs'] and j['split']=='ARENA'
    h=j['opening'].copy();nn=0;c=fam[j['id']][a]
    for r in g['rows']:
     assert winner(h) is None and r['history']==h and r['ply']==len(h);side=1-2*(len(h)%2);q=side==color;assert r['player']==side and r['arm']==('Q' if q else 'B')
     move=r['played'];assert type(move) is int and 0<=move<49 and move not in h;nn+=r['actual_nn']
     if 'voc87' in r:
      assert q;part['leaf_rows']+=check_early(r,h);v=r['voc87'];gr=m['grammars'][v['grammar']];sp,mm=gr['spec'],gr['model'];ss=r['prefix87']['trace'];assert len(ss)==len(v['decisions'])
      for snap,d0 in zip(ss,v['decisions']):
       k=snap['k'];a0=snap['incumbent'];ids=support(snap,sp['pool'])
       if k==4 and sp['terminal']=='KX5':a1=frozen_move(snap,s,doc,ref,b,'KX5')
       elif sp['read']=='ANCHOR':a1=a0
       elif sp['read']=='PRIOR':a1=min(ids,key=lambda a:(-next(e[3] for e in snap['edges'] if e[0]==a),a))
       else:
        mod=mm['read'][str(k)];sc={i:0. if i==a0 else scalar(mod,features(snap,i,s,sp['groups']),sp['read']=='LCB') for i in ids};a1=min(ids,key=lambda i:(-round(sc[i],12),i!=a0,i))
       ga=scalar(mm.get('gain',{}).get(str(k)),gate_x(snap,s,a1)) if sp['stop']=='ADAPT' else None
       go=k!=4 and (ga>0 if ga is not None else context(snap,s)[6]>.6 and context(snap,s)[5]<.08 if sp['stop']=='ENTROPY' else k<int(sp['stop']))
       assert a1==action(mm,snap,s,sp,doc,ref,b)==d0['move'] and go==should_go(mm,snap,s,a1,sp)==d0['go'] and eq(ga,d0['gain'])
       callbacks+=1
      assert not v['decisions'][-1]['go'] and all(d['go'] for d in v['decisions'][:-1]) and move==v['chosen']==v['decisions'][-1]['move'] and v['physical']==r['actual_nn'];stops[a][str(v['k'])]+=1;decisions+=1
     else:
      part['leaf_rows']+=receipt(r,h)
      if 'voc84' in r:
       v=r['voc84'];d=v['decision'];pre=r['resident76']['prefix'];ba=b.choose(pre,doc,ref,b.config([],4,False),.5);nm=m['aliases'].get(a,a);nm='CHOSEN' if nm=='KX5' else nm
       expected=decide84(pre,doc,ref,joint,p['arms'],nm,old84,old83,s);assert eq(expected,d)
       kind=d['kind84'];which=d['program84'];sc=None
       if kind=='OLD':
        g1=old83['grammars'][d['grammar84']];spec=g1['spec'];snap=snapshot(pre,r if d['paid84'] else None)
        sc={str(i):scalar_score(g1['model'],snap,ba,i,s,int(d['paid84']),spec,.01) for i in pool(snap,ba['anchor'],spec['pool'])}
       elif kind=='NEW':
        mu=d['mu84'];ids=d['ids84']
        if d['paid84']:
         t=d['target84'];o=old84['obs'];i=ids.index(t);K=d['K84'];beta=o['beta'];y=observation(pre,snapshot(pre,r),t);from kg84 import obsfeature
         bias=sum(x*y for x,y in zip(obsfeature(pre,ba,t),o['intercept']));mu=[u+K[z][i]*beta*(y-bias-beta*mu[i])/(beta**2*K[i][i]+o['noise']) for z,u in enumerate(mu)]
        sc=dict(zip(map(str,ids),mu))
       else:
        d1=dict(d,program78=which);move_check(pre,r,d1,move if which not in PREFIX else d['anchor'],p['arms'][which],which,ref,joint,ba)
        if which in PREFIX:assert move==prefix_move(pre,d['anchor'],which)
       if sc is not None:assert eq(sc,v['scores']) and move==min(map(int,sc),key=lambda i:(-round(sc[str(i)],12),i!=ba['anchor'],i))
       assert v['chosen']==move and v['physical_extra']==r['actual_nn']-pre['physical'];decisions+=1
      elif 'voc85' in r:
       # Frozen VX2 is FREE, compare scalar projected readout.
       v=r['voc85'];d=v['decision'];pre=r['resident76']['prefix'];ba=b.choose(pre,doc,ref,b.config([],4,False),.5);om=read(P85/'MODEL85.json');gr=om['grammars'][v['grammar']];assert not d['target85']
       sc={str(i):scalar_score(gr['model'],pre,ba,i,s,0,dict(groups=gr['spec']['groups'],gate='MEAN'),.01) for i in d['ids85']}
       assert eq(sc,v['scores']) and move==v['chosen']==min(map(int,sc),key=lambda i:(-round(sc[str(i)],12),i!=ba['anchor'],i));decisions+=1
      else:assert move==r['move'] and ((not q and r['cap']==32) or (q and r['kind'] in ('CERTIFICATE','PARTIAL47')))
     if q:c['nn']+=r['actual_nn'];c['moves']+=1;c['cpu']+=r['cpu_ns'];c['wall']+=r['wall_ns']
     h.append(move)
    w=winner(h);assert w is not None and w==g['winner'] and h==g['history'] and g['score2']==1+color*w and nn==g['actual_nn']
    c['games']+=1;c['score2']+=g['score2'];part['games']+=1;part['moves']+=len(g['rows']);part['physical']+=nn
    for aa in ('KX5','VX2','C0'):
     same[f'{a}/{aa}']+=all(g[k]==ep[aa][k] for k in ('history','score2','actual_nn'));outcomes[f'{a}/{aa}']+=g['score2']!=ep[aa]['score2']
   part['episodes']+=1
  part['feature_rows']=part['physical'];assert dict(part)==f['counts'];cts.update(part)
 assert dict(cts)==l['counts'] and len(seen)==96
 def stat(c):return dict(games=c['games'],score=c['score2']/(2*c['games']),nn_game=c['nn']/c['games'],nn_move=c['nn']/c['moves'],cpu_ms_game=c['cpu']/1e6/c['games'],wall_ms_game=c['wall']/1e6/c['games'],own_nn=c['nn'],own_moves=c['moves'])
 def agg(ids):
  out={a:C.Counter() for a in m['arena_arms']}
  for j in ids:
   for a,c in fam[j].items():out[a].update(c)
  return {a:stat(c) for a,c in out.items()}
 ids=list(fam);s=agg(ids);rng=random.Random(87);bb={a:[] for a in m['arena_arms']}
 for _ in range(4000):
  u=agg(rng.choices(ids,k=len(ids)))
  for a,v in bb.items():v.append([u[a]['score']-u['KX5']['score'],1-u[a]['nn_game']/u['KX5']['nn_game'],1-u[a]['nn_move']/u['KX5']['nn_move'],1-u[a]['cpu_ms_game']/u['KX5']['cpu_ms_game']])
 ci={a:np.quantile(v,[.025,.975],axis=0).tolist() for a,v in bb.items()}
 replay=[];native58.T=T
 for seed in p['seeds']:
  r=next(x for x in xs['TEST'] if x['seed']==seed);h=r['history'];ev=load_eval(seed)
  with PrefixResident(ev,bin=T/'mcts_demo') as sv:
   for k in (0,1,2,4):
    x,_=sv.early(h,lambda s:(s['k']<k,s['incumbent']));assert x['prefix87']['trace']==r['early']['prefix87']['trace'][:len(x['prefix87']['trace'])];check_early(x,h);replay.append(dict(seed=seed,k=k,nn=x['actual_nn']))
  with PrefixResident(ev,bin=T/'mcts_frozen86') as sv:
   x,c,a=qsearch(sv,h,p['arms'],'C0',doc,ref,joint);assert x['resident76']['prefix']==r['prefix'] and x['resident76']['paths']==r['stages']['4']['paths'] and x['cache_receipt']==r['early']['cache_receipt'];replay.append(dict(seed=seed,k=4,nn=x['actual_nn'],old=True))
  assert ev.rows==sum(x['nn'] for x in replay if x['seed']==seed)
 out=dict(root=totals,canonical_overlap=overlap,prior_overlap=prior,fit_replayed=True,stress=stress,test=test,test_stops=dist,test_strata=test_strata,arena=dict(cts),arena_stats=s,paired_ci_vs_kx5=ci,stops=dict(stops),same=dict(same),outcome_disagreement=dict(outcomes),decisions=decisions,callbacks=callbacks,replay=replay)
 (D/'AUDIT87.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('AUDIT',json.dumps({k:out[k] for k in ('canonical_overlap','prior_overlap','stress','arena','stops','decisions','callbacks','replay')}),flush=True);print('TEST',json.dumps({a:test[a] for a in m['arena_arms'] if a in test}),flush=True);print('ARENA',json.dumps(s),flush=True)
if __name__=='__main__':main()
