from paths86 import D,T,P85,P84,P83,ROOT,read,sha
from data86 import rows,labels,historical,raw
from audit83 import root,receipt,scalar_score,screen_check,boardkey,winner,move_check
from audit84 import eq
from action83 import pool,snapshot
from fit86 import fit_all,one,metrics,fixed_results
from fit85 import frozen84,evaluate
from stop86 import flatten,diagnostic,read_score,continuation,score,xvec,sensor,pre_score
from pair86 import free,observe,trace as pair_trace,contrast_kg
from arena86 import decision
from kg84 import projected
from fit84 import oldeval
from arena85 import plan_decision
from arena84 import decide as decide84
from collect86 import inputs,b,load_eval,native58
from bridge86 import PairResident
from sensors85 import trace,vector as evector
from kg84 import obsfeature,argmax

from policy82 import PREFIX,prefix_move
import numpy as np,collections as C,json,subprocess,math,random
def main():
 p=read(D/'PLAN86.json');m=read(D/'MODEL86.json');old85=read(P85/'MODEL85.json');old=read(P84/'MODEL84.json');old83=read(P83/'MODEL83.json');doc,ref,joint=inputs();bi=read(D/'BINARY86.json')
 assert sha(T/'mcts_demo')==bi['binary'] and sha(T/'libreadout84.so')==bi['readout']
 for f,h in {**p['refs'],**p['prior_locks']}.items():assert sha(ROOT/f)==h
 commit='d28d5d50a8ac724c8c90ae8480c6fcc33fc4d8cc'
 assert subprocess.check_output(['git','show',commit+':'+str((D/'MODEL86.json').relative_to(ROOT))])==(D/'MODEL86.json').read_bytes()
 fs=subprocess.check_output(['git','ls-tree','-r','--name-only',commit,str(D.relative_to(ROOT))],text=True).splitlines();assert not any('/TEST_' in x or '/ARENA_' in x for x in fs)
 totals={};xs={};keys={};exact={};hist=historical()
 oldkeys={boardkey(r['history']) for r in hist};oldexact={(r['seed'],tuple(map(tuple,r['board']))) for r in hist}
 for sp in ('TRAIN','CAL','TEST'):
  l=read(D/f'{sp}_LOCK.json');assert sha(D/f'{sp}_LOCK.json')==sha(T/f'{sp}_LOCK.json')
  ct=C.Counter();seen=set()
  for f in l['files']:
   assert sha(D/f['file'])==f['sha256'];part=C.Counter();pl=0
   for x in raw(D/f['file']):
    j=x['job'];s=x['seed'];assert j in p['jobs'] and j['split']==sp and (j['id'],s) not in seen;seen.add((j['id'],s));screen_check(x,p);part['screened']+=1;part['eligible']+=len(x['roots']);part['screen_nn']+=x['screen_nn']
    for r in x['roots']:
     pl+=root(r,p,doc,ref,joint);pre=r['prefix'];h=r['history'];a0=r['arms']['C0']['chosen'];basepaths=r['arms']['C0']['result']['resident76']['paths']
     assert set(map(int,r['targets']))==set(pool(pre,a0))-{a0}
     for aa,v in r['targets'].items():
      a=int(aa);z=v['result'];pl+=receipt(z,h)
      assert z['resident76']['paths'][:4]==basepaths and aa in r['continuations'] and z['resident76']['target84']==a
      assert v['trace']==trace(pre,z,a) and v['extra']==v['trace']['4']['extra'] and abs(v['obs']-v['trace']['4']['y'][0])<1e-12
      assert 0<=v['trace']['1']['extra']<=v['trace']['2']['extra']<=v['trace']['4']['extra']<=4
     assert r['target_nn']==sum(v['result']['actual_nn'] for v in r['targets'].values())
     f0,ids,mu,K=free(pre,r['arms']['C0']['decision'],r['seed']);assert r['free']==f0 and set(map(int,r['pairs']))==set(ids)-{f0}
     for aa,v in r['pairs'].items():
      a=int(aa);z=v['result'];pl+=receipt(z,h)
      assert z['resident76']['paths'][:4]==basepaths and str(a) in r['continuations'] and str(f0) in r['continuations'] and z['resident76']['pair_go86']==[True,True]
      assert v['trace']==pair_trace(pre,z,[f0,a]) and v['extra']==v['trace']['3']['extra']
      assert 0<=v['trace']['1']['extra']<=v['trace']['2']['extra']<=v['trace']['3']['extra']<=3
     assert r['pair_nn']==sum(v['result']['actual_nn'] for v in r['pairs'].values())
     part['pairs']+=len(r['pairs']);part['pair_nn']+=r['pair_nn']
     part['targets']+=len(r['targets']);part['target_nn']+=r['target_nn'];part['programs']+=len(r['arms']);part['program_nn']+=r['program_nn'];part['continuation_nn']+=r['continuation_nn'];part['actions']+=len(r['continuations']);part['continuations']+=sum(len(q) for q in r['continuations'].values());part['continuation_moves']+=sum(len(v['rows']) for q in r['continuations'].values() for v in q.values())
   part['feature_rows']=sum(part[k] for k in ('screen_nn','program_nn','target_nn','pair_nn','continuation_nn'));part['leaf_rows']=f['counts']['leaf_rows']
   assert pl<=part['leaf_rows']<=pl+part['screen_nn']+part['continuation_nn'];assert dict(part)==f['counts'];ct.update(part)
  assert dict(ct)==l['counts'] and seen=={(j['id'],s) for j in p['jobs'] if j['split']==sp for s in p['seeds']}
  totals[sp]=dict(ct);xs[sp]=rows(sp,D);keys[sp]={boardkey(r['history']) for r in xs[sp]};exact[sp]={(r['seed'],(tuple(sorted(r['history'][::2])),tuple(sorted(r['history'][1::2])))) for r in xs[sp]}
  print('ROOT',sp,dict(ct),flush=True)
 overlaps={f'{a}/{b}':len(keys[a]&keys[b]) for a,b in [('TRAIN','CAL'),('TRAIN','TEST'),('CAL','TEST')]};exactover={f'{a}/{b}':len(exact[a]&exact[b]) for a,b in [('TRAIN','CAL'),('TRAIN','TEST'),('CAL','TEST')]}
 priorover={s:dict(canonical=len(keys[s]&oldkeys),exact=len(exact[s]&oldexact)) for s in keys}
 assert not any(exactover.values()),exactover
 tr,ca,te=[labels(s,D) for s in ('TRAIN','CAL','TEST')]
 fit=fit_all(tr,ca,hist,p,read(D/'GA86.json'),old85,old,old83);assert all(eq(v,m[k]) for k,v in fit.items())
 z={a:[one(g['model'],r,flatten([r]),g['spec']) for r in te] for a,g in m['grammars'].items()}
 z['SELECT83']=[oldeval(old83['grammars'][old83['selected']],r) for r in te];z['KX5']=[frozen84(old,r) for r in te]
 for a,key in [('VX2',old85['selected']),('TRACE85',old85['aliases']['TRACE'])]:
  g=old85['grammars'][key];z[a]=[evaluate(g['model'],g['channels'],r,g['spec']) for r in te]
 for a in ('C0','U8',m['native']):z[a]=fixed_results(te,a)
 for a,aa in m['aliases'].items():z[a]=z[aa]
 test={k:metrics(te,v) for k,v in z.items()};fids={a:dict(C.Counter(str(v.get('k',0)) for v in rr)) for a,rr in z.items()}
 diag={}
 for a,g in m['grammars'].items():
  if 'channel' in g['model']:diag[a]={str(k):dict(J=g['model']['channel'][str(k)]['J'],TEST=diagnostic(g['model'],flatten(te),g['spec'],k)) for k in (1,2,3)}
 l=read(D/'ARENA_LOCK.json')
 for k,f in [('model','MODEL86.json'),('plan','PLAN86.json'),('runner','arena86.py'),('collect','collect86.py'),('policy','stop86.py'),('bridge','bridge86.py')]:assert l[k]==sha(D/f)
 fam=C.defaultdict(lambda:C.defaultdict(C.Counter));cts=C.Counter();seen=set();same=C.Counter();outcomes=C.Counter();paid=C.Counter();changed=C.Counter();fidelity=C.defaultdict(C.Counter);switches=C.Counter();callbacks=C.defaultdict(C.Counter);decisions=0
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
     if 'voc86' in r or 'voc85' in r or 'voc84' in r:
      assert q;v=r.get('voc86',r.get('voc85',r.get('voc84')));d=v['decision'];pre=r['resident76']['prefix'];base=b.choose(pre,doc,ref,b.config([],4,False),.5)
      if 'voc86' in r:
       gram=m['grammars'][v['grammar']];spec=gram['spec'];model=gram['model']
       expected=decision(pre,doc,ref,joint,p['arms'],gram,s);mv=expected['initial86'];k=0;val=None;tg=None
       def scalar(mod,xx,risk=False):
        if mod is None:return 0.
        mu=[sum(t*M[i] for t,M in zip(xx,mod['M']))*mod['scale'][i] for i in (0,1)]
        q0=sum(xx[i]*mod['P'][i][j]*xx[j] for i in range(len(xx)) for j in range(len(xx)))
        p0=[mod['scale'][0],-.01*mod['scale'][1]]
        variance=max(0.,q0*sum(p0[i]*mod['Sigma'][i][j]*p0[j] for i in (0,1) for j in (0,1)))
        return mu[0]-.01*mu[1]-(math.sqrt(variance) if risk else 0.)
       def direct(row,k):
        if spec['op'] in ('KG','DIAG','MI','FEP'):
         ch=model['channel'][str(k)];x=xvec(row,0,spec);y=sensor(row,k,spec['sensor']);ss=row['diagonal'] if spec['op']=='DIAG' else row['variance']
         zz=sum(a*b for a,b in zip(ch['v'],[u-sum(xx*b for xx,b in zip(x,col)) for u,col in zip(y,zip(*ch['b']))]))
         J=sum(a*b for a,b in zip(ch['h'],ch['v']));assert eq(J,ch['J'])
         return row['mean']+ss*(zz-J*row['mean'])/(1+J*ss)
        return scalar(model['read'][str(k)],xvec(row,k,spec),spec['risk']=='LCB')
       if 'pair86' in expected:
        tg=pair_trace(pre,r,expected['pair86']);k=len(tg);row=expected['row86'];z0=r['resident76'];assert z0['pair86']==expected['pair86'] and r['cap']==4+k
        for mid in z0['pair_trace86'][:min(k,2)]:
         kk=mid['k'];row['trace'][str(kk)]=observe(pre,expected['pair86'],mid);rr=direct(row,kk);assert eq(rr,read_score(model,row,kk,spec))
         gain=scalar(model.get('gain',{}).get(str(kk)),xvec(row,kk,spec)) if spec['op'] in ('ADAPT','FORCEADAPT') else None
         go=(gain>0 if gain is not None else kk<2 if spec['op'] in ('KG','DIAG','MI','FEP') else kk<int(spec['op'][-1]))
         assert go==continuation(model,row,kk,spec)==z0['pair_go86'][kk-1]
         expected['follow86'].append(dict(k=kk,go=go,read=rr,gain=gain));callbacks[a]['continue' if go else 'stop']+=1
        row['trace']=tg;val=direct(row,k);assert eq(val,read_score(model,row,k,spec));mv=expected['pair86'][1] if val>0 else expected['pair86'][0]
       assert eq(expected,d) and mv==move==v['chosen'] and k==v['k'] and eq(val,v['read']) and tg==v['trace']
       assert v['switched']==(mv!=d['free86']);switches[a]+=int(v['switched']);fidelity[a][str(k)]+=1
       sc=None
      elif 'voc85' in r:
       gram=old85['grammars'][v['grammar']];spec=gram['spec'];model=gram['model']
       expected=plan_decision(pre,doc,ref,joint,p['arms'],gram,s);assert eq(expected,d)
       ids=d['ids85'];mu=[scalar_score(model,pre,base,i,s,0,dict(groups=spec['groups'],gate='MEAN'),m['price']) for i in ids];assert eq(mu,d['mu85'])
       if d['target85']:
        t,k=d['target85'];tg=trace(pre,r,t);assert tg==v['trace'];ch=gram['channels'][str(k)];i=ids.index(t)
        y=evector(tg,k,ch['kind']);x=obsfeature(pre,base,t);res=[u-sum(xx*b for xx,b in zip(x,col)) for u,col in zip(y,zip(*ch['b']))]
        j0=sum(a*b for a,b in zip(ch['h'],ch['v']));assert eq(j0,ch['J']);zz=sum(a*b for a,b in zip(ch['v'],res));K=d['K85'];mu=[u+K[t0][i]*(zz-j0*mu[i])/(1+j0*K[i][i]) for t0,u in enumerate(mu)];fidelity[a][str(k)]+=1
       else:assert v['trace'] is None;fidelity[a]['0']+=1
       sc=dict(zip(map(str,ids),mu))
      else:
       nm=m['aliases'].get(a,a);nm='CHOSEN' if nm=='KX5' else nm
       expected=decide84(pre,doc,ref,joint,p['arms'],nm,old,old83,s);assert eq(expected,d);kind=d['kind84'];which=d['program84']
       if kind=='OLD':
        g0=old83['grammars'][d['grammar84']];spec=g0['spec'];snap=snapshot(pre,r if d['paid84'] else None)
        sc={str(i):scalar_score(g0['model'],snap,base,i,s,int(d['paid84']),spec,.01) for i in pool(snap,base['anchor'],spec['pool'])}
       elif kind=='NEW':
        g0=old['grammars'][d['grammar84']];spec=g0['spec'];ids=d['ids84'];mu=d['mu84']
        if d['paid84']:
         from kg84 import observation
         t=d['target84'];o=old['obs'];i=ids.index(t);K=d['K84'];beta=o['beta'];y=observation(pre,snapshot(pre,r),t);bias=sum(x*y for x,y in zip(obsfeature(pre,base,t),o['intercept']));mu=[u+beta*K[t0][i]/(beta**2*K[i][i]+o['noise'])*(y-bias-beta*mu[i]) for t0,u in enumerate(mu)]
        sc=dict(zip(map(str,ids),mu))
       else:
        sc=None;d0=dict(d,program78=which);move_check(pre,r,d0,move if which not in PREFIX else d['anchor'],p['arms'][which],which,ref,joint,base)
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
    for b0 in ('CHOSEN','KX5','VX2'):
     same[f'{a}/{b0}']+=all(g[k]==ep[b0][k] for k in ('history','score2','actual_nn'));outcomes[f'{a}/{b0}']+=g['score2']!=ep[b0]['score2']
   part['episodes']+=1
  part['feature_rows']=part['physical'];assert dict(part)==f['counts'];cts.update(part)
 assert dict(cts)==l['counts'] and len(seen)==72
 def stat(c):return dict(games=c['games'],score=c['score2']/(2*c['games']),nn_game=c['nn']/c['games'],nn_move=c['nn']/c['moves'],cpu_ms_game=c['cpu']/1e6/c['games'],wall_ms_game=c['wall']/1e6/c['games'],own_nn=c['nn'],own_moves=c['moves'])
 def agg(ids):
  out={a:C.Counter() for a in m['arena_arms']}
  for j in ids:
   for a,c in fam[j].items():out[a].update(c)
  return {a:stat(c) for a,c in out.items()}
 ids=list(fam);s=agg(ids);rng=random.Random(86);bb={a:[] for a in ('C0','U8','KX5','VX2','SELECT83','TRACE85','PAIRKG','ADAPT','FORCEADAPT','STOP3','REFIT')}
 for _ in range(4000):
  u=agg(rng.choices(ids,k=len(ids)))
  for a,v in bb.items():v.append([u['CHOSEN']['score']-u[a]['score'],1-u['CHOSEN']['nn_game']/u[a]['nn_game'],1-u['CHOSEN']['nn_move']/u[a]['nn_move'],1-u['CHOSEN']['cpu_ms_game']/u[a]['cpu_ms_game']])
 ci={a:np.quantile(v,[.025,.975],axis=0).tolist() for a,v in bb.items()}
 # Actual paired STOP/CONTINUE replay and previous single-target parity.
 rr=[];native58.T=T
 for seed in p['seeds']:
  ev=load_eval(seed);r=next(x for x in xs['TEST'] if x['seed']==seed and x['pairs']);h=r['history'];pre=r['prefix'];a=int(next(iter(r['pairs'])));f0=r['free'];oldraw=r['pairs'][str(a)]['result']
  with PairResident(ev,bin=T/'mcts_demo') as sv:
   for k in (1,2,3):
    x,c=sv.resident(h,lambda pre:dict(b.choose(pre,doc,ref,b.config([],4,False),.5),visits=7,genes=[],pair86=[f0,a]),lambda p,c,mid:mid['k']<k)
    assert x['resident76']['paths']==oldraw['resident76']['paths'][:4+k] and x['resident76']['pair_trace86']==oldraw['resident76']['pair_trace86'][:k]
    assert x['allocation65']['steps']==oldraw['allocation65']['steps'][:4+k] and pair_trace(pre,x,[f0,a])=={j:v for j,v in r['pairs'][str(a)]['trace'].items() if int(j)<=k}
    rr.append(dict(seed=seed,k=k,job=r['job']['id'],a=a,nn=x['actual_nn']))
  a=int(next(iter(r['targets'])));tar=r['targets'][str(a)]['result']
  with PairResident(ev,bin=T/'mcts_frozen85') as sv:
   x,c=sv.resident(h,lambda pre:dict(b.choose(pre,doc,ref,b.config([],4,False),.5),visits=8,genes=[],target84=a,trace85=True))
   assert x['resident76']['paths']==tar['resident76']['paths'] and x['allocation65']==tar['allocation65'] and x['cache_receipt']==tar['cache_receipt'] and x['resident76']['trace85']==tar['resident76']['trace85'];rr.append(dict(seed=seed,k=4,job=r['job']['id'],a=a,nn=x['actual_nn'],old=True))
  assert ev.rows==sum(x['nn'] for x in rr if x['seed']==seed)
 out=dict(root=totals,canonical_overlap=overlaps,exact_overlap=exactover,prior_compatible_overlap=priorover,fit_replayed=True,test=test,test_fidelity=fids,diagnostics=diag,arena=dict(cts),arena_stats=s,paired_ci=ci,paid=dict(paid),changed=dict(changed),fidelity=dict(fidelity),switches=dict(switches),callbacks=dict(callbacks),same=dict(same),outcome_disagreement=dict(outcomes),decisions=decisions,replay=rr)
 (D/'AUDIT86.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('AUDIT',json.dumps({k:out[k] for k in ('canonical_overlap','exact_overlap','prior_compatible_overlap','arena','paid','fidelity','switches','callbacks','paired_ci','replay')}),flush=True)
 print('TEST',json.dumps({a:test[a] for a in ('C0','U8','SELECT83','KX5','VX2','CHOSEN','PAIRKG','DIAG','MI','FEP','ADAPT','FORCEADAPT','STOP1','STOP2','STOP3','REFIT')}),flush=True)
 print('ARENA_STATS',json.dumps(s),flush=True);print('PAIR_DIAG',json.dumps({k:diag[k] for k in ('S02','S03','S09')},indent=None),flush=True)
if __name__=='__main__':main()
