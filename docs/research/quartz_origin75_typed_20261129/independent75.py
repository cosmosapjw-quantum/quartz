"""Exact-weight empirical channel fit, independent source census and local policy replay."""
from plan75 import D,T,P,ROOT,read,sha,raw,family
from audit75 import ATOMS,U,G,grp,old,base72,summary,category,rich,moves,means,decide
from fractions import Fraction as F
from collections import Counter,defaultdict
import json,gzip,math
POLS=('C0','LEAF','LEAF2','FRONT','CUT','HARD','ADAPT','FRONT0')
def close(x,y,tol=1e-10):
 if isinstance(x,dict):
  assert set(x)==set(y),(set(x),set(y))
  for k,v in x.items():close(v,y[k],tol)
 elif isinstance(x,(list,tuple)):
  assert len(x)==len(y)
  for a,b in zip(x,y):close(a,b,tol)
 elif isinstance(x,str) or x is None:assert x==y
 else:assert abs(x-y)<=tol*max(1.,abs(x),abs(y)),(x,y)
def weighted(rs):
 n=Counter(r['domain'] for r in rs);return [(r,F(1,len(n)*n[r['domain']])) for r in rs]
def main():
 pl=read(D/'PLAN.json');doc=read(D/'MODEL.json');fit=read(T/'FIT.json');lk=read(T/'DEV_LOCK.json')
 assert doc['O73']==read(P/'MODEL.json')['O73'] and doc['parent_model_sha256']==sha(P/'MODEL.json') and doc['dev_lock']==sha(T/'DEV_LOCK.json') and fit['model_sha256']==sha(D/'MODEL.json')
 with gzip.open(T/'DATA.json.gz','rt') as f:rows=json.load(f)
 byid={r['id']:r for r in rows};ex=set(fit['excluded']);assert set(byid)|ex==set(range(487)) and not set(byid)&ex
 ct=Counter();pres={};seen=set();witness=[];types=Counter()
 for panel in ('MAIN','ARCHIVE','NOVEL','TRANSFER'):
  lock=read(P/(panel+'_LOCK.json'));assert sha(P/(panel+'_LOCK.json'))==pl['parent_lock_sha256'][panel];cand={}
  for f0 in lock['files']:
   f=P/f0['file'];assert sha(f)==f0['sha256']
   for gs in raw(f):
    for arm in ('C0','MIX'):
     g=gs[arm]
     for i,r in enumerate(g['rows']):
      p=r.get('resident72',{}).get('prefix',{})
      if not p.get('pair_ok') or r['resident72']['op']!=0:continue
      k=(g['seed'],tuple(r['history']),g['color']);s=r['allocation65'];a=s['chosen'];bd={m:(l,u) for m,l,u in r['partial']['bounds']};es={m:(n,w,pr) for m,n,w,pr in s['edges']}
      elig=[m for m in s['safe'] if bd[m][0]!=bd[m][1]]
      f=[m for m in elig if es[m][0] and m!=a];e=[m for m in elig if not es[m][0] and m!=a]
      if a not in elig or not es[a][0] or not f or not e:continue
      def key(m):
       n,w,pr=es[m];l,u=bd[m];return (max(l,min(u,w/n)),n,pr,-m)
      ts={'5':max(f,key=key),'6':max(e,key=lambda m:(es[m][2],-m))}
      cand.setdefault(k,(f0['file'],arm,i,g['job']['id'],ts,s,r['partial']['bounds'],rich(p)))
  js=[j for j in pl['roots'] if j['domain']==panel];assert len(js)==len(cand)
  for j in js:assert cand[j['seed'],tuple(j['history']),j['color']]==(j['source_file'],j['source_arm'],j['source_index'],j['family_id'],j['targets'],j['snapshot'],j['bounds'],j['rich'])
  ct['census_roots']+=len(js)
 for f0 in lk['files']:
  f=T/f0['file'];assert sha(f)==f0['sha256']
  for z in raw(f):
   j=z['job'];i=j['id'];assert j==pl['roots'][i] and i not in seen;seen.add(i)
   ms=[j['incumbent'],j['targets']['5'],j['targets']['6']];ys=[[z['games'][rho][str(m)]['score2'] for m in ms] for rho in ('FREE','MA4')];d=[sum(y[k]-y[0] for y in ys) for k in (1,2)]
   assert tuple(d) in ATOMS;ct['both_zero']+=d==[0,0];ct['both_nonzero']+=all(d);ct['opposed']+=d[0]*d[1]<0
   ct['regime_reversal']+=sum((ys[0][k]-ys[0][0])*(ys[1][k]-ys[1][0])<0 for k in (1,2))
   def qstat(key,arm):
    return [[sum(r[key] for r in z['games'][rho][str(m)]['rows'] if r['arm']==arm) for m in ms] for rho in ('FREE','MA4')]
   nn=qstat('actual_nn','Q');cpu=qstat('cpu_ns','Q');Bnn=sum(map(sum,qstat('actual_nn','B')));Bcpu=sum(map(sum,qstat('cpu_ns','B')))
   obs={}
   for k,r in z['operations'].items():
    op=int(k);p=r['resident75']['prefix'];assert p['pair_ok'] and moves(p)==ms
    if i in pres:assert p==pres[i]
    else:pres[i]=p
    t=r['typed75'];f1=t['frontier'];c=category(r)
    obs[k]=dict(category=c,physical=r['actual_nn']-p['physical'],cpu=r['extra_cpu_ns'],before=t['before'],after=t['after'],terminal=[v[2] for v in r['allocation65']['steps'][4:]],nodes=f1['nodes'] if f1 else 0,replies=len(f1['replies']) if f1 else 0,resolved=sum(v[1]==v[2] for v in f1['replies']) if f1 else 0)
    ct['requests']+=1;ct['diagnostic_physical']+=r['actual_nn'];ct['extra_physical']+=obs[k]['physical'];ct['extra_terminal']+=sum(obs[k]['terminal'])
    types[(j['split'],('LEAF' if op<=3 else 'LEAF2' if op<=6 else 'FRONT'),c)]+=1
    if op>=7:
     ct['frontier_nodes']+=obs[k]['nodes'];ct['frontier_replies']+=obs[k]['replies'];ct['frontier_resolved']+=obs[k]['resolved']
     if t['before']!=t['after']:
      idx=(op-1)%3;bd=t['after'][idx][1:];assert bd[0]==bd[1]
      ct['frontier_contractions']+=1;ct['proof_'+str(bd[0])]+=1
      vals=[y[idx] for y in ys];ct['minimax_loss_policy_win']+=bd[0]==-1 and any(v==2 for v in vals);ct['minimax_win_policy_loss']+=bd[0]==1 and any(v==0 for v in vals)
      witness.append(dict(id=i,split=j['split'],domain=j['domain'],seed=j['seed'],history=j['history'],target=ms[idx],op=op,old=t['before'][idx],new=t['after'][idx],scores2=vals,all_scores2=ys,frontier_bound=f1['bound'],resolved_replies=[v for v in f1['replies'] if v[1]==v[2]],source_file=f0['file'],source_sha256=f0['sha256']))
   if i in ex:continue
   row=byid[i];assert row['family_key']==list(family(j['source_opening'])) and row['board']==list(family(j['history'])) and row['split']==j['split'] and row['rich']==j['rich']
   close(row['x'],base72.vec(pres[i]));close(row['d'],d);close(row['ys'],ys);close(row['nn'],nn);close(row['cpu'],cpu);close(row['obs'],obs);assert row['Bcpu']==Bcpu and row['Bnn']==Bnn
 assert len(seen)==ct['census_roots']==487 and ct['requests']==4383
 for k in ('diagnostic_physical','extra_physical'):assert ct[k]==lk['counts'][k]
 tr=[r for r in rows if r['split']=='TRAIN'];hold=[r for r in rows if r['split']!='TRAIN']
 for k in ('family_key','board'):assert not {tuple(r[k]) for r in tr}&{tuple(r[k]) for r in hold}
 ref=round(F(sum(r['Bcpu'] for r in tr),sum(r['Bnn'] for r in tr)));assert doc['cpu_ref_ns']==fit['cpu_ref_ns']==ref
 for op in range(1,10):
  k=str(op);K=5 if op<=6 else 7
  for g in (False,True):
   rs=[r for r in tr if r['rich']==g];fallback=not rs;rs=rs or tr;N=len(rs);c=[[F(0) for _ in range(K)] for _ in range(9)];nn=cpu=F(0)
   for r,w in weighted(rs):
    o=r['obs'][k];c[grp(r['d'])][o['category']]+=w*N;nn+=w*o['physical'];cpu+=w*o['cpu']
   q=[(sum(r[z] for r in c)+F(1,2))/(N+F(K,2)) for z in range(K)];L=[[(v+8*p)/(sum(r)+8) for v,p in zip(r,q)] for r in c]
   assert all(sum(v)==1 for v in L)
   model=doc['channels'][k][str(int(g))]
   close(dict(n=N,fallback=fallback,counts=[[float(v) for v in r] for r in c],pool=list(map(float,q)),L=[[float(v) for v in r] for r in L],physical=float(nn),cpu=float(cpu),cost=float((nn+cpu/ref)/500)),model)
 groups={};checks=0
 for sp in ('CAL','LOCALTEST'):
  rs=[r for r in rows if r['split']==sp];m=defaultdict(Counter);cs=defaultdict(Counter);lv=defaultdict(Counter);lc=defaultdict(Counter)
  for r,w in weighted(rs):
   w0=float(w);p0=old.old.decide(pres[r['id']],doc['O73'],'C0');p=p0['prior'];ms=r['moves'];b=ms.index(p0['chosen']);d=[0,*r['d']];y=ATOMS.index(tuple(r['d']));g=r['rich'];u=p0['mean'];S={};pp={};cost={}
   m['PRIOR']['nll']-=w0*math.log(p[y]);m['PRIOR']['brier']+=w0*sum((v-int(i==y))**2 for i,v in enumerate(p));m['PRIOR']['regret']+=w0*(max(d)-d[b])/4
   for op in range(1,10):
    o=r['obs'][str(op)];a=doc['channels'][str(op)][str(int(g))];L=[a['L'][k] for k in G];s=summary(p,L,b);S[op]=s
    z=o['category'];q=[v*t[z] for v,t in zip(p,L)];q=[v/sum(q) for v in q];v=means(q);i=max(range(3),key=lambda j:(v[j],j==0,-ms[j]));pp[op]=i;cost[op]=(F(o['physical'])+F(o['cpu'],ref))/500
    key='LEAF' if op<=3 else 'LEAF2' if op<=6 else 'FRONT';t=m[key];c=cs[key];f=w0/3
    t['conditional_nll']-=f*math.log(L[y][z]);t['null_nll']-=f*math.log(a['pool'][z]);t['posterior_nll']-=f*math.log(q[y]);t['posterior_brier']+=f*sum((v-int(i==y))**2 for i,v in enumerate(q))
    for k in ('evsi','mi','fish','smooth'):t[k]+=f*s[k]
    t['expected_cost']+=f*a['cost'];t['actual_cost']+=f*float(cost[op]);t['cpu_ns']+=f*o['cpu'];t['physical']+=f*o['physical'];t['always_net']+=f*((d[i]-d[b])/4-float(cost[op]))
    c['requests']+=1;c['category'+str(z)]+=1;c['changed']+=i!=b;c['help']+=d[i]>d[b];c['harm']+=d[i]<d[b];c['contraction']+=o['before']!=o['after'];c['terminal_visits']+=sum(o['terminal']);c['nodes']+=o['nodes'];c['replies']+=o['replies'];c['resolved']+=o['resolved'];c['above_price']+=s['evsi']>a['cost'];checks+=1
   for pol in POLS:
    z=decide(pres[r['id']],doc,pol);op=z['op'];i=pp[op] if op else b
    if op:
     close(z['beliefs'][str(op)],S[op])
    if pol=='CUT':i=b
    if pol=='HARD':
     bd=r['obs'][str(op)]['after'];v=[j for j in range(3) if bd[j][1]>bd[b][2]];i=max(v,key=lambda j:(bd[j][1],u[j],-ms[j])) if v else b
    c=lc[pol];a=lv[pol];o=r['obs'][str(op)] if op else dict(physical=0,cpu=0);c['roots']+=1;c['buy']+=bool(op);c['leaf']+=1<=op<=3;c['leaf2']+=4<=op<=6;c['front']+=7<=op<=9;c['physical']+=o['physical'];c['cpu']+=o['cpu'];c['changed']+=i!=b;c['help']+=d[i]>d[b];c['harm']+=d[i]<d[b]
    a['gain']+=w*F(d[i],4);a['incremental_nn']+=w*(F(d[i]-d[b],4)-F(o['physical'],500));a['incremental_combined']+=w*(F(d[i]-d[b],4)-F(o['physical'],500)-F(o['cpu'],500*ref))
    for j,rho in enumerate(('FREE','MA4')):
     a['whole_combined_'+rho]+=w*(F(r['ys'][j][i]-r['ys'][j][b],2)-F(r['nn'][j][i]-r['nn'][j][b]+o['physical'],500)-F(r['cpu'][j][i]-r['cpu'][j][b]+o['cpu'],500*ref))
  f=fit['groups'][sp+':ALL']
  for k,t in m.items():close(dict(t),f['metrics'][k]['point']);close(dict(cs[k]),f['metrics'][k]['counts'])
  for k,t in lv.items():close({k:float(v) for k,v in t.items()},f['local'][k]['point']);close(dict(lc[k]),f['local'][k]['counts'])
  groups[sp]=dict(roots=len(rs),local={k:dict(point={a:float(v) for a,v in t.items()},counts=dict(lc[k])) for k,t in lv.items()})
 fresh={family(j['opening']) for j in pl['jobs']};assert len(fresh)==60
 for lock in pl['prior_locks']:
  f=ROOT/lock['path'];assert sha(f)==lock['sha256']
  prev={family(j['opening']) for j in read(f).get('jobs',[]) if isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(x)==int and 0<=x<49 for x in j['opening'])};assert not fresh&prev
 out=dict(counts=dict(ct),channels_verified=18,conditional_groups_verified=162,cpu_ref_ns=ref,heldout_summary_checks=checks,groups=groups,type_counts={':'.join(map(str,k)):v for k,v in types.items()},prior_locks=len(pl['prior_locks']),fresh_families=60,model_sha256=sha(D/'MODEL.json'))
 (T/'INDEPENDENT.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
 (T/'PROOF_WITNESSES.json').write_text(json.dumps(dict(scope='actual dev frontier contraction; fixed continuation outcomes are not minimax, no refit',cases=witness),indent=2,sort_keys=True)+'\n')
 print('INDEPENDENT',dict(ct),'channels',18,'checks',checks,'cpu',ref,flush=True)
 print('WITNESSES',[(r['id'],r['split'],r['target'],r['new'],r['scores2']) for r in witness],flush=True)
if __name__=='__main__':main()
