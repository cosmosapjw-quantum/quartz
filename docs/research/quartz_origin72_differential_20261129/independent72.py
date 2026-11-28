"""Independent scalar fit, native receipt identity, exact weighted local policy and compressions."""
from plan72 import D,T,P,ROOT,read,raw,sha,family
from audit72 import old,ATOMS,vec,predictions,obs_bins,category,prior,channel,summary,compress,decide
from fractions import Fraction as F
from collections import Counter,defaultdict
import json,gzip,math
POLICIES=('O71','J0','SINGLE','PAIR','DIFF','COMMON','RAW','JOINT')
def close(x,y):
 if isinstance(x,dict):
  assert set(x)==set(y),(set(x),set(y))
  for k,v in x.items():close(v,y[k])
 elif isinstance(x,(list,tuple)):
  assert len(x)==len(y)
  for a,b in zip(x,y):close(a,b)
 elif x is None or isinstance(x,str):assert x==y
 else:assert abs(x-y)<=1e-11*max(1.,abs(x),abs(y)),(x,y)
def weighted(rr):
 n=Counter(r['domain'] for r in rr)
 return [(r,F(1,len(n)*n[r['domain']])) for r in rr]
def cl(r):return ATOMS.index(tuple(r['d']))
def main():
 pl=read(D/'PLAN.json');fit=read(T/'FIT.json');doc=read(D/'MODEL.json');md=doc['joint'];lk=read(T/'DEV_LOCK.json')
 assert doc['O71']==read(P/'MODEL.json') and sha(D/'MODEL.json')==fit['model_sha256'] and sha(T/'DEV_LOCK.json')==fit['dev_lock']
 with gzip.open(T/'DATA.json.gz','rt') as f:rows=json.load(f)
 byid={r['id']:r for r in rows};excluded=set(fit['excluded']);assert set(byid)|excluded==set(range(804)) and not set(byid)&excluded
 ct=Counter();pres={};seen=set()
 for panel in ('MAIN','ARCHIVE','NOVEL','TRANSFER'):
  lock=read(P/(panel+'_LOCK.json'));assert sha(P/(panel+'_LOCK.json'))==pl['parent_lock_sha256'][panel]
  candidates={}
  for m in lock['files']:
   f=P/m['file'];assert sha(f)==m['sha256']
   for gs in raw(f):
    for arm in ('MA4','NOBUY'):
     g=gs[arm]
     for i,r in enumerate(g['rows']):
      if 'allocation65' not in r:continue
      x=r['allocation65'];a=x['chosen'];e={m:(n,w,p) for m,n,w,p in x['edges']};b={m:(l,u) for m,l,u in r['partial']['bounds']};s=[m for m in x['safe'] if b[m][0]!=b[m][1]]
      if a not in s or not e[a][0]:continue
      f=[m for m in s if m!=a and e[m][0]];q=[m for m in s if m!=a and not e[m][0]]
      if not f or not q:continue
      def key(m):n,w,p=e[m];l,u=b[m];return (max(l,min(u,w/n)),n,p,-m)
      ts={'5':max(f,key=key),'6':max(q,key=lambda m:(e[m][2],-m))}
      candidates.setdefault((g['seed'],tuple(r['history']),g['color']),(g['job']['id'],arm,i,ts,x,r['partial']['bounds']))
  js=[j for j in pl['roots'] if j['domain']==panel];assert len(js)==len(candidates)
  for j in js:
   assert candidates[(j['seed'],tuple(j['history']),j['color'])]==(j['family_id'],j['source_arm'],j['source_index'],j['targets'],j['snapshot'],j['bounds'])
  ct['census_roots']+=len(js)
 for m in lk['files']:
  f=T/m['file'];assert sha(f)==m['sha256']
  for z in raw(f):
   j=z['job'];i=j['id'];assert j==pl['roots'][i] and i not in seen;seen.add(i)
   ms=[j['incumbent'],j['targets']['5'],j['targets']['6']];ys=[[z['games'][rho][str(a)]['score2'] for a in ms] for rho in ('FREE','MA4')]
   dd=[sum(y[k]-y[0] for y in ys) for k in (1,2)];assert tuple(dd) in ATOMS;ct['both_zero']+=dd==[0,0];ct['both_nonzero']+=all(dd);ct['opposed']+=dd[0]*dd[1]<0
   ct['regime_reversal']+=sum((ys[0][k]-ys[0][0])*(ys[1][k]-ys[1][0])<0 for k in (1,2))
   nn=[[sum(r['actual_nn'] for r in z['games'][rho][str(a)]['rows'] if r['arm']=='Q') for a in ms] for rho in ('FREE','MA4')]
   obs={}
   for k,r in z['operations'].items():
    p=r['resident72']['prefix'];assert p['pair_ok'] and p['edges']==j['snapshot']['edges'] and p['incumbent']==ms[0]
    if i in pres:assert p==pres[i]
    else:pres[i]=p
    o=int(k)-2;v=[q[1] for q in r['allocation65']['steps'][4:]];q=predictions(p,o)
    obs[str(o)]=dict(raw=obs_bins(v,q,'RAW'),res=obs_bins(v,q,'RES'),v=v,pred=q,physical=r['actual_nn']-p['physical'],first_physical=r['allocation65']['steps'][4][4]-p['physical'])
    ct['requests']+=1;ct['diagnostic_physical']+=r['actual_nn'];ct['extra_physical']+=obs[str(o)]['physical']
   if i in excluded:continue
   row=byid[i];assert row['family_key']==list(family(j['source_opening'])) and row['board']==list(family(j['history'])) and row['split']==j['split']
   close(row['x'],vec(pres[i]));close(row['d'],dd);close(row['ys'],ys);close(row['nn'],nn);close(row['obs'],obs)
 assert len(seen)==ct['census_roots']==804 and ct['requests']==1608 and ct['diagnostic_physical']==lk['counts']['diagnostic_physical'] and ct['extra_physical']==lk['counts']['extra_physical']
 tr=[r for r in rows if r['split']=='TRAIN'];ca=[r for r in rows if r['split']=='CAL'];lt=[r for r in rows if r['split']=='LOCALTEST']
 assert not {tuple(r['family_key']) for r in tr}&{tuple(r['family_key']) for r in ca+lt}
 assert not {tuple(r['board']) for r in tr}&{tuple(r['board']) for r in ca+lt}
 td=weighted(tr);n=len(tr);assert sum(w for r,w in td)==1
 p0=[F(1,2)]*61
 for r,w in td:p0[cl(r)]+=w*n
 close([float(v/(n+F(61,2))) for v in p0],md['prior'])
 grad=[[.02*v for v in row] for row in md['coef']];loss=.01*sum(v*v for row in md['coef'] for v in row);unit=dict(md,temperature=1.)
 for r,w in td:
  p=prior(unit,r['x']);w=float(w);y=cl(r);loss-=w*math.log(p[y])
  for i,v in enumerate(p):
   for k,x in enumerate(r['x']):grad[i][k]+=w*(v-int(i==y))*x
 norm=math.sqrt(sum(v*v for row in grad for v in row));assert norm<1.1e-9;close(loss,fit['fit']['prior']['objective'])
 center=[math.fsum(float(w)*r['x'][i] for r,w in td) for i in range(66)];heads={'prior':dict(norm=norm,objective=loss)}
 for kind in ('RAW','RES'):
  for op in (5,6):
   m=md['channels'][kind][str(op)];z=[F(1,2)]*9
   for r,w in td:z[category(r['obs'][str(op)][kind.lower()],'full')]+=w*n
   close([float(v) for v in z],fit['fit']['channels'][kind][str(op)]['weighted_count']);close([math.log(float(v/sum(z))) for v in z],m['offset']);close(m['center'],center)
   g=[[.02*v for v in row] for row in m['coef']];loss=.01*sum(v*v for row in m['coef'] for v in row)
   for r,w in td:
    d=r['d'];h=[v*t for v in (1,d[0]/4,d[1]/4,int(d==[0,0])) for t in [1.]+[a-b for a,b in zip(r['x'],center)]]
    p=channel(md,r['x'],op,kind)[cl(r)];w=float(w);y=category(r['obs'][str(op)][kind.lower()],'full');loss-=w*math.log(p[y])
    for i,v in enumerate(p):
     for k,x in enumerate(h):g[i][k]+=w*(v-int(i==y))*x
   norm=math.sqrt(sum(v*v for row in g for v in row));assert norm<1.1e-9;close(loss,fit['fit']['channels'][kind][str(op)]['objective']);heads[kind+str(op)]=dict(norm=norm,objective=loss)
 for t,v in fit['fit']['temperature_grid']:close(v,-sum(float(w)*math.log(prior(dict(md,temperature=t),r['x'])[cl(r)]) for r,w in weighted(ca)))
 assert md['temperature']==min(fit['fit']['temperature_grid'],key=lambda x:(x[1],abs(x[0]-1),x[0]))[0]
 groups={};num=0
 for sp,rr in [('TRAIN',tr),('CAL',ca),('LOCALTEST',lt)]:
  for dom in ('ALL','MAIN','ARCHIVE','NOVEL','TRANSFER'):
   rs=[r for r in rr if dom=='ALL' or r['domain']==dom]
   if not rs:continue
   key=sp+':'+dom;met=defaultdict(Counter);mc=defaultdict(Counter);lc=defaultdict(Counter);lv=defaultdict(Counter);cmp=defaultdict(Counter);joint=Counter()
   for r,w in weighted(rs):
    fw=float(w);p=prior(md,r['x']);y=cl(r);ms=r['moves'];pre=pres[r['id']];u=[0,sum(v*d[0]/4 for v,d in zip(p,ATOMS)),sum(v*d[1]/4 for v,d in zip(p,ATOMS))];act=[0,*r['d']]
    pick=lambda v:max(range(3),key=lambda i:(v[i],i==0,-ms[i]));base=pick(u);sums={}
    a=met['PRIOR'];c=mc['PRIOR'];a['nll']-=fw*math.log(p[y]);a['brier']+=fw*sum((v-int(i==y))**2 for i,v in enumerate(p));a['oracle_regret']+=fw*(max(act)-act[base])/4;c['roots']+=1;c['switch']+=base!=0
    joint['meanF']+=fw*act[1]/4;joint['meanE']+=fw*act[2]/4;joint['product']+=fw*act[1]*act[2]/16
    for op in (5,6):
     o=r['obs'][str(op)]
     for kind in ('RAW','RES'):
      L=channel(md,r['x'],op,kind);full=summary(p,L)
      for mode in ('full',) if kind=='RAW' else ('full','single','diff','common'):
       M=compress(L,mode);s=summary(p,M);assert s['evsi']<=full['evsi']+1e-12 and s['mi']<=full['mi']+1e-12;num+=1
       b=category(o[kind.lower()],mode);post=[v*L0[b]/s['q'][b] for v,L0 in zip(p,M)];idx=pick(s['after'][b]);cost=o['first_physical'] if mode=='single' else o['physical']
       a=met[kind+':'+mode];c=mc[kind+':'+mode];f=fw/2
       a['conditional_nll']-=f*math.log(M[y][b]);a['obs_nll']-=f*math.log(s['q'][b]);a['posterior_nll']-=f*math.log(post[y]);a['posterior_brier']+=f*sum((v-int(i==y))**2 for i,v in enumerate(post))
       for nm in ('evsi','mi','fish','smooth'):a[nm]+=f*s[nm]
       a['compression_value_loss']+=f*(full['evsi']-s['evsi']);a['compression_mi_loss']+=f*(full['mi']-s['mi'])
       a['always_net']+=f*((act[idx]-act[base])/4-cost/500)
       c['pairs']+=1;c['signaling_change']+=idx!=base;c['cross_target']+=idx!=base and idx not in (0,op-4);c['help']+=act[idx]>act[base];c['harm']+=act[idx]<act[base]
       sums[op,kind,mode]=s
    chosen={}
    for pol in POLICIES:
     z=decide(pre,doc,pol);op=z['op'];idx=ms.index(z['chosen']);cost=0
     if op:
      b=op if op<7 else op-2;kind='RAW' if pol=='RAW' else 'RES';mode='single' if op<7 else 'diff' if pol=='DIFF' else 'common' if pol=='COMMON' else 'full';o=r['obs'][str(b)]
      k=category(o[kind.lower()],mode);idx=pick(z['beliefs'][str(op)]['after'][k]);cost=o['first_physical'] if op<7 else o['physical']
      close(z['beliefs'][str(op)],sums[b,kind,mode])
     chosen[pol]=(op,idx,cost);a=lv[pol];c=lc[pol]
     c['roots']+=1;c['buy']+=op!=0;c['one']+=op in (5,6);c['two']+=op in (7,8);c['physical']+=cost;c['changed']+=idx!=base;c['help']+=act[idx]>act[base];c['harm']+=act[idx]<act[base];c['switch']+=idx!=0;c['cross_target']+=op!=0 and idx!=base and idx not in (0,(op if op<7 else op-2)-4)
     a['gain']+=w*F(act[idx],4);a['root_net']+=w*(F(act[idx],4)-F(cost,500));a['incremental']+=w*(F(act[idx]-act[base],4)-F(cost,500))
     for i,rho in enumerate(('FREE','MA4')):
      a['gain_'+rho]+=w*F(r['ys'][i][idx]-r['ys'][i][0],2);a['whole_net_'+rho]+=w*(F(r['ys'][i][idx]-r['ys'][i][0],2)-F(r['nn'][i][idx]-r['nn'][i][0]+cost,500))
    for t,b in [('JOINT','J0'),('PAIR','SINGLE'),('PAIR','DIFF'),('PAIR','COMMON'),('PAIR','RAW'),('J0','O71')]:
     x0,x1,x2=chosen[t];y0,y1,y2=chosen[b];c=cmp[t+'-'+b];c['roots']+=1;c['different_op']+=x0!=y0;c['different_move']+=x1!=y1;c['better']+=act[x1]>act[y1];c['worse']+=act[x1]<act[y1];c['physical_delta']+=x2-y2;c['net_delta']+=w*(F(act[x1]-act[y1],4)-F(x2-y2,500))
   for k,v in met.items():close(dict(v),fit['groups'][key]['metrics'][k]['point']);assert dict(mc[k])==fit['groups'][key]['metrics'][k]['counts']
   for pol in POLICIES[1:]:
    close({k:float(v) for k,v in lv[pol].items()},fit['groups'][key]['local'][pol]['point']);assert dict(lc[pol])==fit['groups'][key]['local'][pol]['counts']
   groups[key]=dict(roots=len(rs),contrast_cov=joint['product']-joint['meanF']*joint['meanE'],local={p:dict(counts=dict(lc[p]),point={k:float(v) for k,v in lv[p].items()}) for p in POLICIES},contrasts={k:{a:float(v) if isinstance(v,F) else v for a,v in c.items()} for k,c in cmp.items()})
 fresh={family(j['opening']) for j in pl['jobs']};assert len(fresh)==60
 for l in pl['prior_locks']:
  f=ROOT/l['path'];assert sha(f)==l['sha256'];priorf={family(j['opening']) for j in read(f).get('jobs',[]) if isinstance(j.get('opening'),list) and len(j['opening'])==4 and all(type(x)==int and 0<=x<49 for x in j['opening'])};assert not priorf&fresh
 out=dict(counts=dict(ct),heads=heads,compression_checks=num,groups=groups,prior_locks=len(pl['prior_locks']),fresh_families=60,model_sha256=sha(D/'MODEL.json'))
 (T/'INDEPENDENT.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print({k:v for k,v in out.items() if k!='groups'},flush=True)
 for k in ('CAL:ALL','LOCALTEST:ALL'):print(k,groups[k],flush=True)
if __name__=='__main__':main()
