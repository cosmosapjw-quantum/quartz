"""Independent replay of native schedules and scalar categorical readout."""
from plan72 import D,T,P,SEEDS,EXTRA,NOVEL,TRANSFER,ALL,ARMS,DEV,sha,read,raw
from collections import Counter
import sys,json,gzip,math,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P));import audit71 as old
a=old.a;core65=old.core65;core66=old.core66
POLICIES=('O71','J0','SINGLE','PAIR','DIFF','COMMON','RAW','JOINT')
ATOMS=[(f,e) for f in range(-4,5) for e in range(-4,5) if -4<=f-e<=4]
def vec(pre):
 return old.features(pre,5)+old.features(pre,6)
def predictions(pre,op):
 es={m:(n,w,p) for m,n,w,p in pre['edges']};bd={m:(l,u) for m,l,u in pre['bounds']};aa=pre['incumbent'];bb=dict(pre['targets'])[op]
 def q(m):
  n,w,p=es[m];l,u=bd[m];return min(u,max(l,w/n)) if n else None
 x,y=q(aa),q(bb);assert x is not None;return [x if y is None else y,x]
def obs_bins(v,q,kind):
 y=[(a-b)/2 for a,b in zip(v,q)] if kind=='RES' else v
 return [int(x>=-1/3)+int(x>1/3) for x in y]
def category(z,kind):
 b,a=z
 return b if kind=='single' else b-a+2 if kind=='diff' else b+a if kind=='common' else b*3+a
def scalar_soft(z):
 u=[math.exp(x-max(z)) for x in z];s=math.fsum(u);return [x/s for x in u]
def prior(md,x):
 return scalar_soft([(b+math.fsum(w*y for w,y in zip(row,x)))/md['temperature'] for b,row in zip(md['offset'],md['coef'])])
def channel(md,x,op,kind):
 m=md['channels'][kind][str(op)];y=[1.]+[a-b for a,b in zip(x,m['center'])]
 # Factor linear map before forming latent tensor, same function but independent implementation.
 size=len(y);coef=[[math.fsum(w*v for w,v in zip(row[i*size:(i+1)*size],y)) for i in range(4)] for row in m['coef']]
 return [scalar_soft([b+v[0]+v[1]*f/4+v[2]*e/4+v[3]*int(f==e==0) for b,v in zip(m['offset'],coef)]) for f,e in ATOMS]
def compress(L,kind):
 n={'single':3,'diff':5,'common':5,'full':9}[kind]
 return [[math.fsum(row[i] for i in range(9) if category(divmod(i,3),kind)==j) for j in range(n)] for row in L]
def means(p):
 return [0.,math.fsum(w*f/4 for w,(f,e) in zip(p,ATOMS)),math.fsum(w*e/4 for w,(f,e) in zip(p,ATOMS))]
def summary(p,L):
 j=[[w*row[k] for w,row in zip(p,L)] for k in range(len(L[0]))];q=list(map(math.fsum,j));post=[[x/t for x in z] for z,t in zip(j,q)];m=means(p);after=list(map(means,post))
 assert max(abs(math.fsum(t*v[i] for t,v in zip(q,after))-m[i]) for i in range(3))<1e-12
 cov=[[math.fsum(t*(u[i]-m[i])*(u[k]-m[k]) for t,u in zip(q,after)) for k in range(3)] for i in range(3)];pi=scalar_soft([v/.1 for v in m])
 fish=.5*sum(((pi[i] if i==k else 0)-pi[i]*pi[k])/.1*cov[i][k] for i in range(3) for k in range(3))
 def F(u):return max(u)+.1*math.log(math.fsum(math.exp((x-max(u))/.1) for x in u))
 ev=math.fsum(w*max(v) for w,v in zip(q,after))-max(m);assert ev>=-1e-12
 mi=math.fsum(w*sum(v*math.log(v/t) for v,t in zip(r,p)) for w,r in zip(q,post))
 return dict(mean=m,after=after,q=q,evsi=max(0,ev),fish=fish,smooth=math.fsum(w*F(v) for w,v in zip(q,after))-F(m),mi=mi,cov=cov)
def decide(pre,doc,pol):
 if pol=='O71' or not pre['pair_ok']:
  z=old.decide(pre,doc['O71'],'NOBUY')
  return dict(policy=pol,op=0,chosen=z['nobuy'],fallback=True)
 md=doc['joint'];x=vec(pre);p=prior(md,x);ms=[pre['incumbent'],dict(pre['targets'])[5],dict(pre['targets'])[6]];mu=means(p)
 def pick(u):return max(range(3),key=lambda i:(u[i],i==0,-ms[i]))
 out=dict(policy=pol,op=0,chosen=ms[pick(mu)],fallback=False,mean=mu,beliefs={},net={})
 if pol=='J0':return out
 ops=(5,6) if pol=='SINGLE' else (5,6,7,8) if pol=='JOINT' else (7,8);L={}
 for op in ops:
  b=op if op<7 else op-2
  if b not in L:L[b]=channel(md,x,b,'RAW' if pol=='RAW' else 'RES')
  k='single' if op<7 else 'diff' if pol=='DIFF' else 'common' if pol=='COMMON' else 'full'
  s=summary(p,compress(L[b],k));out['beliefs'][str(op)]=s;out['net'][str(op)]=s['evsi']-(1 if op<7 else 2)/500
 out['op']=max([0,*ops],key=lambda op:(out['net'].get(str(op),0),-op))
 return out
def check_native(h,r):
 res=r.get('resident72')
 if res is None:
  core65.check_new(h,r,'MA4');assert 'allocation65' not in r;return None
 pre=res['prefix'];op=res['op'];s=r['allocation65'];bd=a.replay_proof(h,7,r['partial']);es=pre['edges'];p={m:v for m,n,w,v in es};N={m:0 for m in bd};W={m:0. for m in bd};safe=[m for m in bd if bd[m][1]>-1] or list(bd)
 assert pre['type']=='origin72_prefix' and pre['history']==h and pre['bounds']==r['partial']['bounds'] and pre['safe']==safe==s['safe'] and [m for m,n,w,v in es]==list(bd) and abs(math.fsum(p.values())-1)<1e-12
 steps=s['steps'];k=r['cache_receipt'];hits=set(k['hit_indices']);keys=k['keys'];last=1;term=0;ba,bb,_=a.v.replay(h,7);player=1-2*(len(h)%2)
 def value(m):
  l,u=bd[m];return float(l) if l==u else max(l,min(u,W[m]/N[m])) if N[m] else None
 def key(m):return (value(m),N[m],p[m],-m)
 def readout():
  vs=[m for m in safe if value(m) is not None]
  return max(vs,key=key) if vs else max(safe,key=lambda m:(N[m],-m))
 def step(q,expected):
  nonlocal last,term
  m,v,t,nn,phys=q;assert m==expected and -1<=v<=1 and type(t) is bool
  assert nn==last+int(not t) and phys==nn-sum(x<nn for x in hits)
  if t:term+=1;assert v in (-1,0,1)
  else:
   x,y,turn=keys[last];assert (x if player==1 else y)&(1<<m) and x&ba==ba and y&bb==bb
  N[m]+=1;W[m]+=v;last=nn
 for i,q in enumerate(steps[:4]):
  m=max(safe,key=lambda m:((W[m]/N[m] if N[m] else 0.)+2*p[m]*math.sqrt(max(i,1))/(1+N[m]),-m));step(q,m)
 for m,n,w,v in es:assert N[m]==n and abs(W[m]-w)<1e-12
 inc=readout();assert inc==pre['incumbent'] and pre['logical']==last and pre['physical']==last-sum(x<last for x in hits)
 elig=[m for m in safe if bd[m][0]!=bd[m][1]];f=[m for m in elig if N[m] and m!=inc];e=[m for m in elig if not N[m] and m!=inc];ts={}
 if f:ts[5]=max(f,key=key)
 if e:ts[6]=max(e,key=lambda m:(p[m],-m))
 ok=len(ts)==2 and inc in elig and N[inc]>0
 assert dict(pre['targets'])==ts and pre['pair_ok']==ok
 assert {str(m):v for m,v in pre['geometry']}==old.old.old.coordinate_counts(h,safe)
 assert op==0 or ok and op in (5,6,7,8)
 schedule=[] if not op else [ts[op]] if op<7 else [ts[op-2],inc]
 assert res['schedule']==schedule and len(steps)==r['cap']==r['visits']==4+len(schedule) and s['mode']==(op or 3)
 for q,m in zip(steps[4:],schedule):step(q,m)
 for m,n,w,v in s['edges']:assert N[m]==n and abs(W[m]-w)<1e-12 and p[m]==v
 assert term==r['terminal_leaves'] and last==r['nn'] and 0<=r['actual_nn']-pre['physical']<=len(schedule)
 assert r['votes']==[[m,N[m]] for m in bd];lead=max(N,key=lambda m:(N[m],-m));fallback=a.v.changed(lead,r['votes'],bd,7)
 assert s['fallback']==fallback and r['original_move']==lead and r['replacement']==(fallback!=lead)
 assert r['move']==s['chosen']==readout() and r['prior_best']==max(p,key=lambda m:(p[m],-m))
 assert all(not N[m] for m in bd if m not in safe)
 a.vote(h,7,r,True,r['cap'],lead);a.cache_check(h,r)
 a.CT['resident72_roots']+=1;a.CT['op'+str(op)]+=1;a.CT['pair_ok']+=ok;a.CT['geometry_candidates72']+=len(safe);a.CT['extra_physical']+=r['actual_nn']-pre['physical']
 return pre
def check_policy(r,pol,doc):
 p=check_native(r['history'],r)
 if p is None:assert 'gvoc72' not in r;return r['move']
 z=r['gvoc72'];d=decide(p,doc,pol)
 old.close(d,z['decision']);op=d['op'];assert r['resident72']['op']==op
 obs=None;m=d['chosen']
 if op:
  b=op if op<7 else op-2;v=[s[1] for s in r['allocation65']['steps'][4:]];zz=obs_bins(v,predictions(p,b),'RAW' if pol=='RAW' else 'RES')
  obs=zz[0] if op<7 else category(zz,'diff' if pol=='DIFF' else 'common' if pol=='COMMON' else 'full')
  ms=[p['incumbent'],dict(p['targets'])[5],dict(p['targets'])[6]];u=d['beliefs'][str(op)]['after'][obs];m=ms[max(range(3),key=lambda i:(u[i],i==0,-ms[i]))]
 assert z['observation']==obs and z['chosen']==m
 a.CT['policy_'+pol+'_roots']+=1;a.CT['policy_'+pol+'_buys']+=op!=0;a.CT['policy_'+pol+'_switch']+=m!=p['incumbent']
 return m
def check_game(g,start,color,policy,regime=None,model=None,force=None):
    h=list(start);ct=Counter()
    for i,r in enumerate(g['rows']):
        side=1-2*(len(h)%2);q=side==color;aa,bb=a.v.orient(h,7);bd,g0=a.v.base(aa,bb,7)
        assert r['history']==h and r['move'] in bd and r['played'] in bd and r['ply']==len(h) and r['player']==side and r['arm']==('Q' if q else 'B') and r['lock']==q
        actual=regime if regime is not None and i else policy;pol='MA4' if actual=='G68' else actual
        if q:
            if pol in POLICIES:pass
            elif pol=='MA4':core65.check_new(h,r,'MA4')
            else:
                # Reuse older independent H4/FREE per-root logic from audit64.
                z=r['partial'];assert bool(z)==(g0 is None);cap=20
                if z:
                    bds=a.replay_proof(h,7,z)
                    if z['cert'] is not None:
                        assert r['kind']=='PARTIAL47' and r['move']==z['cert'];a.vote(h,7,r,True,cap)
                    else:
                        rr=r
                        if pol=='FREE':
                            e=r['early'];assert e['op']==8 and ('select63' in r)==e['reached']
                            if e['reached']:rr=core65.old.check_select(h,r,bds,'FREE')
                            rr=dict(rr,early=dict(rr['early'],op=1))
                        a.inspect_early(h,rr,bds,dict(horizon=4),'STOP')
                        a.vote(h,7,rr,True,rr['cap'],rr['original_move'])
                        assert rr['move']==a.v.changed(rr['original_move'],rr['votes'],bds,7)
                else:a.vote(h,7,r,True,cap)
                a.cache_check(h,r)
        else:
            assert not r['partial'] and 'allocation65' not in r;a.vote(h,7,r,False,32);a.cache_check(h,r)
        played=r['move']
        if q and actual in POLICIES:played=check_policy(r,actual,model)
        else:assert 'evidence69' not in r and 'gvoc72' not in r
        if i==0 and force is not None:assert q and force in r['allocation65']['safe'];played=force
        assert r['played']==played
        tag='Q' if q else 'B'
        for k,f in [('nn','actual_nn'),('logical','nn'),('cpu','cpu_ns'),('wall','wall_ns')]:
            assert type(r[f]) is int and r[f]>=0;ct[tag+k]+=r[f]
        ct[tag+'moves']+=1;ct['moves']+=1;h.append(r['played'])
    aa,bb,w=a.v.replay(h,7);assert h==g['history'] and (w or aa|bb==a.v.G[7][1]) and w==g['winner'] and g['score2']==1+color*w
    assert g['actual_nn']==ct['Qnn']+ct['Bnn'] and g['nn']==ct['Qlogical']+ct['Blogical'] and g['targets']==g['switches']==0
    ct.update(games=1,score2=g['score2'],wins=int(g['score2']==2),draws=int(g['score2']==1),losses=int(g['score2']==0),targets=0,switches=0);return dict(ct)

def check_dev(j,z):
 gs=z['games'];assert set(gs)==set(DEV);ops=z['operations'];assert set(ops)=={'7','8'}
 ac={};first=None
 for reg,v in gs.items():
  assert set(v)=={str(m) for m in j['force_order']}
  for m,g in v.items():
   assert g['policy']=='MA4' and g['regime']==reg and g['force']==int(m)
   ac[reg,m]=check_game(g,j['history'],j['color'],'MA4',reg,force=int(m))
   r=g['rows'][0];assert r['allocation65']==j['snapshot'] and r['partial']['bounds']==j['bounds'] and r['actual_nn']==j['root_nn'] and r['move']==j['incumbent']
   if first is None:first=r
   else:assert core66.sem({k:v for k,v in r.items() if k!='played'})==core66.sem({k:v for k,v in first.items() if k!='played'})
 ms=[j['incumbent'],j['targets']['5'],j['targets']['6']];ys=[[gs[reg][str(m)]['score2'] for m in ms] for reg in DEV];d=[sum(y[i]-y[0] for y in ys) for i in (1,2)]
 assert tuple(d) in ATOMS
 nn=[[ac[reg,str(m)]['Qnn'] for m in ms] for reg in DEV];out={};prefix=None
 for op,r in ops.items():
  p=check_native(j['history'],r);assert p['pair_ok'] and r['resident72']['op']==int(op) and p['incumbent']==j['incumbent'] and p['edges']==j['snapshot']['edges'] and p['bounds']==j['bounds'] and r['allocation65']['steps'][:4]==j['snapshot']['steps'] and p['physical']==j['root_nn']
  if prefix is None:prefix=p
  else:assert p==prefix
  b=int(op)-2;v=[t[1] for t in r['allocation65']['steps'][4:]];q=predictions(p,b)
  out[str(b)]=dict(raw=obs_bins(v,q,'RAW'),res=obs_bins(v,q,'RES'),v=v,pred=q,physical=r['actual_nn']-p['physical'],first_physical=r['allocation65']['steps'][4][4]-p['physical'])
 return ac,dict(id=j['id'],domain=j['domain'],split=j['split'],family=j['family_id'],x=vec(prefix),d=d,ys=ys,nn=nn,moves=ms,obs=out)
def shard(arg):
    mode,meta=arg;a.CT.clear();a.EX.clear();f=T/meta['file'];assert sha(f)==meta['sha256'];pl=read(D/'PLAN.json');ct=Counter();rows=[];model=read(D/'MODEL.json') if mode!='DEV' else None
    def count(c):
        ct['games']+=1;ct['moves']+=c['moves'];ct['physical']+=c['Qnn']+c['Bnn'];ct['logical']+=c['Qlogical']+c['Blogical']
    for z in raw(f):
        if mode=='DEV':
            j=z['job'];assert j==pl['roots'][j['id']];ac,x=check_dev(j,z)
            for c in ac.values():count(c)
            for r in z['operations'].values():ct['requests']+=1;ct['diagnostic_physical']+=r['actual_nn'];ct['diagnostic_logical']+=r['nn'];ct['extra_physical']+=r['actual_nn']-r['resident72']['prefix']['physical']
            ct['roots']+=1;rows.append(x)
        else:
            g=z['FREE'];j=pl['jobs'][g['job']['id']];seed=g['seed'];color=g['color'];ac={};assert j['panel']==mode
            for arm in ARMS:
                g=z[arm];assert g['job']==j and g['seed']==seed and g['color']==color and g['policy']==arm and g['regime'] is None and g['force'] is None
                c=check_game(g,j['opening'],color,arm,model=model);ac[arm]=c;count(c)
            ct['episodes']+=1;rows.append(dict(id=j['id'],seed=seed,color=color,geometry=j['geometry'],arms=ac,pairs={arm:dict(delta2=z[arm]['score2']-z['FREE']['score2'],diverged=z[arm]['history']!=z['FREE']['history']) for arm in ARMS if arm!='FREE'}))
    assert dict(ct)==meta['counts'],(ct,meta['counts'])
    return rows,dict(a.CT),[(list(k),v) for k,v in a.EX.items()]
def main(mode):
    lock=read(T/(mode+'_LOCK.json'));assert lock['plan']==sha(D/'PLAN.json') and lock['source']==sha(D/'games72.py') and lock['eval_source']==sha(D/'eval72.py') and lock['gvoc_source']==sha(D/'joint72.py') and lock['binary']==sha(T/'mcts_demo')
    assert lock['model']==(None if mode=='DEV' else sha(D/'MODEL.json'))
    pl=read(D/'PLAN.json');rr=[];ct=Counter();ex=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        for r,c,xx in pool.map(shard,[(mode,m) for m in lock['files']]):rr+=r;ct.update(c);ex+=xx
    if mode=='DEV':assert sorted(r['id'] for r in rr)==list(range(804))
    else:
        seeds={'MAIN':SEEDS,'ARCHIVE':EXTRA,'NOVEL':NOVEL,'TRANSFER':TRANSFER}[mode]
        assert {(r['id'],r['seed'],r['color']) for r in rr}=={(j['id'],s,c) for j in pl['jobs'] if j['panel']==mode for s in seeds for c in (-1,1)}
        assert len(rr)==(336 if mode=='MAIN' else 72)
    assert ct['cache_physical']==lock['counts']['physical']+lock['counts'].get('diagnostic_physical',0) and ct['cache_logical']==lock['counts']['logical']+lock['counts'].get('diagnostic_logical',0)
    out=dict(rows=rr,proof=dict(ct),exact=ex,lock_sha256=sha(T/(mode+'_LOCK.json')),counts=lock['counts'])
    with gzip.open(T/(mode+'_AUDIT.json.gz'),'wt',compresslevel=6) as f:json.dump(out,f,allow_nan=False,separators=(',',':'))
    print(mode,'AUDIT',len(rr),dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
