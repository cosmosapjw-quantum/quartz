"""Independent path/coordinate interval trace and empirical finite policy replay."""
from plan75 import D,T,P,SEEDS,EXTRA,NOVEL,TRANSFER,ALL,ARMS,DEV,sha,read,raw
import sys,json,gzip,math,multiprocessing as mp
from collections import Counter
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P));import audit74 as old
import audit72 as base72
a=old.a;core65=old.core65;core66=old.core66;ATOMS=old.ATOMS
U=[(0.,f/4,e/4) for f,e in ATOMS]
POLICIES=('C0','LEAF','LEAF2','FRONT','CUT','HARD','ADAPT','FRONT0')
def grp(d):
 def s(x):return (x>0)-(x<0)+1
 return 3*s(d[0])+s(d[1])
G=[grp(d) for d in ATOMS]
FULL=(1<<49)-1
# Coordinate enumeration rather than native proof/geometry source; same rules.
W=[]
for dr,dc in ((0,1),(1,0),(1,1),(1,-1)):
 for r in range(7):
  for c in range(7):
   cells=[(r+i*dr,c+i*dc) for i in range(4)]
   if all(0<=x<7 and 0<=y<7 for x,y in cells):W.append(sum(1<<(7*x+y) for x,y in cells))
assert len(W)==len(set(W))==88
@lru_cache(maxsize=32768)
def win(x):return any(x&m==m for m in W)
@lru_cache(maxsize=32768)
def immediate(x,y):
 w=0
 for l in W:
  if not (l&y) and (l&x).bit_count()==3:w|=l&~x
 return w
ORDER=sorted(range(49),key=lambda m:(abs(m//7-3)+abs(m%7-3),m))
def legal(x,y):return [m for m in ORDER if not (x|y)&(1<<m)]
def orient(h):
 x=sum(1<<m for m in h[::2]);y=sum(1<<m for m in h[1::2]);return (x,y) if len(h)%2==0 else (y,x)
def neg(z):return [-z[1],-z[0]]
def meet(x,y):
 z=[max(x[0],y[0]),min(x[1],y[1])];assert z[0]<=z[1];return z
def frontier(h,m):
 own,opp=orient(h);x=own|1<<m;y=opp
 trace=[];n=0
 def rec(c,b,d,path,phase):
  nonlocal n
  if n>=192:return [-1,1]
  n+=1
  if win(b):v=[-1,-1];kind='terminal'
  elif c|b==FULL:v=[0,0];kind='draw'
  elif immediate(c,b):v=[1,1];kind='immediate'
  else:
   q=immediate(b,c)
   if q.bit_count()>=2:v=[-1,-1];kind='double'
   elif not d:v=[-1,1];kind='unknown'
   elif q:
    v=neg(rec(b,c|q,d-1,path+[q.bit_length()-1],phase));kind='forced'
   else:
    moves=legal(c,b);children=[]
    for z in moves:
     if n==192 or any(u[0]==1 for u in children):break
     children.append(neg(rec(b,c|1<<z,d-1,path+[z],phase)))
    if len(children)<len(moves):children.append([-1,1])
    assert children
    v=[max(t[0] for t in children),max(t[1] for t in children)];kind='branch'
  trace.append([phase,path,d,kind,v]);return v
 if win(x):rows=[];b=[1,1]
 elif x|y==FULL:rows=[];b=[0,0]
 else:
  rows=[[r,*rec(x,y|1<<r,0,[r],0)] for r in legal(x,y)]
  for i,(r,l,u) in enumerate(rows):
   if l==u or n==192:continue
   rows[i]=[r,*meet([l,u],rec(x,y|1<<r,3,[r],1))]
  b=[min(z[1] for z in rows),min(z[2] for z in rows)]
 return dict(target=m,nodes=n,depth=3,budget=192,replies=rows,trace=trace,bound=b)
def moves(pre):return [pre['incumbent'],*dict(pre['targets']).values()]
def rich(pre):
 g=dict(pre['geometry'])
 return any(g[m][0] or g[m][2] or g[m][3] or g[m][5] or max(g[m][1],g[m][4])>=2 for m in moves(pre))
def path_bounds(h,r):
 t=r['typed75'];ss=r['allocation65']['steps'];assert len(t['paths'])==len(ss)
 pre=r['resident75']['prefix'];ms=moves(pre);bd={m:[l,u] for m,l,u in pre['bounds']}
 rootx,rooty=orient(h);player=1-2*(len(h)%2)
 # The root was expanded, and each preceding nonterminal leaf is expanded by its NN response.
 expanded={()};terminals={};tree={};last=1
 def get_bounds():
  def rec(path):
   if path in terminals:return terminals[path]
   if path not in expanded:return [-1,1]
   kids=tree.get(path,set());ch=[neg(rec(path+(m,))) for m in kids]
   # A nonterminal expanded node has all legal actions, but an unvisited child stays unknown.
   if len(kids)<49-len(h)-len(path):ch.append([-1,1])
   return [max(v[0] for v in ch),max(v[1] for v in ch)] if ch else [-1,1]
  return [[m,*meet(bd[m],neg(rec((m,))))] for m in ms]
 for i,(path,step) in enumerate(zip(t['paths'],ss)):
  assert path and path[0]==step[0] and len(set(path))==len(path)
  x,y=rootx,rooty;path0=()
  for m in path:
   assert path0 in expanded and path0 not in terminals and not (x|y)&(1<<m)
   tree.setdefault(path0,set()).add(m);x,y=y,x|1<<m;path0=path0+(m,)
  terminal=win(y) or x|y==FULL
  assert terminal==step[2]
  if terminal:
   v=-1 if win(y) else 0;assert step[1]==(-1)**len(path)*v;terminals[path0]=[v,v];assert path0 not in expanded
  else:
   assert path0 not in expanded and path0 not in terminals
   # Exact original absolute orientation of the evaluated leaf.
   side=player*(-1)**len(path);key=[x,y,side] if side==1 else [y,x,side]
   assert r['cache_receipt']['keys'][last]==key;expanded.add(path0);last+=1
  a.CT['typed_paths']+=1;a.CT['typed_terminal']+=terminal;a.CT['typed_path_edges']+=len(path)
  if i==3:
   before=get_bounds();assert before==t['before']
 after=get_bounds();op=r['resident75']['op']
 if op>=7:
  z=frontier(h,ms[(op-1)%3]);q=t['frontier'];assert z=={k:v for k,v in q.items() if k!='wall_ns'},(h,op)
  k=(op-1)%3;after[k]=[after[k][0],*after[k][1:]]
  after[k]=[ms[k],*meet(after[k][1:],q['bound'])]
  a.CT['frontier_probes']+=1;a.CT['frontier_nodes']+=z['nodes'];a.CT['frontier_replies']+=len(z['replies']);a.CT['frontier_resolved']+=sum(v[1]==v[2] for v in z['replies'])
  a.CT['frontier_contractions']+=after[k][1:]!=before[k][1:]
  a.CT['frontier_proven']+=after[k][1]==after[k][2]
 else:assert t['frontier'] is None
 assert after==t['after'] and last==r['nn']
 return before,after
def category(r):
 op=r['resident75']['op'];k=(op-1)%3;z=r['typed75'];b=z['before'][k][1:];t=z['after'][k][1:]
 if op<=6:
  q=r['allocation65']['steps'][-1]
  if q[2]:return int(q[1])+1
  return 3 if b!=t else 4
 if t[0]==t[1]:return t[0]+1
 if t!=b:return 3
 n=sum(l==u for _,l,u in z['frontier']['replies']);return 4 if n*2>=len(z['frontier']['replies']) else 5 if n>0 else 6
def means(p):return [math.fsum(w*v[i] for w,v in zip(p,U)) for i in range(3)]
def summary(p,L,b):
 cols=[[p[i]*row[z] for i,row in enumerate(L)] for z in range(len(L[0]))];q=[math.fsum(v) for v in cols];post=[[x/y for x in v] for v,y in zip(cols,q)]
 mu=means(p);after=[means(v) for v in post];mart=max(abs(math.fsum(w*x[i] for w,x in zip(q,after))-mu[i]) for i in range(3));assert mart<1e-12
 cov=[[math.fsum(w*(x[i]-mu[i])*(x[j]-mu[j]) for w,x in zip(q,after)) for j in range(3)] for i in range(3)]
 pi=base72.scalar_soft([v/.1 for v in mu])
 def F(x):return max(x)+.1*math.log(math.fsum(math.exp((v-max(x))/.1) for v in x))
 return dict(evsi=math.fsum(w*(max(x)-x[b]) for w,x in zip(q,after)),q=q,mean=mu,after=after,martingale=mart,mi=math.fsum(w*math.fsum(v*math.log(v/u) for v,u in zip(x,p)) for w,x in zip(q,post)),fish=.5*sum(((pi[i] if i==j else 0)-pi[i]*pi[j])/.1*cov[i][j] for i in range(3) for j in range(3)),smooth=math.fsum(w*F(x) for w,x in zip(q,after))-F(mu),cov=cov)
def table(doc,op,g):return doc['channels'][str(op)][str(int(g))]
def decide(pre,doc,pol):
 z=old.old.decide(pre,doc['O73'],'C0');z['policy']=pol
 if pol=='C0' or z['fallback']:return z
 ms=moves(pre);b=ms.index(z['chosen']);g=rich(pre);z['rich']=g
 if pol=='ADAPT':ops=list(range(1,10))
 elif pol=='FRONT0':ops=[7+max((i for i in range(3) if i!=b),key=lambda i:(z['mean'][i],i==0,-ms[i]))]
 else:ops=[(1 if pol=='LEAF' else 4 if pol=='LEAF2' else 7)+b]
 for op in ops:
  m=table(doc,op,g);L=[m['L'][k] for k in G];s=summary(z['prior'],L,b);z['beliefs'][str(op)]=s;z['net'][str(op)]=s['evsi']-m['cost']
 z['op']=max([0,*ops],key=lambda o:(z['net'].get(str(o),0.),-o)) if pol=='ADAPT' else ops[0]
 return z
def readout(pre,z,r,doc):
 op=z['op'];pol=z['policy']
 if not op:return z['chosen'],None
 ms=moves(pre);b=ms.index(z['chosen']);cat=category(r);p=z['prior'];L=table(doc,op,z['rich'])['L'];q=[p[i]*L[G[i]][cat] for i in range(61)];s=math.fsum(q);q=[v/s for v in q];u=means(q)
 i=max(range(3),key=lambda i:(u[i],i==0,-ms[i]))
 if pol=='CUT':q=p;u=means(p);i=b
 if pol=='HARD':
  bd=r['typed75']['after'];v=[i for i in range(3) if bd[i][1]>bd[b][2]]
  i=max(v,key=lambda i:(bd[i][1],z['mean'][i],-ms[i])) if v else b
 return ms[i],dict(category=cat,posterior=q,mean=u,minimax=r['typed75']['after'],target=ms[(op-1)%3])
def check_native(h,r):
 res=r.get('resident75')
 if res is None:
  core65.check_new(h,r,'MA4');assert 'allocation65' not in r;return None
 pre=res['prefix'];op=res['op'];s=r['allocation65'];bd=a.replay_proof(h,7,r['partial']);es=pre['edges'];p={m:v for m,n,w,v in es};N={m:0 for m in bd};W={m:0. for m in bd};safe=[m for m in bd if bd[m][1]>-1] or list(bd)
 assert pre['type']=='origin75_prefix' and pre['history']==h and pre['bounds']==r['partial']['bounds'] and pre['safe']==safe==s['safe'] and [m for m,n,w,v in es]==list(bd) and abs(math.fsum(p.values())-1)<1e-12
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
 assert {str(m):v for m,v in pre['geometry']}==base72.old.old.old.coordinate_counts(h,safe)
 assert op==0 or ok and 1<=op<=9
 ms=[inc,*ts.values()];schedule=[] if not op or op>=7 else [ms[(op-1)%3]]*(1 if op<=3 else 2)
 assert res['schedule']==schedule and len(steps)==r['cap']==r['visits']==4+len(schedule) and s['mode']==3
 for q,m in zip(steps[4:],schedule):step(q,m)
 for m,n,w,v in s['edges']:assert N[m]==n and abs(W[m]-w)<1e-12 and p[m]==v
 assert term==r['terminal_leaves'] and last==r['nn'] and 0<=r['actual_nn']-pre['physical']<=len(schedule)
 assert r['votes']==[[m,N[m]] for m in bd];lead=max(N,key=lambda m:(N[m],-m));fallback=a.v.changed(lead,r['votes'],bd,7)
 assert s['fallback']==fallback and r['original_move']==lead and r['replacement']==(fallback!=lead)
 assert r['move']==s['chosen']==readout() and r['prior_best']==max(p,key=lambda m:(p[m],-m))
 assert all(not N[m] for m in bd if m not in safe)
 a.vote(h,7,r,True,r['cap'],lead);a.cache_check(h,r)
 a.CT['resident75_roots']+=1;a.CT['op'+str(op)]+=1;a.CT['pair_ok']+=ok;a.CT['geometry_candidates72']+=len(safe);a.CT['extra_physical']+=r['actual_nn']-pre['physical']
 assert type(r['extra_cpu_ns']) is int and r['extra_cpu_ns']>=0
 path_bounds(h,r)
 return pre
def check_policy(r,pol,doc):
 pre=check_native(r['history'],r)
 if pre is None:assert 'gvoc75' not in r;return r['move']
 rec=r['gvoc75'];z=decide(pre,doc,pol);d=rec['decision']
 # Floating implementations of the I-projection share marginal accuracy, not necessarily bit identity.
 if 'projection' in z:
  assert z['projection']['status']==d['projection']['status']
  if z['projection']['status']=='OK':assert d['projection']['residual']<=1e-12
  old.close(z['projection']['slack'],d['projection']['slack'])
 old.close({k:v for k,v in z.items() if k!='projection'},{k:v for k,v in d.items() if k!='projection'})
 assert r['resident75']['op']==z['op'];m,obs=readout(pre,z,r,doc);old.close(obs,rec['observation']);assert m==rec['chosen']
 a.CT['policy_'+pol+'_roots']+=1;a.CT['policy_'+pol+'_buys']+=z['op']!=0;a.CT['policy_'+pol+'_switch']+=m!=z['chosen']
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
        else:assert 'evidence69' not in r and 'gvoc75' not in r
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
 gs=z['games'];ops=z['operations'];assert set(gs)==set(DEV) and set(ops)=={str(i) for i in range(1,10)}
 ms=[j['incumbent'],j['targets']['5'],j['targets']['6']];ac={};first=None
 for rho,g0 in gs.items():
  assert set(g0)=={str(m) for m in ms}
  for m,g in g0.items():
   assert g['policy']=='MA4' and g['regime']==rho and g['force']==int(m)
   ac[rho,m]=check_game(g,j['history'],j['color'],'MA4',rho,force=int(m));r=g['rows'][0]
   assert r['allocation65']==j['snapshot'] and r['partial']['bounds']==j['bounds'] and r['actual_nn']==j['root_nn']
   if first is None:first=r
   else:assert core66.sem({k:v for k,v in r.items() if k!='played'})==core66.sem({k:v for k,v in first.items() if k!='played'})
 ys=[[gs[rho][str(m)]['score2'] for m in ms] for rho in DEV];d=[sum(y[i]-y[0] for y in ys) for i in (1,2)];assert tuple(d) in ATOMS
 nn=[[ac[rho,str(m)]['Qnn'] for m in ms] for rho in DEV];cpu=[[ac[rho,str(m)]['Qcpu'] for m in ms] for rho in DEV]
 obs={};prefix=None
 for k,r in ops.items():
  op=int(k);p=check_native(j['history'],r)
  assert p['pair_ok'] and p['incumbent']==j['incumbent'] and p['edges']==j['snapshot']['edges'] and p['bounds']==j['bounds'] and r['allocation65']['steps'][:4]==j['snapshot']['steps'] and p['physical']==j['root_nn']
  if prefix is None:prefix=p
  else:assert p==prefix
  f=r['typed75']['frontier'];obs[k]=dict(category=category(r),physical=r['actual_nn']-p['physical'],cpu=r['extra_cpu_ns'],before=r['typed75']['before'],after=r['typed75']['after'],terminal=[v[2] for v in r['allocation65']['steps'][4:]],nodes=f['nodes'] if f else 0,replies=len(f['replies']) if f else 0,resolved=sum(v[1]==v[2] for v in f['replies']) if f else 0)
 for i in range(1,4):
  a1,b=ops[str(i)],ops[str(i+3)];assert a1['allocation65']['steps']==b['allocation65']['steps'][:5] and a1['typed75']['paths']==b['typed75']['paths'][:5]
  a.CT['single_double_parity']+=1
 assert rich(prefix)==j['rich']
 return ac,dict(id=j['id'],domain=j['domain'],split=j['split'],family=j['family_id'],rich=j['rich'],x=base72.vec(prefix),d=d,ys=ys,nn=nn,cpu=cpu,moves=ms,obs=obs,Bcpu=sum(c['Bcpu'] for c in ac.values()),Bnn=sum(c['Bnn'] for c in ac.values()))
def shard(arg):
    mode,meta=arg;a.CT.clear();a.EX.clear();f=T/meta['file'];assert sha(f)==meta['sha256'];pl=read(D/'PLAN.json');ct=Counter();rows=[];model=read(D/'MODEL.json') if mode!='DEV' else None
    def count(c):
        ct['games']+=1;ct['moves']+=c['moves'];ct['physical']+=c['Qnn']+c['Bnn'];ct['logical']+=c['Qlogical']+c['Blogical']
    for z in raw(f):
        if mode=='DEV':
            j=z['job'];assert j==pl['roots'][j['id']];ac,x=check_dev(j,z)
            for c in ac.values():count(c)
            for r in z['operations'].values():ct['requests']+=1;ct['diagnostic_physical']+=r['actual_nn'];ct['diagnostic_logical']+=r['nn'];ct['extra_physical']+=r['actual_nn']-r['resident75']['prefix']['physical']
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
    lock=read(T/(mode+'_LOCK.json'));assert lock['plan']==sha(D/'PLAN.json') and lock['source']==sha(D/'games75.py') and lock['eval_source']==sha(D/'eval75.py') and lock['gvoc_source']==sha(D/'typed75.py') and lock['binary']==sha(T/'mcts_demo')
    assert lock['model']==(None if mode=='DEV' else sha(D/'MODEL.json'))
    pl=read(D/'PLAN.json');rr=[];ct=Counter();ex=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        for r,c,xx in pool.map(shard,[(mode,m) for m in lock['files']]):rr+=r;ct.update(c);ex+=xx
    if mode=='DEV':assert sorted(r['id'] for r in rr)==list(range(487))
    else:
        seeds={'MAIN':SEEDS,'ARCHIVE':EXTRA,'NOVEL':NOVEL,'TRANSFER':TRANSFER}[mode]
        assert {(r['id'],r['seed'],r['color']) for r in rr}=={(j['id'],s,c) for j in pl['jobs'] if j['panel']==mode for s in seeds for c in (-1,1)}
        assert len(rr)==(336 if mode=='MAIN' else 72)
    assert ct['cache_physical']==lock['counts']['physical']+lock['counts'].get('diagnostic_physical',0) and ct['cache_logical']==lock['counts']['logical']+lock['counts'].get('diagnostic_logical',0)
    out=dict(rows=rr,proof=dict(ct),exact=ex,lock_sha256=sha(T/(mode+'_LOCK.json')),counts=lock['counts'])
    with gzip.open(T/(mode+'_AUDIT.json.gz'),'wt',compresslevel=6) as f:json.dump(out,f,allow_nan=False,separators=(',',':'))
    print(mode,'AUDIT',len(rr),dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
