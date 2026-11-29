"""Independent scalar replay of resident program, legal paths, proof and whole-game receipts."""
from plan76 import D,P,T,ROOT,PANELS,sha,read,raw,family
import sys,math,json,gzip,multiprocessing as mp,collections as C
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P));import audit75 as old
a=old.a;core65=old.core65
F=('GAP','SUSC','JSD','GEOM','PREC','LATE')
def close(x,y):
 if isinstance(x,dict):
  assert set(x)==set(y),(set(x),set(y))
  for k,v in x.items():close(v,y[k])
 elif isinstance(x,(list,tuple)):
  assert len(x)==len(y)
  for v,w in zip(x,y):close(v,w)
 elif x is None or isinstance(x,(str,bool)):assert x==y,(x,y)
 else:assert abs(x-y)<=1e-10*max(1.,abs(x),abs(y)),(x,y)
def scalar_soft(x):
 m=max(x);v=[math.exp(z-m) for z in x];s=math.fsum(v);return [z/s for z in v]
def features(pre,z):
 ss=set(pre['safe']);es=[r for r in pre['edges'] if r[0] in ss];bd={m:(l,u) for m,l,u in pre['bounds']}
 qs=sorted((max(bd[m][0],min(bd[m][1],w/n)) for m,n,w,p in es if n),reverse=True)
 gap=1-(qs[0]-qs[1])/2 if len(qs)>1 else 1.
 v=z['mean'] if not z['fallback'] else qs or [0.]
 pi=scalar_soft([x/.1 for x in v]);susc=(1-math.fsum(x*x for x in pi))/(1-1/len(pi)) if len(pi)>1 else 1.
 pp=[x[3] for x in es];ps=math.fsum(pp);pp=[x/ps for x in pp] if ps else [1/len(pp)]*len(pp)
 nn=[x[1]/sum(z[1] for z in es) for x in es];js=math.fsum(x*math.log(2*x/(x+y)) for x,y in zip(pp,nn) if x)+math.fsum(y*math.log(2*y/(x+y)) for x,y in zip(pp,nn) if y);js/=2*math.log(2)
 ms=[pre['incumbent'],*dict(pre['targets']).values()];g=dict(pre['geometry']);geom=max(sum(g[m][:6]) for m in ms);geom/=1+geom
 if not z['fallback']:
  p=z['prior'];U=old.U;mu=[math.fsum(w*v[i] for w,v in zip(p,U)) for i in range(3)]
  prec=max(math.fsum(w*(v[i]-mu[i])**2 for w,v in zip(p,U)) for i in range(3))
 else:prec=math.fsum(1/(1+r[1]) for r in es)/len(es)
 return {k:min(1,max(0,v)) for k,v in zip(F,[gap,susc,js,geom,prec,len(pre['history'])/49])}
def check_native(h,r,cfg,doc,ref,lam):
 res=r.get('resident76')
 if res is None:
  core65.check_new(h,r,'MA4');assert 'allocation65' not in r and 'budget76' not in r
  return r['move'],lam
 pre=res['prefix'];s=r['allocation65'];rec=r['budget76'];dec=rec['decision'];c=res['choice'];g=cfg['genes'];assert c=={k:dec[k] for k in ('visits','genes','anchor')} and g==c['genes']
 bd=a.replay_proof(h,7,r['partial']);es=pre['edges'];P={m:p for m,n,w,p in es};N={m:0 for m in bd};W={m:0. for m in bd};safe=[m for m in bd if bd[m][1]>-1] or list(bd)
 assert pre['type']=='origin76_prefix' and pre['history']==h and pre['bounds']==r['partial']['bounds'] and pre['safe']==safe==s['safe'] and list(P)==list(bd)
 assert abs(math.fsum(P.values())-1)<1e-12
 def q(m):return W[m]/N[m] if N[m] else 0.
 def value(m):
  l,u=bd[m];return float(l) if l==u else max(l,min(u,q(m))) if N[m] else None
 def key(m):return value(m),N[m],P[m],-m
 def ro():
  vs=[m for m in safe if value(m) is not None]
  return max(vs,key=key) if vs else max(safe,key=lambda m:(N[m],-m))
 def target(op,anchor):
  elig=[m for m in safe if bd[m][0]!=bd[m][1]]
  if op==6:
   x=[m for m in elig if not N[m]]
   return max(x,key=lambda m:(P[m],-m)) if x else None
  x=[m for m in elig if N[m] and m!=anchor]
  return max(x,key=key) if x else anchor if anchor in elig and N[anchor] else None
 steps=s['steps'];paths=res['paths'];k=r['cache_receipt'];hits=set(k['hit_indices']);keys=k['keys'];last=1;term=0;ba,bb,_=a.v.replay(h,7);player=1-2*(len(h)%2);expanded={()};terminals=set()
 assert len(steps)==len(paths)==r['cap']==r['visits']==c['visits'] and s['mode']==3
 def step(i,expected):
  nonlocal last,term
  m,v,t,nn,phys=steps[i];assert m==expected and -1<=v<=1 and type(t) is bool and nn==last+int(not t) and phys==nn-sum(x<nn for x in hits)
  path=paths[i];assert path and path[0]==m and len(path)==len(set(path))
  x,y=old.orient(h);path0=()
  for move in path:
   assert path0 in expanded and path0 not in terminals and not ((x|y)&(1<<move))
   x,y=y,x|1<<move;path0=path0+(move,)
  terminal=old.win(y) or x|y==old.FULL;assert terminal==t
  if t:
   val=-1 if old.win(y) else 0
   assert v==(-1)**len(path)*val and path0 not in expanded;terminals.add(path0);term+=1
  else:
   side=player*(-1)**len(path);key0=[x,y,side] if side==1 else [y,x,side]
   assert keys[last]==key0 and path0 not in expanded and path0 not in terminals;expanded.add(path0)
  N[m]+=1;W[m]+=v;last=nn;a.CT['path_steps76']+=1;a.CT['path_edges76']+=len(path);a.CT['terminal76']+=terminal
 for i in range(4):
  m=max(safe,key=lambda m:(q(m)+2*P[m]*math.sqrt(max(i,1))/(1+N[m]),-m));step(i,m)
 for m,n,w,v in es:assert N[m]==n and abs(W[m]-w)<1e-12
 inc=ro();assert inc==pre['incumbent'] and pre['logical']==last and pre['physical']==last-sum(x<last for x in hits)
 ts={o:m for o in (5,6) if (m:=target(o,inc)) is not None and m!=inc}
 assert dict(pre['targets'])==ts and pre['pair_ok']==(len(ts)==2 and N[inc]>0 and bd[inc][0]!=bd[inc][1])
 assert {str(m):v for m,v in pre['geometry']}==old.base72.old.old.old.coordinate_counts(h,safe)
 # Frozen empirical choice is independently replayed.
 z=old.old.old.decide(pre,doc,'C0');assert z['chosen']==c['anchor'] and z['fallback']==dec['fallback']
 f=features(pre,z);close(f,dec['features']);close(z.get('projection',{}).get('slack'),(dec['projection'] or {}).get('slack'))
 # Exact rank calculation on recorded fp64 features, independent of binary search implementation.
 rr={k:sum(1. if v<dec['features'][k] else .5 if v==dec['features'][k] else 0. for v in ref[k])/len(ref[k]) for k in F};close(rr,dec['ranks'])
 kk=[k for k in g if k in F] or ['GAP'];dif=math.fsum(rr[k] for k in kk)/len(kk);close(dif,dec['difficulty']);close(lam,dec['price'])
 cap=max(4,min(16,round(cfg['target']+8*(dec['difficulty']-lam)))) if cfg['adaptive'] else cfg['target'];assert cap==c['visits']
 pq={m:q(m) for m in N};pn=N.copy();anchor=c['anchor'];f0=None;resolved=None
 if cap>4 and pre['pair_ok'] and 'FRONT' in g:
  m=target(5,anchor);m=anchor if m is None else m;v=dict(pre['geometry'])[m]
  if v[0] or v[2] or v[3] or v[5] or v[1]>=2 or v[4]>=2:
   f0=old.frontier(h,m)
   if f0['bound'][0]==f0['bound'][1]:resolved=m
 assert f0==({k:v for k,v in res['frontier'].items() if k!='wall_ns'} if res['frontier'] else None) and resolved==res['resolved']
 if f0:a.CT['frontier76']+=1;a.CT['frontier_nodes76']+=f0['nodes'];a.CT['frontier_singleton76']+=resolved is not None
 def selection(i):
  if i==4:
   for v in g:
    if v not in ('NOVEL','FOCUS'):continue
    t=target(6 if v=='NOVEL' else 5,anchor)
    if t is not None and t!=anchor:return t
  Q={m:q(m) for m in N};p=P.copy();ss=max(1,sum(N.values()))
  for v in g:
   if v=='CLIP':
    for m in N:
     if N[m]:Q[m]=max(bd[m][0],min(bd[m][1],Q[m]))
   elif v=='SHRINK':
    for m in N:Q[m]*=N[m]/(N[m]+2)
   elif v=='PRIOR':
    for m in N:p[m]=.5*(p[m]+N[m]/ss)
  pp=dict(zip(safe,scalar_soft([Q[m]/.3 for m in safe]))) if 'FISH' in g else {}
  def score(m):
   x=Q[m]+2*p[m]*(.5 if m==resolved else 1.)*math.sqrt(ss)/(1+N[m])
   if pp:x+=.6*math.sqrt(max(0.,pp[m]*(1-pp[m])/(1+N[m])))
   if 'RESID' in g and N[m] and pn[m]:x+=.35*abs(q(m)-pq[m])/(1+N[m])
   return x,-m
  return max(safe,key=score)
 for i in range(4,cap):step(i,selection(i))
 for m,n,w,v in s['edges']:assert N[m]==n and abs(W[m]-w)<1e-12 and P[m]==v
 assert term==r['terminal_leaves'] and last==r['nn'] and 0<=r['actual_nn']-pre['physical']<=cap-4
 assert r['votes']==[[m,N[m]] for m in bd];lead=max(N,key=lambda m:(N[m],-m));fallback=a.v.changed(lead,r['votes'],bd,7)
 assert s['fallback']==fallback and r['original_move']==lead and r['replacement']==(fallback!=lead)
 assert r['move']==s['chosen']==ro() and r['prior_best']==max(P,key=lambda m:(P[m],-m))
 assert all(not N[m] for m in bd if m not in safe)
 a.vote(h,7,r,True,r['cap'],lead);a.cache_check(h,r)
 if cap==4:m=anchor
 else:
  m=r['move']
  def clipped(m):l,u=bd[m];return max(l,min(u,q(m)))
  for op in g:
   if op=='VOTE':m=fallback
   if op=='RETAIN' and clipped(m)-clipped(anchor)<=.1:m=anchor
 assert m==rec['chosen'] and m in safe
 new=max(0.,min(1.,lam+.2*(cap-cfg['target'])/cfg['target'])) if cfg['adaptive'] and 'DUAL' in g else lam
 close(new,rec['next_price'])
 a.CT['resident76']+=1;a.CT['extra_visits76']+=cap-4;a.CT['extra_nn76']+=r['actual_nn']-pre['physical']
 a.CT['cap'+str(cap)]+=1;a.CT['readout_change76']+=m!=anchor
 return m,new
def game(g,j,seed,color,cfg,doc,ref):
 h=list(j['opening']);lam=.5;ct=C.Counter()
 for r in g['rows']:
  side=1-2*(len(h)%2);q=side==color;aa,bb=a.v.orient(h,7);bd,g0=a.v.base(aa,bb,7)
  assert r['history']==h and r['move'] in bd and r['played'] in bd and r['ply']==len(h) and r['player']==side and r['arm']==('Q' if q else 'B') and r['lock']==q
  if q:
   m,lam=check_native(h,r,cfg,doc,ref,lam)
   ct['Qvisits']+=r['visits'];ct['Qextra']+=max(0,r['visits']-4);ct['Qcert']+=r['visits']==0
   ct['Qfront']+=bool(r.get('resident76',{}).get('frontier'))
  else:
   assert not r['partial'] and 'allocation65' not in r;a.vote(h,7,r,False,32);a.cache_check(h,r);m=r['move']
  assert m==r['played'];tag='Q' if q else 'B'
  for k,f in [('nn','actual_nn'),('logical','nn'),('cpu','cpu_ns'),('wall','wall_ns')]:
   assert type(r[f]) is int and r[f]>=0;ct[tag+k]+=r[f]
  ct[tag+'moves']+=1;ct['moves']+=1;h.append(m)
 aa,bb,w=a.v.replay(h,7);assert h==g['history'] and (w or aa|bb==a.v.G[7][1]) and w==g['winner'] and g['score2']==1+color*w
 assert g['actual_nn']==ct['Qnn']+ct['Bnn'] and g['nn']==ct['Qlogical']+ct['Blogical']
 ct.update(games=1,score2=g['score2'],wins=int(g['score2']==2),draws=int(g['score2']==1),losses=int(g['score2']==0));return dict(ct)
def shard(arg):
 mode,meta=arg;a.CT.clear();a.EX.clear();f=T/meta['file'];assert sha(f)==meta['sha256'];pl=read(D/'PLAN.json');doc=read(P/'MODEL.json')['O73'];ref=read(D/'REFERENCE.json')['features'];lk=read(T/(mode+'_LOCK.json'));cfgs=lk['configs'];ct=C.Counter();rows=[]
 for z in raw(f):
  g=next(iter(z.values()));j=pl['jobs'][g['job']['id']];seed=g['seed'];color=g['color'];assert set(z)==set(cfgs)
  rr={}
  for k,cfg in cfgs.items():
   gg=z[k];assert gg['job']==j and gg['seed']==seed and gg['color']==color and gg['config']==cfg and gg['policy']==k
   c=game(gg,j,seed,color,cfg,doc,ref);rr[k]=c;ct['games']+=1;ct['moves']+=c['moves'];ct['physical']+=c['Qnn']+c['Bnn'];ct['logical']+=c['Qlogical']+c['Blogical']
  rows.append(dict(id=j['id'],seed=seed,color=color,geometry=j['geometry'],arms=rr));ct['episodes']+=1
 assert dict(ct)==meta['counts'],(ct,meta['counts']);return rows,dict(a.CT),[(list(k),v) for k,v in a.EX.items()]
def main(mode):
 lock=read(T/(mode+'_LOCK.json'));assert lock['plan']==sha(D/'PLAN.json') and lock['source']==sha(D/'games76_v2.py') and lock['eval_source']==sha(D/'eval76.py') and lock['policy_source']==sha(D/'budget76.py') and lock['binary']==sha(T/'mcts_demo') and lock['reference']==sha(D/'REFERENCE.json') and lock['model']==sha(P/'MODEL.json')
 rr=[];ct=C.Counter();ex=[]
 with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
  for r,c,x in pool.map(shard,[(mode,m) for m in lock['files']]):rr+=r;ct.update(c);ex+=x
 assert len(rr)==lock['counts']['episodes'] and len({(r['id'],r['seed'],r['color']) for r in rr})==len(rr)
 assert ct['cache_physical']==lock['counts']['physical'] and ct['cache_logical']==lock['counts']['logical']
 with gzip.open(T/(mode+'_AUDIT.json.gz'),'wt',compresslevel=6) as f:json.dump(dict(rows=rr,proof=dict(ct),exact=ex,lock_sha256=sha(T/(mode+'_LOCK.json')),counts=lock['counts']),f,separators=(',',':'),allow_nan=False)
 print(mode,'AUDIT',len(rr),dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
