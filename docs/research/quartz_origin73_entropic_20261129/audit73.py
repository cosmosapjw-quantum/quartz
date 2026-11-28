"""Independent IPF scaling factors, physical Gaussian likelihood and Hermite-E quadrature."""
from plan73 import D,T,P,SEEDS,EXTRA,NOVEL,TRANSFER,ALL,ARMS,DEV,sha,read,raw
import sys,math,json,gzip,numpy as np,multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P));import audit72 as old
a=old.a;core65=old.core65;core66=old.core66
ATOMS=old.ATOMS;U=np.array([(0,f/4,e/4) for f,e in ATOMS]);K=np.asarray(ATOMS)+4
LAT=np.column_stack((U[:,1],U[:,2],np.all(U==0,axis=1).astype(float)))
POLICIES=('O71','C0','SINGLE','PAIR','DIFF','COMMON','RAW','JOINT')
check_native=old.check_native;check_dev=old.check_dev;vec=old.vec;predictions=old.predictions
PROJ={'full':np.eye(2),'single':np.array([[1.,1.]]),'common':np.array([[1.,0.]]),'diff':np.array([[0.,1.]])}
def close(x,y):
 if isinstance(x,dict):
  assert set(x)==set(y),(set(x),set(y))
  for k,v in x.items():close(v,y[k])
 elif isinstance(x,(list,tuple)):
  assert len(x)==len(y)
  for a0,b0 in zip(x,y):close(a0,b0)
 elif x is None or isinstance(x,(str,bool)):assert x==y
 else:assert abs(x-y)<=1e-10*max(1.,abs(x),abs(y)),(x,y)
def marginals(x,doc):
 m=doc['O71']['joint'];rr=[]
 for k in (0,33):
  p=old.scalar_soft([(v+math.fsum(a*b for a,b in zip(row,x[k:k+33])))/m['temperature'] for v,row in zip(m['offset'],m['coef'])])
  r=[0.]*9
  for z,(i,j) in zip(p,[(i,j) for i in range(-2,3) for j in range(-2,3)]):r[i+j+4]+=z
  rr.append(np.array(r))
 return rr
def couple(r,c,ref):
 slack=min([sum(c[:i+5])-sum(r[:i+1]) for i in range(4)]+[sum(r[:i+5])-sum(c[:i+1]) for i in range(4)])
 if slack< -1e-14:return None,dict(status='INFEASIBLE',slack=float(slack),iterations=0,residual=None)
 R=np.zeros((9,9));R[K[:,0],K[:,1]]=ref;v=np.ones(9)
 for i in range(1,1025):
  u=r/(R@v);v=c/(R.T@u);M=u[:,None]*R*v
  e=float(max(np.max(abs(M.sum(0)-c)),np.max(abs(M.sum(1)-r))))
  if e<=1e-12:
   p=M[K[:,0],K[:,1]]
   return p,dict(status='OK',slack=float(slack),iterations=i,residual=e,kl=float(math.fsum(q*math.log(q/t) for q,t in zip(p,ref))))
 return None,dict(status='CAP',slack=float(slack),iterations=1024,residual=e)
def signal(v,q,k,mode):
 x=[a-b for a,b in zip(v,q)] if k=='RES' else v
 if mode=='single':return np.asarray(x[:1])
 a,b=x;y=np.array([(a+b)/2,(a-b)/2]);return PROJ[mode]@y
def parameters(m,x,mode):
 B=np.asarray(m['coef']);M=PROJ[mode]*np.asarray(m['scale'])
 base=np.array([math.fsum(a*b for a,b in zip([1.,*[a-b for a,b in zip(x,m['center'])]],B[:67,i])) for i in range(2)])
 mu=(base+LAT@B[67:])@M.T;S=M@np.asarray(m['cov'])@M.T
 return mu,S
def posterior(p,z,mu,S):
 inv=np.linalg.inv(S);sign,ld=np.linalg.slogdet(S);assert sign==1
 dx=np.asarray(z)-mu;l=-.5*(np.einsum('ij,jk,ik->i',dx,inv,dx)+ld+len(z)*math.log(2*math.pi))
 q=np.log(p)+l;v=q.max();ld=float(v+math.log(math.fsum(np.exp(q-v))));return np.exp(q-ld),ld
_CACHE={}
def kernel(doc,op,kind,mode,n):
 key=(id(doc),op,kind,mode,n)
 if key not in _CACHE:
  m=doc['channels'][kind][str(op)];B=np.asarray(m['coef']);M=PROJ[mode]*np.asarray(m['scale']);mu=LAT@B[67:]@M.T;S=M@np.asarray(m['cov'])@M.T;C=np.linalg.cholesky(S);inv=np.linalg.inv(S)
  z,w=np.polynomial.hermite_e.hermegauss(n);w=w/math.sqrt(2*math.pi)
  if mu.shape[1]==2:grid=np.stack(np.meshgrid(z,z,indexing='ij'),axis=-1).reshape(-1,2);ww=np.outer(w,w).ravel()
  else:grid=z[:,None];ww=w
  pts=(mu[:,None,:]+(grid@C.T)[None,:,:]).reshape(-1,mu.shape[1])
  dx=pts[:,None,:]-mu[None,:,:];logk=-.5*np.einsum('...i,ij,...j->...',dx,inv,dx);logk-=logk.max(1)[:,None]
  _CACHE[key]=(doc,np.exp(logk),logk,ww)
 return _CACHE[key][1:]
def summary(p,k,b):
 W,lk,ww=k;q=W@p;post=W*p/q[:,None];mu=p@U;v=post@U;weights=(p[:,None]*ww).ravel()
 ev=float(weights@(v.max(1)-v[:,b]));dx=v-mu;cov=np.einsum('n,ni,nj->ij',weights,dx,dx)
 pi=np.asarray(old.scalar_soft((mu/.1).tolist()));fish=float(np.sum((np.diag(pi)-np.outer(pi,pi))*cov)/.2)
 f=lambda u:np.max(u,axis=-1)+.1*np.log(np.sum(np.exp((u-np.max(u,axis=-1,keepdims=True))/.1),axis=-1))
 smooth=float(weights@f(v)-f(mu));mi=float(weights@(np.sum(post*lk,axis=1)-np.log(q)))
 return dict(evsi=ev,mean=mu.tolist(),fish=fish,smooth=smooth,mi=mi,cov=cov.tolist(),martingale=float(np.max(abs(weights@v-mu))))
def opts(pol):
 if pol=='C0':return []
 if pol=='SINGLE':return [(5,'RES','single'),(6,'RES','single')]
 if pol=='JOINT':return [(5,'RES','single'),(6,'RES','single'),(7,'RES','full'),(8,'RES','full')]
 return [(i,'RAW' if pol=='RAW' else 'RES','diff' if pol=='DIFF' else 'common' if pol=='COMMON' else 'full') for i in (7,8)]
def decide(pre,doc,pol,n=9):
 # Reuse already independent O71 decision path, not new production implementation.
 m=old.decide(pre,dict(O71=doc['O71']),'O71')['chosen'];z=dict(policy=pol,op=0,chosen=m,fallback=True)
 if pol=='O71' or not pre['pair_ok']:return z
 x=vec(pre);r,c=marginals(x,doc);p,inf=couple(r,c,doc['reference']);z['projection']=inf
 if p is None:return z
 ms=[pre['incumbent'],dict(pre['targets'])[5],dict(pre['targets'])[6]];b=ms.index(m);u=p@U;assert u.max()-u[b]<=1e-10
 z.update(fallback=False,prior=p.tolist(),mean=u.tolist(),beliefs={},net={})
 for op,kind,mode in opts(pol):
  s=summary(p,kernel(doc,op if op<7 else op-2,kind,mode,n),b)
  z['beliefs'][str(op)]=s;z['net'][str(op)]=s['evsi']-(1 if op<7 else 2)/500
 z['op']=max([0,*[i for i,k,m in opts(pol)]],key=lambda op:(z['net'].get(str(op),0.),-op));return z
def check_policy(r,pol,doc):
 p=check_native(r['history'],r)
 if p is None:assert 'gvoc73' not in r;return r['move']
 receipt=r['gvoc73'];d=decide(p,doc,pol);record=receipt['decision']
 if 'projection' in d:
  assert d['projection']['status']==record['projection']['status']
  if d['projection']['status']=='OK':assert record['projection']['residual']<=1e-12 and abs(d['projection']['kl']-record['projection']['kl'])<1e-10
  close(d['projection']['slack'],record['projection']['slack'])
 close({k:v for k,v in d.items() if k!='projection'},{k:v for k,v in record.items() if k!='projection'})
 op=d['op'];assert r['resident72']['op']==op
 obs=None;m=d['chosen']
 if op:
  b=op if op<7 else op-2;kind,mode=next((k,m) for o,k,m in opts(pol) if o==op)
  v=[s[1] for s in r['allocation65']['steps'][4:]];y=signal(v,predictions(p,b),kind,mode);mu,S=parameters(doc['channels'][kind][str(b)],vec(p),mode)
  post,ln=posterior(d['prior'],y,mu,S);u=post@U;ms=[p['incumbent'],dict(p['targets'])[5],dict(p['targets'])[6]]
  m=ms[max(range(3),key=lambda i:(u[i],i==0,-ms[i]))]
  obs=dict(signal=y.tolist(),posterior=post.tolist(),mean=u.tolist(),log_density=ln)
 close(obs,receipt['observation']);assert m==receipt['chosen']
 a.CT['policy_'+pol+'_roots']+=1;a.CT['policy_'+pol+'_buys']+=op!=0;a.CT['policy_'+pol+'_switch']+=m!=p['incumbent']
 if 'projection' in d:a.CT['projection_'+d['projection']['status']]+=1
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
        else:assert 'evidence69' not in r and 'gvoc73' not in r
        if i==0 and force is not None:assert q and force in r['allocation65']['safe'];played=force
        assert r['played']==played
        tag='Q' if q else 'B'
        for k,f in [('nn','actual_nn'),('logical','nn'),('cpu','cpu_ns'),('wall','wall_ns')]:
            assert type(r[f]) is int and r[f]>=0;ct[tag+k]+=r[f]
        ct[tag+'moves']+=1;ct['moves']+=1;h.append(r['played'])
    aa,bb,w=a.v.replay(h,7);assert h==g['history'] and (w or aa|bb==a.v.G[7][1]) and w==g['winner'] and g['score2']==1+color*w
    assert g['actual_nn']==ct['Qnn']+ct['Bnn'] and g['nn']==ct['Qlogical']+ct['Blogical'] and g['targets']==g['switches']==0
    ct.update(games=1,score2=g['score2'],wins=int(g['score2']==2),draws=int(g['score2']==1),losses=int(g['score2']==0),targets=0,switches=0);return dict(ct)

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
    lock=read(T/(mode+'_LOCK.json'));assert lock['plan']==sha(D/'PLAN.json') and lock['source']==sha(D/'games73.py') and lock['eval_source']==sha(D/'eval73.py') and lock['gvoc_source']==sha(D/'entropic73.py') and lock['binary']==sha(T/'mcts_demo')
    assert lock['model']==(None if mode=='DEV' else sha(D/'MODEL.json'))
    pl=read(D/'PLAN.json');rr=[];ct=Counter();ex=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        for r,c,xx in pool.map(shard,[(mode,m) for m in lock['files']]):rr+=r;ct.update(c);ex+=xx
    if mode=='DEV':assert sorted(r['id'] for r in rr)==list(range(723))
    else:
        seeds={'MAIN':SEEDS,'ARCHIVE':EXTRA,'NOVEL':NOVEL,'TRANSFER':TRANSFER}[mode]
        assert {(r['id'],r['seed'],r['color']) for r in rr}=={(j['id'],s,c) for j in pl['jobs'] if j['panel']==mode for s in seeds for c in (-1,1)}
        assert len(rr)==(336 if mode=='MAIN' else 72)
    assert ct['cache_physical']==lock['counts']['physical']+lock['counts'].get('diagnostic_physical',0) and ct['cache_logical']==lock['counts']['logical']+lock['counts'].get('diagnostic_logical',0)
    out=dict(rows=rr,proof=dict(ct),exact=ex,lock_sha256=sha(T/(mode+'_LOCK.json')),counts=lock['counts'])
    with gzip.open(T/(mode+'_AUDIT.json.gz'),'wt',compresslevel=6) as f:json.dump(out,f,allow_nan=False,separators=(',',':'))
    print(mode,'AUDIT',len(rr),dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
