"""Independent density and polar quadrature replay; inherited native checks."""
from plan74 import D,T,P,SEEDS,EXTRA,NOVEL,TRANSFER,ALL,ARMS,DEV,sha,read,raw
import sys,math,json,gzip,numpy as np,multiprocessing as mp
from statistics import NormalDist
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(P));import audit73 as old
a=old.a;core65=old.core65;core66=old.core66
ATOMS=old.ATOMS;U=old.U;LAT=old.LAT;PROJ=old.PROJ
check_native=old.check_native;check_dev=old.check_dev;vec=old.vec;predictions=old.predictions;close=old.close
POLICIES=('C0','O73','GAUSS','STUDENT','MIX','MIX1','MIXPAIR','ABSTAIN')
def logpdf(z,mu,S,kind):
 z=np.asarray(z);mu=np.asarray(mu);d=z.shape[-1];v=z-mu;inv=np.linalg.inv(S);sg,ld=np.linalg.slogdet(S);assert sg==1
 rr=np.einsum('...i,ij,...j->...',v,inv,v)
 return -.5*(rr+ld+d*math.log(2*math.pi)) if kind=='GAUSS' else math.lgamma((4+d)/2)-math.lgamma(2)-.5*(ld+d*math.log(4*math.pi))-(4+d)/2*np.log1p(rr/4)
def logs(z,mu,S,H,e,kind,base=0.):
 if kind!='MIX':return logpdf(z,mu,S,kind),None
 l=logpdf(z,mu,S,'GAUSS')+math.log1p(-e);h=logpdf(z,base,H,'STUDENT')+math.log(e)
 # explicit log-sum-exp independent from logaddexp
 v=np.maximum(l,h);return v+np.log(np.exp(l-v)+np.exp(h-v)),l
def posterior(p,z,mu,S,H,e,kind,base):
 l,g=logs(z,mu,S,H,e,kind,base);u=np.log(p)+l;v=u.max();q=float(v+math.log(math.fsum(np.exp(u-v))));pp=np.exp(u-q)
 rho=1. if g is None else float(math.fsum(np.exp(np.log(p)+g-q)))
 return pp,q,rho
def params(m,x,mode):
 B=np.asarray(m['coef']);M=PROJ[mode]*np.asarray(m['scale'])
 base=np.array([math.fsum(v*z for v,z in zip([1.,*[v-z for v,z in zip(x,m['center'])]],B[:67,j])) for j in range(2)])@M.T
 return base+LAT@B[67:]@M.T,M@np.asarray(m['cov'])@M.T,PROJ[mode]@np.asarray(m['background'])@PROJ[mode].T,base
def grid(n,d,kind):
 # Golub-Welsch Legendre weights from Jacobi matrix instead of polynomial leggauss.
 j=np.arange(1,n);z=j/np.sqrt(4*j*j-1);X,V=np.linalg.eigh(np.diag(z,1)+np.diag(z,-1));u=(X+1)/2;w=V[0]**2
 if d==2:
  r=[math.sqrt(-2*math.log1p(-v)) if kind=='GAUSS' else math.sqrt(4*((1-v)**(-.5)-1)) for v in u]
  pts=np.array([[v*math.cos((i+.5)*math.pi/n),v*math.sin((i+.5)*math.pi/n)] for v in r for i in range(2*n)])
  return pts,np.repeat(w/(2*n),2*n)
 r=[]
 for v in u:
  if kind=='GAUSS':r.append(NormalDist().inv_cdf((1+v)/2));continue
  # Newton-free exact inverse of cubic u=(3t-t^3)/2.
  t=2*math.sin(math.asin(float(v))/3);r.append(2*t/math.sqrt(1-t*t))
 return np.array(r+[-v for v in r])[:,None],np.r_[w,w]/2
_CACHE={}
def kernel(doc,op,mode,kind,n):
 key=(id(doc),op,mode,kind,n)
 if key not in _CACHE:
  m=doc['channels'][str(op)];B=np.asarray(m['coef']);M=PROJ[mode]*np.asarray(m['scale']);mu=LAT@B[67:]@M.T;S=M@np.asarray(m['cov'])@M.T;H=PROJ[mode]@np.asarray(m['background'])@PROJ[mode].T;e=m['epsilon']
  z,w=grid(n,mu.shape[1],'STUDENT' if kind=='STUDENT' else 'GAUSS');pts=(mu[:,None,:]+(z@np.linalg.cholesky(S).T)[None,:,:]).reshape(-1,mu.shape[1]);v=None
  if kind=='MIX':
   z,v=grid(n,mu.shape[1],'STUDENT');pts=np.vstack([pts,z@np.linalg.cholesky(H).T]);w=w*(1-e);v=v*e
  l,g=logs(pts[:,None,:],mu,S,H,e,kind,np.zeros(mu.shape[1]));mx=l.max(1)[:,None];l=l-mx;W=np.exp(l)
  _CACHE[key]=(doc,W,W*l,None if g is None else np.exp(g-mx),w,v)
 return _CACHE[key][1:]
def summary(p,k,b,reject):
 W,WL,G,w,v=k;p=np.asarray(p);q=W@p;u=(W@(p[:,None]*U))/q[:,None];m=p@U;mass=(p[:,None]*w).ravel()
 if v is not None:mass=np.r_[mass,v]
 rho=np.ones(len(q)) if G is None else (G@p)/q;gain=u.max(1)-u[:,b];dx=u-m;cov=np.einsum('n,ni,nj->ij',mass,dx,dx);pi=np.asarray(old.old.scalar_soft((m/.1).tolist()))
 def F(x):
  y=np.max(x,axis=-1);return y+.1*np.log(np.sum(np.exp((x-y[...,None])/.1),axis=-1))
 return dict(evsi=float(mass@(gain*(rho>.5) if reject else gain)),mean=m.tolist(),fish=float(np.sum((np.diag(pi)-np.outer(pi,pi))*cov)/.2),smooth=float(mass@F(u)-F(m)),mi=float(mass@((WL@p)/q-np.log(q))),martingale=float(np.max(abs(mass@u-m))),reliability_mean=float(mass@rho),reliability_low=float(mass@(rho<=.5)),cov=cov.tolist())
def opts(pol):return (5,6) if pol=='MIX1' else (7,8) if pol=='MIXPAIR' else (5,6,7,8)
def kindof(pol):return pol if pol in ('GAUSS','STUDENT') else 'MIX'
def decide(pre,doc,pol,n=12):
 z=old.decide(pre,doc['O73'],'JOINT' if pol=='O73' else 'C0');z['policy']=pol
 if pol in ('C0','O73') or z['fallback']:return z
 ms=[pre['incumbent'],dict(pre['targets'])[5],dict(pre['targets'])[6]];b=ms.index(z['chosen']);kind=kindof(pol)
 for op in opts(pol):
  s=summary(z['prior'],kernel(doc,op if op<7 else op-2,'single' if op<7 else 'full',kind,n),b,pol=='ABSTAIN')
  z['beliefs'][str(op)]=s;z['net'][str(op)]=s['evsi']-(1 if op<7 else 2)/500
 z['op']=max([0,*opts(pol)],key=lambda o:(z['net'].get(str(o),0.),-o))
 return z
def check_policy(r,pol,doc):
 p=check_native(r['history'],r)
 if p is None:assert 'gvoc74' not in r;return r['move']
 receipt=r['gvoc74'];d=decide(p,doc,pol);record=receipt['decision']
 if 'projection' in d:
  assert d['projection']['status']==record['projection']['status'];close(d['projection']['slack'],record['projection']['slack'])
  if d['projection']['status']=='OK':assert record['projection']['residual']<=1e-12 and abs(d['projection']['kl']-record['projection']['kl'])<1e-10
 close({k:v for k,v in d.items() if k!='projection'},{k:v for k,v in record.items() if k!='projection'})
 op=d['op'];assert r['resident72']['op']==op
 obs=None;m=d['chosen']
 if op:
  b=op if op<7 else op-2;mode='single' if op<7 else 'full';v=[s[1] for s in r['allocation65']['steps'][4:]];y=old.signal(v,predictions(p,b),'RES',mode)
  if pol=='O73':
   mu,S=old.parameters(doc['O73']['channels']['RES'][str(b)],vec(p),mode);pp,ln=old.posterior(d['prior'],y,mu,S);rho=1.;reject=False
  else:
   mod=doc['channels'][str(b)];mu,S,H,base=params(mod,vec(p),mode);pp,ln,rho=posterior(d['prior'],y,mu,S,H,mod['epsilon'],kindof(pol),base);reject=pol=='ABSTAIN' and rho<=.5
  u=pp@U;ms=[p['incumbent'],dict(p['targets'])[5],dict(p['targets'])[6]];m=d['chosen'] if reject else ms[max(range(3),key=lambda i:(u[i],i==0,-ms[i]))]
  obs=dict(signal=y.tolist(),posterior=pp.tolist(),mean=u.tolist(),log_density=ln)
  if pol!='O73':obs.update(reliability=rho,abstained=reject);a.CT['policy_'+pol+'_low_reliability']+=rho<=.5;a.CT['policy_'+pol+'_abstained']+=reject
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
        else:assert 'evidence69' not in r and 'gvoc74' not in r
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
    lock=read(T/(mode+'_LOCK.json'));assert lock['plan']==sha(D/'PLAN.json') and lock['source']==sha(D/'games74.py') and lock['eval_source']==sha(D/'eval74.py') and lock['gvoc_source']==sha(D/'robust74.py') and lock['binary']==sha(T/'mcts_demo')
    assert lock['model']==(None if mode=='DEV' else sha(D/'MODEL.json'))
    pl=read(D/'PLAN.json');rr=[];ct=Counter();ex=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        for r,c,xx in pool.map(shard,[(mode,m) for m in lock['files']]):rr+=r;ct.update(c);ex+=xx
    if mode=='DEV':assert sorted(r['id'] for r in rr)==list(range(418))
    else:
        seeds={'MAIN':SEEDS,'ARCHIVE':EXTRA,'NOVEL':NOVEL,'TRANSFER':TRANSFER}[mode]
        assert {(r['id'],r['seed'],r['color']) for r in rr}=={(j['id'],s,c) for j in pl['jobs'] if j['panel']==mode for s in seeds for c in (-1,1)}
        assert len(rr)==(336 if mode=='MAIN' else 72)
    assert ct['cache_physical']==lock['counts']['physical']+lock['counts'].get('diagnostic_physical',0) and ct['cache_logical']==lock['counts']['logical']+lock['counts'].get('diagnostic_logical',0)
    out=dict(rows=rr,proof=dict(ct),exact=ex,lock_sha256=sha(T/(mode+'_LOCK.json')),counts=lock['counts'])
    with gzip.open(T/(mode+'_AUDIT.json.gz'),'wt',compresslevel=6) as f:json.dump(out,f,allow_nan=False,separators=(',',':'))
    print(mode,'AUDIT',len(rr),dict(ct),flush=True)
if __name__=='__main__':main(sys.argv[1])
