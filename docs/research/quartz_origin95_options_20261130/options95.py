"""Resource-priced finite options. At runtime only paid snapshots and fixed model."""
import numpy as np,math,collections as C
STAGES=(0,1,2,4)
PRICE=.01
def prior(s):return max((e for e in s['edges'] if e[0] in s['safe']),key=lambda e:(e[3],-e[0]))[0]
def obs(s):
 E={e[0]:e for e in s['edges'] if e[0] in s['safe']};assert E
 P={a:e[3] for a,e in E.items()};tot=sum(P.values());assert tot>0;P={a:p/tot for a,p in P.items()}
 N=sum(e[1] for e in E.values());V={a:e[1]/max(1,N) for a,e in E.items()}
 H=lambda p:-sum(x*math.log(x) for x in p if x>0)/math.log(49)
 hp=H(P.values());hv=H(V.values());js=H([(P[a]+V[a])/2 for a in E])-(hp+hv)/2 if N else 0.
 p=sorted(P.values(),reverse=True);gap=p[0]-(p[1] if len(p)>1 else 0)
 return E,P,V,hp,hv,max(0,js),gap
def features(s,a,b,seed,kind):
 E,P,V,hp,hv,js,gap=obs(s);assert a in E and b in E
 bd={m:(l,u) for m,l,u in s['bounds']};geo=dict(s['geometry'])
 def f(m):
  e=E[m];n=e[1];l,u=bd[m];q=max(l,min(u,e[2]/n if n else 0.))
  return np.array([P[m],V[m],float(n>0),q,l,u,*[x/(1+abs(x)) for x in geo[m][:6]]])
 aa,bb=f(a),f(b);d=aa-bb
 core=[1.,len(s['history'])/49,len(E)/49,s['k']/4,s['physical']/5,float(seed==41),float(seed==211),gap,*d,*aa[:4],*bb[:4]]
 if kind=='FISH':core += [hp,hv,js,math.sqrt(P[a])-math.sqrt(P[b]),math.sqrt(P[a]),math.sqrt(P[b]),hp*d[0],js*d[3]]
 elif kind=='INTERACTION':core += [hp,hv,js,hp*d[0],hp*d[3],js*d[0],js*d[3],d[0]*d[3],d[1]*d[3],gap*d[3]]
 return core
def context(s,a,b,seed,kind):return features(s,a,b,seed,kind)
def fit(rows):
 if not rows:return None
 X=np.array([r[0] for r in rows]);Y=np.array([r[1] for r in rows])/np.array([1.,16.]);w=np.array([r[2] for r in rows])
 assert np.isfinite(X).all() and np.isfinite(Y).all() and (w>0).all()
 L=2*np.eye(X.shape[1])+X.T@(w[:,None]*X);P=np.linalg.solve(L,np.eye(len(L)));M=np.linalg.solve(L,X.T@(w[:,None]*Y));R=Y-X@M
 S=(np.eye(2)+R.T@(w[:,None]*R)+2*M.T@M)/(2+w.sum())
 assert np.linalg.eigvalsh(S).min()>0
 return dict(M=M.tolist(),P=P.tolist(),S=S.tolist(),n=len(X),weight=float(w.sum()))
def predict(m,x,price=PRICE,gate='MEAN'):
 if m is None:return 0.
 x=np.asarray(x);v=np.array([1.,-16*price]);mu=float(x@np.asarray(m['M'])@v)
 S=np.asarray(m['S']);P=np.asarray(m['P'])
 if gate=='DIAG_LCB':S=np.diag(np.diag(S))
 var=max(0.,float(x@P@x)*float(v@S@v))
 if gate in ('NET_LCB','DIAG_LCB'):mu-=math.sqrt(var)
 elif gate=='ENTROPIC':mu-=var # beta=2 Gaussian mean-law approximation
 return mu
def pool(r,k):
 # Fixed proof-safe set, retain earlier recommendations; no later observations.
 s=r['stages'][str(k)];return sorted(({r['prior']}|{r['readouts'][str(j)] for j in STAGES if j<=k})&set(s['safe']))
def anchor(r,k):
 a=r['prior'];return a if a in r['stages'][str(k)]['safe'] else r['readouts'][str(k)]
def val(r,a):return np.array(r['labels'][str(a)],float)
def select_read(m,r,k,spec):
 s=r['stages'][str(k)];b=anchor(r,k);p=pool(r,k)
 def score(a):return 0. if a==b else predict(m[str(k)],features(s,a,b,r['seed'],spec['features']),gate=spec['gate'])
 return max(p,key=lambda a:(round(score(a),12),a==b,-a))
def readfit(rows,spec):
 out={}
 for k in STAGES:
  z=[];cnt=C.Counter(r['family'] for r in rows)
  for r in rows:
   s=r['stages'][str(k)];b=anchor(r,k);p=[a for a in pool(r,k) if a!=b]
   for a in p:z.append((features(s,a,b,r['seed'],spec['features']),(val(r,a)-val(r,b)).tolist(),1/(cnt[r['family']]*len(p))))
  out[str(k)]=fit(z)
 return out
def folds(rows,n=3):
 return [set(sorted({r['family'] for r in rows})[i::n]) for i in range(n)]
def cell(s,a,b):
 _,P,_,hp,_,_,gap=obs(s)
 return str(int(a!=b)+2*int(hp>.6)+4*int(gap<.08))
def hurdle_fit(z):
 # Joint finite cell law with one zero-gain pseudo-family and exact no-change exposure.
 out={}
 for key in ['*']+[str(k) for k in range(8)]:
  rr=[r for r in z if key=='*' or r['cell']==key];w=sum(r['w'] for r in rr)
  wc=sum(r['w'] for r in rr if r['changed']);dy=sum(r['w']*r['delta'][0] for r in rr);df=sum(r['w']*r['delta'][1] for r in rr)
  # Direct joint Dirichlet mean with zero-gain prior; raw change count exposed.
  out[key]=dict(w=w,change=wc,dy=dy,dc=df,net=(dy-PRICE*df)/(w+1))
 return out
def fit_model(rows,spec):
 rr=[]
 for f in folds(rows):
  t=[r for r in rows if r['family'] not in f];v=[r for r in rows if r['family'] in f]
  rm=readfit(t,spec)
  for r in v:
   a0=select_read(rm,r,0,spec);s0=r['stages']['0'];b=r['prior']
   for k in STAGES[1:]:
    a=select_read(rm,r,k,spec);delta=val(r,a)-val(r,a0)
    dr=r['stages'][str(k)]['physical']-s0['physical'];assert dr>=0
    if a==a0:assert np.all(delta==0)
    rr.append(dict(family=r['family'],k=k,x=context(s0,a0,b,r['seed'],spec['features']),cell=cell(s0,a0,b),changed=a!=a0,delta=[float(delta[0]),float(delta[1]+dr)],root_delta=dr))
 gain={};exposure={}
 for k in STAGES[1:]:
  z=[r for r in rr if r['k']==k];cnt=C.Counter(r['family'] for r in z)
  for r in z:r['w']=1/cnt[r['family']]
  gain[str(k)]=hurdle_fit(z) if spec['gate']=='HURDLE' else fit([(r['x'],r['delta'],r['w']) for r in z])
  exposure[str(k)]=dict(n=len(z),changed=sum(r['changed'] for r in z),families=len(cnt))
 return dict(spec=spec,read=readfit(rows,spec),gain=gain,exposure=exposure)
def target(model,r):
 sp=model['spec'];s=r['stages']['0'];a=select_read(model['read'],r,0,sp);b=r['prior'];x=context(s,a,b,r['seed'],sp['features'])
 def gain(k):
  m=model['gain'][str(k)]
  if sp['gate']=='HURDLE':
   z=m[cell(s,a,b)];return z['net'] if z['w']>=4 else m['*']['net']
  return predict(m,x,gate=sp['gate'])
 ks=(1,2) if sp['horizon']=='SHORT' else (1,2,4)
 v=[(0.,0)]+[(gain(k),k) for k in ks]
 g,k=max(v,key=lambda z:(z[0],-z[1]))
 return k
def offline(model,r):
 k=target(model,r);a=select_read(model['read'],r,k,model['spec']);z=val(r,a);return dict(k=k,a=a,score=float(z[0]),calls=int(z[1]+r['stages'][str(k)]['physical']),u=float(z[0]-PRICE*(z[1]+r['stages'][str(k)]['physical'])))
class Controller:
 def __init__(self,model,seed,base):self.model=model;self.seed=seed;self.base=base;self.r=dict(seed=seed,stages={},readouts={});self.horizon=None;self.trace=[]
 def __call__(self,s):
  k=s['k'];assert k in STAGES and k not in self.r['stages']
  if self.r['stages']:assert k==STAGES[STAGES.index(max(map(int,self.r['stages'])))+1]
  _,a=self.base(s,self.seed);assert a in s['safe']
  self.r['stages'][str(k)]=s;self.r['readouts'][str(k)]=int(a)
  if k==0:self.r['prior']=int(prior(s));self.horizon=target(self.model,self.r)
  assert k<=self.horizon
  move=select_read(self.model['read'],self.r,k,self.model['spec']);go=k<self.horizon
  self.trace.append(dict(k=k,go=go,move=move,physical=s['physical'],pool=pool(self.r,k),target=self.horizon))
  return go,move
