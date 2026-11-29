"""Origin90 on-occupancy selective computation.
Family-weighted generalized Dirichlet posterior on signed payoff/cost pairs.
Finite support is a declared predictive model, not a calibrated tail guarantee.
"""
import math
from collections import Counter
import paths90
from selector89 import base
from rescue88 import descriptors, cell
from early87 import gate_x
from policy83 import fit as gaussian_fit, predict as gaussian_predict
PRICE=.01
STAGES=(0,1,2,4)

def family_id(r):
    import json
    return r['family'] if isinstance(r['family'],str) else json.dumps(r['family'],separators=(',',':'))

def delta(r,choice,continuation='GEOM'):
    a=r['choices'][choice];b=r['choices']['GEOM']
    u=r['cont'][str(a['a'])][continuation];v=r['cont'][str(b['a'])][continuation]
    dy=int(u['payoff'])-int(v['payoff'])
    dn=int(a['nn'])-int(b['nn'])+int(u['own_nn'])-int(v['own_nn'])
    assert dy in (-2,-1,0,1,2)
    return dy,dn

def moments(alpha,z):
    A=sum(alpha)
    if not A>0:raise ValueError('positive Dirichlet mass required')
    m=sum(a*v for a,v in zip(alpha,z))/A
    return m,max(0.,sum(a*(v-m)**2 for a,v in zip(alpha,z))/A/(A+1))

def weighted_median(vals):
    vals=sorted(vals);mass=sum(w for x,w in vals);running=0.
    for x,w in vals:
        running+=w
        if running>=mass/2:return float(x)
    raise ValueError('empty weighted median')

def fit_joint(records,kind):
    if kind in ('ADD','SHRINK'):
        names=('GEO','INFO') if kind=='ADD' else ('JOINT','ADD')
        return dict(kind=kind,parts=[fit_joint(records,k) for k in names],tau=4.)
    cuts=[weighted_median([(r['x'][i],r['weight']) for r in records]) for i in (0,5,6)] if records else [0.,0.,0.]
    support=sorted({(-2,0),(0,0),(2,0),*(tuple(map(int,r['delta'])) for r in records)})
    index={z:i for i,z in enumerate(support)}
    prior=[.5 if z==(0,0) else .25 if z in ((-2,0),(2,0)) else 0. for z in support]
    glob=[0.]*len(support);loc={}
    for r in records:
        w=float(r['weight'])
        if w<=0 or not math.isfinite(w):raise ValueError('invalid likelihood weight')
        j=index[tuple(map(int,r['delta']))];key=cell(r['x'],kind,cuts)
        glob[j]+=w;loc.setdefault(key,[0.]*len(support))[j]+=w
    return dict(kind=kind,cuts=cuts,support=[list(z) for z in support],prior=prior,global_=glob,local=loc,weight=sum(glob),n=len(records))

def distribution(model,x):
    kind=model['kind']
    if kind in ('ADD','SHRINK'):
        ds=[distribution(m,x) for m in model['parts']]
        w=.5 if kind=='ADD' else ds[0]['data_mass']/(ds[0]['data_mass']+model['tau'])
        weights=(w,1-w);support=sorted(set(tuple(z) for d in ds for z in d['support']))
        ps={z:0. for z in support}
        for ww,d in zip(weights,ds):
            for z,q in zip(d['support'],d['p']):ps[tuple(z)]+=ww*q
        mean=sum(ww*d['mean'] for ww,d in zip(weights,ds))
        var=max(0.,sum(ww*(d['variance']+d['mean']**2) for ww,d in zip(weights,ds))-mean**2)
        return dict(support=[list(z) for z in support],p=[ps[z] for z in support],mean=mean,variance=var,A=min(d['A'] for d in ds),data_mass=sum(ww*d['data_mass'] for ww,d in zip(weights,ds)),posterior='mixture-of-Dirichlet-mean-models')
    key=cell(x,kind,model['cuts'])
    counts=model['global_'] if kind=='GLOBAL' or key not in model['local'] else model['local'][key]
    alpha=[a+b for a,b in zip(model['prior'],counts)];A=sum(alpha)
    z=[dy-PRICE*dn for dy,dn in model['support']]
    mean,var=moments(alpha,z)
    return dict(support=model['support'],p=[a/A for a in alpha],mean=mean,variance=var,A=A,data_mass=sum(counts),posterior='family-power-Dirichlet')

def kl_lower(p,z,epsilon):
    if epsilon<0:raise ValueError('KL radius must be nonnegative')
    active=[(float(q),float(v)) for q,v in zip(p,z) if q>0]
    total=sum(q for q,v in active)
    active=[(q/total,v) for q,v in active]
    mean=sum(q*v for q,v in active)
    if epsilon==0:return mean,0.
    low=min(v for q,v in active);pmin=sum(q for q,v in active if v==low)
    if epsilon>=-math.log(pmin):return low,-math.log(pmin)
    def at(beta):
        # Shift by min utility; log probabilities exclude zero-probability support.
        terms=[math.log(q)-beta*(v-low) for q,v in active]
        pivot=max(terms);raw=[math.exp(v-pivot) for v in terms];Z=sum(raw)
        logz=pivot+math.log(Z);qs=[u/Z for u in raw]
        value=sum(q*v for q,(_,v) in zip(qs,active))
        divergence=max(0.,-beta*(value-low)-logz)
        return value,divergence
    hi=1.
    while at(hi)[1]<epsilon:
        hi*=2
        if hi>1e15:raise ArithmeticError('KL bracket failed')
    lo=0.
    for _ in range(70):
        mid=(hi+lo)/2
        if at(mid)[1]<epsilon:lo=mid
        else:hi=mid
    return at((hi+lo)/2)

def posterior(model,x,spec):
    d=distribution(model,x);mean=d['mean'];sd=math.sqrt(d['variance'])
    payoff=sum(p*z[0] for p,z in zip(d['p'],d['support']))
    cost=sum(p*z[1] for p,z in zip(d['p'],d['support']))
    gate=spec.get('gate','MEAN');gain=mean;divergence=0.
    if gate=='CANTELLI':
        alpha=spec.get('alpha',.05)
        if not 0<alpha<1:raise ValueError('invalid tail mass')
        gain=mean-math.sqrt((1-alpha)/alpha)*sd
    elif gate=='KL':
        gain,divergence=kl_lower(d['p'],[a-PRICE*b for a,b in d['support']],spec.get('epsilon',.01))
    elif gate=='NONE':gain=0.
    A=d['A']
    evsi=max(0.,sum(q*max(0.,(A*mean+a-PRICE*b)/(A+1)) for q,(a,b) in zip(d['p'],d['support']))-max(0.,mean)) if d['posterior']=='family-power-Dirichlet' else None
    entropy=-sum(p*math.log(p) for p in d['p'] if p>0)
    return dict(gain=float(gain),mean=float(mean),uncertainty=float(sd),payoff=float(payoff),cost=float(cost),evsi=float(evsi) if evsi is not None else None,evsi_scope='one modeled unit-mass categorical update; family-ranking surrogate' if evsi is not None else 'unresolved mixture update kernel',entropy=float(entropy),kl=float(divergence),mass=float(d['data_mass']),posterior=d['posterior'],support_size=len(d['support']))

def fit_policy(rows,spec):
    eligible=[r for r in rows if int(r['choices']['GEOM']['k']) in (0,1,2)]
    ct=Counter(family_id(r) for r in eligible);data={str(k):[] for k in (0,1,2)}
    mode=spec.get('mode','NEXT');cont=spec.get('continuation','GEOM')
    for r in eligible:
        k=int(r['choices']['GEOM']['k']);a=int(r['choices']['GEOM']['a']);snap=r['stages'][str(k)]
        z=delta(r,mode,cont);w=1/ct[family_id(r)]
        x=gate_x(snap,r['seed'],a) if spec.get('gate')=='GAUSS' else descriptors(snap,r['seed'],a)
        data[str(k)].append(dict(x=x,delta=z,weight=w))
    gates={}
    for k,records in data.items():
        if not records:continue
        gates[k]=gaussian_fit([(r['x'],r['delta'],r['weight']) for r in records],['OCCUPANCY_RESCUE']) if spec.get('gate')=='GAUSS' else fit_joint(records,spec.get('cell','GEO'))
    return dict(gates=gates,n=len(eligible),families=len(ct),continuation=cont,price=PRICE,likelihood='each opening family has unit total mass across eligible roots',prior='neutral support (0,0):0.5, (-2,0):0.25, (+2,0):0.25; observed additional categories enter with data mass',support_scope='finite empirical support plus neutral payoff tails; unseen cost tails not calibrated')

def score(model,snap,seed,a,spec):
    m=model.get('gates',{}).get(str(snap['k']))
    if m is None or spec.get('gate')=='NONE':
        return dict(gain=0.,mean=0.,uncertainty=1.,payoff=0.,cost=0.,evsi=.25,entropy=1.0397207708399179,mass=0.,posterior='no-data-stop')
    if spec.get('gate')=='GAUSS':
        mu,cov=gaussian_predict(m,gate_x(snap,seed,a));gain=mu[0]-PRICE*mu[1]
        var=max(0.,cov[0][0]-2*PRICE*cov[0][1]+PRICE*PRICE*cov[1][1])
        return dict(gain=gain,mean=gain,uncertainty=math.sqrt(var),payoff=mu[0],cost=mu[1],evsi=0.,entropy=0.,mass=m['weight'],posterior='matrix-normal-bridge')
    return posterior(m,descriptors(snap,seed,a),spec)

def callback(snap,seed,spec,model,doc,ref,b,state):
    go,a=base(snap,seed,doc,ref,b);k=int(snap['k']);post=None;trigger=False
    if state.get('rescue'):
        if spec.get('mode','NEXT')=='FULL':go=k<4
    elif not go and k<4:
        post=score(model,snap,seed,a,spec);trigger=post['gain']>0.
        if trigger:state['rescue']=True;go=True
    return bool(go),int(a),post,bool(trigger)

def choose_root(model,r,spec):
    ch=r['choices']['GEOM'];k=int(ch['k'])
    if k==4:return 'GEOM',None
    post=score(model,r['stages'][str(k)],r['seed'],int(ch['a']),spec)
    return (spec.get('mode','NEXT') if post['gain']>0 else 'GEOM'),post

def metrics(rows,choices):
    vals=[]
    for r,name in zip(rows,choices):
        d,n=delta(r,name,'GEOM');d0,n0=delta(r,name,'C0')
        vals.append((family_id(r),dict(d=d,cost=n,net=d-PRICE*n,sensitivity=d0-PRICE*n0,rescue=float(name!='GEOM'))))
    families={}
    for f,v in vals:families.setdefault(f,[]).append(v)
    keys=('d','cost','net','sensitivity','rescue')
    out={k:sum(sum(v[k] for v in vs)/len(vs) for vs in families.values())/len(families) if families else 0. for k in keys}
    out.update(n=len(vals),families=len(families),rescues=sum(v['rescue'] for f,v in vals))
    return out
