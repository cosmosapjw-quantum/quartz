"""Origin100 paid-prior readout: all safe actions, zero extra evaluator calls.

The auxiliary head predicts an observed first backup, not terminal utility.
Terminal payoff and future actor cost calibrate a separate joint Bayesian ridge
head. PC_ADD and PC_JOINT differ only in predictive-feature interactions.
"""
import math
import numpy as np


def obs(s):
    safe = sorted(s["safe"])
    E = {int(a): (int(n), float(w), float(p)) for a, n, w, p in s["edges"]}
    B = {int(a): (float(l), float(u)) for a, l, u in s["bounds"]}
    G = {int(a): [float(v)/(1+abs(v)) for v in g[:6]] for a, g in s["geometry"]}
    assert safe and set(safe) <= set(E) & set(B) & set(G)
    mass = math.fsum(E[a][2] for a in safe)
    assert mass > 0
    P = {a: E[a][2]/mass for a in safe}
    N = sum(E[a][0] for a in safe)
    V = {a: E[a][0]/max(N,1) for a in safe}
    H = lambda p:-math.fsum(x*math.log(x) for x in p if x>0)/math.log(49)
    hp,hv=H(P.values()),H(V.values())
    js=max(0.,H([(P[a]+V[a])/2 for a in safe])-(hp+hv)/2) if N else 0.
    return safe,E,B,G,P,V,hp,hv,js


def aux_features(s,seed,acts=None):
    safe,E,B,G,P,V,hp,hv,js=obs(s)
    acts=safe if acts is None else acts
    gap=sorted(P.values(),reverse=True)
    gap=gap[0]-(gap[1] if len(gap)>1 else 0.)
    return np.asarray([[1.,len(s["history"])/49,len(safe)/49,float(seed==41),float(seed==211),P[a],math.sqrt(P[a]),hp,gap,*G[a],*B[a],P[a]*hp,*[P[a]*g for g in G[a]]] for a in acts],float)


def compile_model(model):
    return {"kind":model["kind"],"spec":model["spec"],"aux":{k:np.asarray(v) if k in ("coef","P") else v for k,v in model["aux"].items()},"read":{k:{z:np.asarray(m[z]) for z in ("M","P","S")} if m is not None else None for k,m in model["read"].items()}}


def features(s,initial,seed,model):
    safe,E,B,G,P,V,hp,hv,js=obs(s)
    aux=model["aux"]
    X0=aux_features(initial,seed,safe)
    coef=np.asarray(aux["coef"]);precision=np.asarray(aux["P"])
    mu=np.clip(X0@coef,-1,1)
    sigma=np.sqrt(np.maximum(0.,np.einsum("ij,jk,ik->i",X0,precision,X0)*aux["residual_variance"]))
    out=[]
    for i,a in enumerate(safe):
        n,w,p=E[a];l,u=B[a];q=max(l,min(u,w/n if n else 0.))
        observed=float(n>0);residual=(w/n-mu[i]) if n else 0.
        x=[P[a],V[a],observed,q,l,u,*G[a]]
        if model["spec"]["features"]=="FISH":x += [math.sqrt(P[a]),P[a]*hp,q*js]
        elif model["spec"]["features"]=="INTERACTION":x += [P[a]*hp,q*hp,P[a]*js,q*js,P[a]*q,V[a]*q]
        if model["kind"]!="PAID_PRIOR":
            x += [float(mu[i]),float(sigma[i]),residual,residual*residual,observed*float(mu[i])]
        if model["kind"]=="PC_JOINT":
            x += [float(mu[i])*P[a],float(mu[i])*hp,float(mu[i])*G[a][1],float(mu[i])*G[a][4],residual*P[a],residual*hp,residual*js,residual*G[a][1],residual*G[a][4],observed*float(mu[i])*q]
        out.append(x)
    return safe,np.asarray(out,float)


def select(model,s,initial,seed,base,return_audit=False):
    safe,X=features(s,initial,seed,model)
    assert base in safe
    k=str(s["k"])
    if k not in model["read"]:k=str(max(int(j) for j in model["read"] if int(j)<=s["k"]))
    m=model["read"][k]
    if m is None:return (base,{"changed":False,"reason":"no_model"}) if return_audit else base
    d=X-X[safe.index(base)]
    v=np.array([1.,-.16])
    M,P,S=(np.asarray(m[z]) for z in ("M","P","S"))
    gate=model["spec"]["gate"]
    if gate=="DIAG_LCB":S=np.diag(np.diag(S))
    score=d@M@v
    var=np.maximum(0.,np.einsum("ij,jk,ik->i",d,P,d)*float(v@S@v))
    if gate in ("NET_LCB","DIAG_LCB"):score-=np.sqrt(var)
    elif gate=="ENTROPIC":score-=var
    elif gate!="MEAN":raise ValueError(gate)
    idx=max(range(len(safe)),key=lambda j:(round(float(score[j]),12),safe[j]==base,-safe[j]))
    a=safe[idx]
    audit={"changed":a!=base,"candidate_count":len(safe),"paid_count":sum(e[1]>0 for e in s["edges"] if e[0] in safe),"score":float(score[idx]),"posterior_mean_variance":float(var[idx]),"stage":s["k"],"extra_calls":0}
    return (a,audit) if return_audit else a


class Controller:
    """base_fn(snapshot, seed, ctx) -> (go, move); callback returns same tuple."""
    def __init__(self,model,seed,ctx,base_fn):
        self.model=compile_model(model);self.seed=seed;self.ctx=ctx;self.base_fn=base_fn;self.initial=None;self.trace=[]
    def __call__(self,s):
        if self.initial is None:
            assert s["k"]==0
            self.initial=s
        go,b=self.base_fn(s,self.seed,self.ctx);b=int(b)
        assert b in s["safe"]
        if go:
            self.trace.append(dict(k=s["k"],base=b,move=b,go=True,reason="baseline_continue",extra_calls=0))
            return True,b
        a,z=select(self.model,s,self.initial,self.seed,b,True)
        self.trace.append(dict(z,k=s["k"],base=b,move=a,go=False))
        return False,a
