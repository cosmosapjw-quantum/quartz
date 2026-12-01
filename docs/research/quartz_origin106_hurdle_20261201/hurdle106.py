"""Small family-balanced kernel hurdle model and separately typed risks."""
from paths106 import *
import numpy as np,collections,math
CLASSES=np.arange(-2,3,dtype=float)
PRICE=.01
def score(r):return int(r["risk_score"]>1e-14)
class Hurdle:
    def __init__(self,rows,cfg,idx=()):
        assert rows and cfg["T"]>0 and cfg["alpha"]>0
        self.cfg=cfg;self.idx=tuple(idx)
        self.f=cfg["feature"];self.X=np.asarray([self.raw(r["X"],r["O"]) for r in rows],float)
        self.mu=self.X.mean(0);self.sd=self.X.std(0);self.sd[self.sd<1e-12]=1.
        self.X=(self.X-self.mu)/self.sd
        self.W=np.asarray([r["W"] for r in rows],int);assert np.isin(self.W,CLASSES).all()
        self.K=np.asarray([r["K"] for r in rows],float)
        n=collections.Counter(r["family"] for r in rows);self.fw=np.asarray([1/n[r["family"]] for r in rows],float)
        self.one=np.eye(5)[self.W+2];self.cg=float(self.fw@self.K/self.fw.sum())
        self.O=np.asarray([r["O"] for r in rows],float) if self.idx else None
    def raw(self,x,o=None):
        if self.idx and o is None:raise ValueError("required observation missing")
        return list(x[self.f])+([o[i] for i in self.idx] if self.idx else [])
    def weights(self,x,o=None):
        a=(np.asarray(self.raw(x,o),float)-self.mu)/self.sd
        d=np.mean((self.X-a)**2,axis=1)
        return self.fw*np.exp(-.5*d/self.cfg["T"])
    def predict(self,x,o=None):
        w=self.weights(x,o);n=w@self.one
        a=n+self.cfg["alpha"];A=a.sum();p=a/A
        cost=((w*self.K)@self.one+2*self.cg)/(n+2)
        u=CLASSES-PRICE*cost;mean=float(p@u)
        var=max(0.,float(p@(u*u))-mean*mean)/(A+1)
        risk=self.cfg["risk"]
        if risk=="MEAN":q=mean
        elif risk=="NET_LCB":q=mean-.5*math.sqrt(var)
        elif risk=="DIAG_LCB":q=mean-.5*math.sqrt(float((p*(1-p))@(u*u))/(A+1))
        elif risk=="ENTROPIC":
            z=-u/2.;zz=z.max();q=-2*float(zz+math.log(float(p@np.exp(z-zz))))
        else:raise ValueError(risk)
        return dict(p=p.tolist(),cost=cost.tolist(),mean=mean,risk_score=q,variance=var,weight_mass=float(w.sum()))
class Ridge:
    def __init__(self,rows):
        X=np.asarray([r["X"]["CORE"] for r in rows],float);self.mu=X.mean(0);self.sd=X.std(0);self.sd[self.sd<1e-12]=1.
        X=np.column_stack([np.ones(len(X)),(X-self.mu)/self.sd]);n=collections.Counter(r["family"] for r in rows);w=np.asarray([1/n[r["family"]] for r in rows]);Y=np.asarray([r["W"]-PRICE*r["K"] for r in rows]);pen=np.eye(X.shape[1])*8.;pen[0,0]=0
        self.beta=np.linalg.solve(X.T@(w[:,None]*X)+pen,X.T@(w*Y))
    def predict(self,x):
        v=float(np.r_[1.,(np.asarray(x["CORE"])-self.mu)/self.sd]@self.beta)
        return dict(mean=v,risk_score=v)
