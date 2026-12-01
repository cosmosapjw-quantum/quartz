"""A single normalized joint atom distribution: exact conditional tower in the model."""
from paths107 import *
import numpy as np, math, collections, statistics as st
import data106
from fit106 import folds,without
class Finite:
    def __init__(self,rows,feat="CORE",T=2.):
        assert rows and T>0
        self.T=T;self.feat=feat;self.rows=rows
        X=np.array([r["X"][feat] for r in rows],float);self.mu=X.mean(0);self.sd=X.std(0);self.sd[self.sd<1e-12]=1.;self.X=(X-self.mu)/self.sd
        self.O=np.array([r["O"] for r in rows],float);self.cuts=np.median(self.O,axis=0);self.bits=self.O>self.cuts
        self.D=np.array([r["W"]-.01*r["K"] for r in rows])
        self.W=np.array([r["W"] for r in rows]);n=collections.Counter(r["family"] for r in rows);self.fw=np.array([1/n[r["family"]] for r in rows])
    def weights(self,x):
        z=(np.array(x[self.feat])-self.mu)/self.sd
        e=-.5*np.mean((self.X-z)**2,axis=1)/self.T;e-=e.max()
        w=self.fw*np.exp(e);return w/w.sum()
    def partition(self,w,idx):
        cells={}
        for i,row in enumerate(self.bits):
            key=tuple(bool(row[k]) for k in idx);cells.setdefault(key,[]).append(i)
        tab={}
        for key,ii in cells.items():
            mass=float(w[ii].sum())
            if mass==0:continue
            tab[key]=(mass,float(w[ii]@self.D[ii]/mass))
        mean=float(w@self.D);tower=sum(p*m for p,m in tab.values())
        assert abs(sum(p for p,m in tab.values())-1)<1e-12 and abs(tower-mean)<1e-12
        G=sum(p*max(m,0.) for p,m in tab.values())-max(mean,0.)
        upper=.5*(float(w@abs(self.D))-abs(mean))
        assert -1e-12<=G<=upper+1e-12
        H=-sum(p*math.log(p) for p,m in tab.values())
        return dict(mean=mean,cells=tab,EVSI=max(0.,G),tower_error=tower-mean,entropy=H,upper=upper)
    def posterior(self,t,o,idx):
        key=tuple(bool(o[k]>self.cuts[k]) for k in idx)
        return (t["cells"][key][1],True) if key in t["cells"] else (t["mean"],False)
def main():
    _,rows=data106.load();assert len(rows)==93
    out=[];M={"O1":(0,1),"O2":(2,3),"JOINT":(0,1,2,3)}
    for fold,test in enumerate(folds(rows)):
        tr=without(rows,test);model=Finite(tr)
        assert len(tr)==62 and len(test)==31
        for r in test:
            w=model.weights(r["X"]);z={k:model.partition(w,ii) for k,ii in M.items()}
            assert z["JOINT"]["EVSI"]+1e-12>=max(z["O1"]["EVSI"],z["O2"]["EVSI"])
            for k,ii in M.items():
                p=z[k];post,support=model.posterior(p,r["O"],ii)
                m=p["mean"];b=int(m>1e-14);a=int(post>1e-14);cost=.02 if k=="O1" else .04;buy=int(p["EVSI"]>cost)
                D0=r["W"]-.01*r["K"]
                out.append(dict(family=r["family"],seed=r["seed"],h=r["h"],fold=fold,mode=k,D=D0,mean=m,post=post,free=b,action=a,buy=buy,supported=support,EVSI=p["EVSI"],upper=p["upper"],tower_error=p["tower_error"],entropy=p["entropy"],synergy=z["JOINT"]["EVSI"]-z["O1"]["EVSI"]-z["O2"]["EVSI"],fixed_delta=D0*(a-b)-cost,gated_delta=buy*(D0*(a-b)-cost),free_vs_b=D0*b,gated_vs_b=D0*b+buy*(D0*(a-b)-cost),fixed_payoff=r["W"]*(a-b),mse_free=(D0-m)**2,mse_post=(D0-post)**2))
    summary={}
    for k in M:
        v=[r for r in out if r["mode"]==k]
        summary[k]={q:st.mean(r[q] for r in v) for q in ("EVSI","upper","entropy","synergy","fixed_delta","gated_delta","free_vs_b","gated_vs_b","fixed_payoff","mse_free","mse_post")}
        summary[k].update(buys=sum(r["buy"] for r in v),switches=sum(r["free"]!=r["action"] for r in v),unsupported=sum(not r["supported"] for r in v),max_tower_error=max(abs(r["tower_error"]) for r in v),n=len(v))
    write(RUN/"POSTERIOR_OOF107.json",out)
    write(D/"POSTERIOR107.json",dict(modes=summary,scope="Historical 93 families; exact coherence for finite kernel table, not population guarantee. Fixed costs .02/.04, no new strength credit, no tuning."))
    print("POSTERIOR107",summary,flush=True)
if __name__=="__main__":main()
