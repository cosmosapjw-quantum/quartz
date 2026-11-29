"""Origin90 posterior and information-geometry primitives; no engine integration."""
import math

def posterior(alpha, net):
    if len(alpha)!=len(net) or not alpha or any(a<=0 or not math.isfinite(a) for a in alpha):
        raise ValueError("positive finite Dirichlet parameters and matching support required")
    if not all(math.isfinite(z) for z in net):raise ValueError("finite net utility support required")
    A=sum(alpha);p=[a/A for a in alpha]
    mean=sum(a*z for a,z in zip(p,net))
    predictive_variance=sum(a*(z-mean)**2 for a,z in zip(p,net))
    return dict(mass=A,p=p,mean=mean,predictive_variance=predictive_variance,
                mean_variance=predictive_variance/(A+1))

def cantelli_lower(alpha,net,tail=.05):
    if not 0<tail<1:raise ValueError("tail must be inside (0,1)")
    x=posterior(alpha,net)
    return x["mean"]-math.sqrt((1-tail)/tail*x["mean_variance"])

def expected_sample_value(alpha,net,mass=1.):
    """Value of one modeled outcome, mass=1 for an independent family unit.
    For fractional mass this is a generalized-posterior design score.
    It is not the VOC of one live MCTS simulation.
    """
    if not math.isfinite(mass) or mass<=0:raise ValueError("positive update mass required")
    x=posterior(alpha,net);A=x["mass"];m=x["mean"]
    ev=sum(p*max(0.,(A*m+mass*z)/(A+mass)) for p,z in zip(x["p"],net))-max(0.,m)
    if ev < -1e-12:raise ArithmeticError("violated posterior martingale convexity")
    return max(0.,ev)

def label_priority(alpha,net,estimated_calls,mass=1.):
    """TRAIN acquisition only; deterministic order uses (-priority, family_id, root_id)."""
    if estimated_calls<=0:raise ValueError("positive label acquisition cost required")
    return expected_sample_value(alpha,net,mass)/estimated_calls

def gibbs_rescue(mean_net,prior_rescue,temperature):
    """KL-regularized binary policy. Exact boundary priors preserve their support."""
    if not 0<=prior_rescue<=1 or temperature<=0:raise ValueError("invalid Bernoulli prior or temperature")
    if prior_rescue in (0.,1.):return prior_rescue
    ell=math.log(prior_rescue)-math.log1p(-prior_rescue)+mean_net/temperature
    return 1/(1+math.exp(-ell)) if ell>=0 else math.exp(ell)/(1+math.exp(ell))

def kl_worst_mean(alpha,net,radius,tolerance=1e-12):
    """min_q E_q[net] subject to KL(q||posterior_predictive_p)<=radius.
    Gibbs tilt is exact in form; 100 bisections define the numerical solve.
    Radius is a sensitivity parameter, not a posterior confidence level.
    """
    if radius<0 or not math.isfinite(radius):raise ValueError("finite nonnegative KL radius required")
    x=posterior(alpha,net);p=x["p"];zmin=min(net);shift=[z-zmin for z in net]
    if radius==0 or min(net)==max(net):
        return dict(mean=x["mean"],kl=0.,beta=0.,q=p)
    minmass=sum(a for a,z in zip(p,net) if z==zmin)
    if radius>=-math.log(minmass):
        q=[a/minmass if z==zmin else 0. for a,z in zip(p,net)]
        return dict(mean=zmin,kl=-math.log(minmass),beta=None,q=q)
    def at(beta):
        w=[a*math.exp(-beta*z) for a,z in zip(p,shift)];Z=sum(w);q=[a/Z for a in w]
        centered=sum(a*z for a,z in zip(q,shift))
        return dict(mean=zmin+centered,kl=-beta*centered-math.log(Z),beta=beta,q=q)
    lo=0.;hi=1.
    while at(hi)["kl"]<radius:
        hi*=2
        if not math.isfinite(hi):raise ArithmeticError("Gibbs bracketing overflow")
    for _ in range(100):
        mid=(lo+hi)/2;xmid=at(mid)
        if xmid["kl"]<radius:lo=mid
        else:hi=mid
    out=at(lo)
    if out["kl"]>radius+tolerance:raise ArithmeticError("KL constraint violated")
    return out

def selftest():
    assert expected_sample_value([1,1],[-1,1])>0
    assert expected_sample_value([1,1],[.1,1])==0
    assert posterior([1,1],[-1,1])["mean_variance"]==1/3
    assert cantelli_lower([1,1],[1,1])==1
    assert gibbs_rescue(1,0,1)==0 and gibbs_rescue(-1,1,1)==1
    assert abs(gibbs_rescue(0,.2,1)-.2)<1e-15
    r=kl_worst_mean([1,1],[-1,1],.1)
    assert r["mean"]<0 and abs(r["kl"]-.1)<1e-12
    assert kl_worst_mean([1,1],[-1,1],1)["mean"]==-1
    assert kl_worst_mean([1,1],[-1,1],0)["mean"]==0
    # Independent binary-grid minimization at fixed tolerance.
    feasible=[]
    for k in range(1,100000):
        q=k/100000;kl=q*math.log(2*q)+(1-q)*math.log(2*(1-q))
        if kl<=.1:feasible.append(1-2*q)
    grid=min(feasible)
    assert abs(r["mean"]-grid)<2.1e-5
    return dict(status="PASS",kl_radius=.1,gibbs_minimum=r["mean"],binary_grid_minimum=grid,
                binary_grid_points=99999,posterior_evsi=expected_sample_value([1,1],[-1,1]))

if __name__=="__main__":
    import json
    print(json.dumps(selftest(),indent=2))
