#!/usr/bin/env python3
"""Independent finite checks for Origin100 theory. No game strength inference."""
from fractions import Fraction as F
from pathlib import Path
import hashlib, json, math, random
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
import sympy as sp

OUT=Path(__file__).resolve().parent
rng=random.Random(10020261201)
checks={}

d,wb,wr,nb,nr,k,a,A,B,C=sp.symbols('d wb wr nb nr k a A B C', real=True)
P=d*d*(wb*nr-wr*nb)+d*k*(wb-wr-nb-nr)-2*k*k
assert sp.expand((d*wb-k)*(d*nr+k)-(d*wr+k)*(d*nb+k)-P)==0
loss=a*a*A+(1-a)**2*B+2*a*(1-a)*C
assert sp.simplify(sp.diff(loss,a).subs(a,(B-C)/(A+B-2*C)))==0
checks['symbolic']={'guard_polynomial_residual':'0','memory_derivative_residual':'0'}

cases=certified=postcases=0
for n1 in range(7):
 for n2 in range(7):
  for w1 in range(-n1,n1+1):
   for w2 in range(-n2,n2+1):
    for delta in [F(1,4),F(1,2),F(1)]:
     kk=2
     L=(delta*w1-kk)/(delta*n1+kk)
     U=(delta*w2+kk)/(delta*n2+kk)
     p=delta*delta*(w1*n2-w2*n1)+delta*kk*(w1-w2-n1-n2)-2*kk*kk
     assert (L>=U)==(p>=0)
     cases+=1
     if L>=U:
      certified+=1
      for s1 in range(-kk,kk+1):
       for s2 in range(-kk,kk+1):
        assert (delta*w1+s1)/(delta*n1+kk)>=(delta*w2+s2)/(delta*n2+kk)
        postcases+=1
checks['discount_guard']={'rational_snapshots':cases,'certified_snapshots':certified,'bounded_future_pairs_checked':postcases,'deltas':['1/4','1/2','1'],'k':2,'n_range':[0,6]}

# Each bound must be clamped using its own action's fixed interval.
cc=0
for _ in range(3000):
 n1,n2=[rng.randrange(0,15) for _ in range(2)]
 w1,w2=F(rng.randrange(-n1,n1+1)),F(rng.randrange(-n2,n2+1))
 delta=rng.choice([F(1,4),F(1,2),F(1)])
 b1,b2=[sorted([F(rng.randrange(-4,5),4),F(rng.randrange(-4,5),4)]) for _ in range(2)]
 clamp=lambda x,bs:max(bs[0],min(bs[1],x))
 L=clamp((delta*w1-2)/(delta*n1+2),b1);U=clamp((delta*w2+2)/(delta*n2+2),b2)
 if L>=U:
  for s1 in range(-2,3):
   for s2 in range(-2,3):
    assert clamp((delta*w1+s1)/(delta*n1+2),b1)>=clamp((delta*w2+s2)/(delta*n2+2),b2)
    cc+=1
checks['action_specific_clamps']={'random_exact_snapshots':3000,'certified_future_pairs':cc}

mc=0
for _ in range(500):
 errors=[(F(rng.randrange(-8,9),4),F(rng.randrange(-8,9),4)) for j in range(8)]
 AA=sum(x*x for x,y in errors)/len(errors)
 BB=sum(y*y for x,y in errors)/len(errors)
 CC=sum(x*y for x,y in errors)/len(errors)
 DD=AA+BB-2*CC
 assert DD==sum((x-y)**2 for x,y in errors)/len(errors) and DD>=0
 n0=rng.randrange(1,25);kk=rng.randrange(1,5);cap=F(n0,n0+kk)
 opt=min(cap,max(F(0),(BB-CC)/DD)) if DD else F(0)
 lf=lambda alpha:alpha*alpha*AA+(1-alpha)**2*BB+2*alpha*(1-alpha)*CC
 for j in range(101): assert lf(opt)<=lf(cap*F(j,100));mc+=1
 if opt<1:
  dd=kk*opt/(n0*(1-opt));assert 0<=dd<=1 and dd*n0/(dd*n0+kk)==opt
checks['memory_mse']={'empirical_panels':500,'grid_comparisons':mc,'target':'same observed continuation payoff per predictor pair','independence_assumed':False}

max_res=max_regret_slack=0.0
for _ in range(5000):
 m=rng.randrange(2,12)
 pr=np.array([rng.random()+.01 for j in range(m)]);pr/=pr.sum()
 u=np.array([rng.uniform(-1,1) for j in range(m)])
 eps=rng.uniform(0,.2);uh=u+np.array([rng.uniform(-eps,eps) for j in range(m)])
 tau=rng.uniform(.02,2)
 logits=np.log(pr)+uh/tau;lm=max(logits);z=math.exp(lm)*np.exp(logits-lm).sum()
 star=np.exp(logits-lm);star/=star.sum()
 q=np.array([rng.random()+.01 for j in range(m)]);q/=q.sum()
 kl=lambda x,y:float(np.dot(x,np.log(x/y)))
 f=lambda x:float(np.dot(x,uh))-tau*kl(x,pr)
 res=abs(tau*math.log(z)-f(q)-tau*kl(q,star));max_res=max(max_res,res)
 assert res<1e-12
 best=int(np.argmax(u));upper=2*eps+tau*math.log(1/pr[best]);gap=float(u[best]-np.dot(star,u))
 assert gap<=upper+1e-12
checks['gibbs']={'random_panels':5000,'max_variational_identity_residual':max_res,'uniform_error_expected_regret_bound_passed':True}

eir=0.0
for mean in [-2.,-.5,0.,.5,2.]:
 for sd in [.1,.5,2.]:
  analytic=sd*math.exp(-.5*(abs(mean)/sd)**2)/math.sqrt(2*math.pi)-abs(mean)*ndtr(-abs(mean)/sd)
  integrand=lambda x:abs(mean+sd*x)*math.exp(-x*x/2)/math.sqrt(2*math.pi)
  numerical=(quad(integrand,-12,12,points=[-mean/sd] if abs(mean/sd)<12 else None,epsabs=1e-11)[0]-abs(mean))/2
  eir=max(eir,abs(analytic-numerical));assert abs(analytic-numerical)<1e-10
checks['gaussian_voi']={'panels':15,'max_quadrature_residual':eir,'sd_definition':'standard deviation of posterior mean gap before observing computation, not posterior uncertainty'}

max_ig_slack=-1e9;ir=0.0
for _ in range(2000):
 # finite correct joint model over latent theta and a computation outcome
 joint=np.array([[rng.random()+.01 for z in range(4)] for t in range(5)]);joint/=joint.sum()
 pt=joint.sum(axis=1);pz=joint.sum(axis=0);pay=np.array([[rng.uniform(-1,1) for t in range(5)] for arm in range(3)])
 old=max(pay@pt);new=sum(pz[z]*max(pay@(joint[:,z]/pz[z])) for z in range(4));voi=new-old
 info=float(np.sum(joint*np.log(joint/(pt[:,None]*pz[None,:]))))
 assert voi>=-1e-12 and voi<=math.sqrt(2*info)+1e-12
 max_ig_slack=max(max_ig_slack,voi-math.sqrt(2*info))
 # oracle predictive conditional mutual information versus misspecified models
 joint3=np.array([[[rng.random()+.01 for y in range(2)] for x2 in range(3)] for x1 in range(2)]);joint3/=joint3.sum()
 pxy=joint3.sum(axis=1);px=pxy.sum(axis=1);pf=joint3/joint3.sum(axis=2,keepdims=True);pb=pxy/px[:,None]
 hf=np.array([[[rng.random()+.1 for y in range(2)] for x2 in range(3)] for x1 in range(2)]);hf/=hf.sum(axis=2,keepdims=True)
 hb=np.array([[rng.random()+.1 for y in range(2)] for x1 in range(2)]);hb/=hb.sum(axis=1,keepdims=True)
 I=float(np.sum(joint3*np.log(pf/pb[:,None,:])))
 gf=float(np.sum(joint3*np.log(pf/hf)));gb=float(np.sum(pxy*np.log(pb/hb)))
 gain=float(np.sum(joint3*np.log(hf/hb[:,None,:])))
 res=abs(gain-(I-gf+gb));ir=max(ir,res);assert res<1e-12
checks['information']={'finite_joint_models':2000,'voi_minus_pinsker_upper_max':max_ig_slack,'predictive_integration_identity_residual':ir}

inputs={}
base=OUT.parents[1]/'handoff100'
# Resolve from workspace rather than assuming current directory.
base=Path('/workspace/scratch/1af264d9e784/handoff100')
for rel in ['01_Current_Paper/evidence/P02_THEOREM.md','01_Current_Paper/evidence/P04_THEOREM.md','01_Current_Paper/evidence/Q02_THEORY_AND_RESULTS.md','01_Current_Paper/evidence/Q03_REPORT.md','01_Current_Paper/main.tex']:
 p=base/rel;inputs[rel]=hashlib.sha256(p.read_bytes()).hexdigest()
out={'schema':1,'scope':'Origin100 mathematical identities; no new game-performance evidence','seed':10020261201,'checks':checks,'inputs':inputs,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/'THEORY_CHECKS100.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(checks,indent=2))
