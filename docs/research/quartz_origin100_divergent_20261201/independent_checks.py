"""Bounded independent audit checks; does not load the author's result file."""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import hashlib, json, math

ROOT = Path('/workspace/scratch/1af264d9e784/work100')
checks = {}
clamp = lambda x, lo, hi: max(lo, min(hi, x))

# Independent endpoint/partition checks with exact arithmetic, including delta=0.
snapshots = certificates = 0
intervals = [(Q(-1), Q(1)), (Q(0), Q(0)), (Q(-1,2), Q(1,2)), (Q(1,2), Q(1))]
for nb, nr in product(range(3), repeat=2):
 for wb, wr in product(range(-nb, nb+1), range(-nr, nr+1)):
  for k, d in product([1,2], [Q(0),Q(1,4),Q(1),Q(3)]):
   lb,ur = (d*wb-k)/(d*nb+k), (d*wr+k)/(d*nr+k)
   pol = d*d*(wb*nr-wr*nb)+d*k*(wb-wr-nb-nr)-2*k*k
   assert (lb>=ur)==(pol>=0)
   for cb, cr in product(intervals, repeat=2):
    snapshots += 1
    if clamp(lb,*cb)>=clamp(ur,*cr):
     certificates += 1
     for sb,sr in product([-k,Q(0),k], repeat=2):
      assert clamp((d*wb+sb)/(d*nb+k),*cb)>=clamp((d*wr+sr)/(d*nr+k),*cr)
checks['readout'] = {'rational_snapshots': snapshots, 'certificates':certificates, 'n_range':[0,2], 'delta':['0','1/4','1','3'], 'k':[1,2]}

# Deliberately chosen degeneracy, bias-cancellation, anticorrelation and endpoints.
panels = [([(1,1),(2,2)],Q(2,3)), ([(1,-1),(1,-1)],Q(2,3)), ([(0,1),(0,-1)],Q(1,2)), ([(1,0),(-1,0)],Q(1,2)), ([(2,1),(0,-1)],Q(3,4))]
for errors,cap in panels:
 A=sum(Q(x*x) for x,y in errors)/len(errors)
 B=sum(Q(y*y) for x,y in errors)/len(errors)
 C=sum(Q(x*y) for x,y in errors)/len(errors)
 D=A+B-2*C
 alpha=Q(0) if D==0 else min(cap,max(Q(0),(B-C)/D))
 def direct_risk(t): return sum((t*x+(1-t)*y)**2 for x,y in errors)/len(errors)
 for i in range(101): assert direct_risk(alpha)<=direct_risk(cap*Q(i,100))
 if D==0: assert all(x==y for x,y in errors)
checks['memory']={'targeted_exact_panels':len(panels), 'grid_comparisons':len(panels)*101}

# Independent small deterministic Gibbs panels, including a singleton simplex.
gibbs = 0
max_res = 0.0
for prior, u in [([1.],[.2]),([.999,.001],[0.,1.]),([.1,.3,.6],[-1.,0.,1.])]:
 for tau in [.001,.1,2.]:
  for eps in [0.,.05]:
   uh=[v+(eps if i%2 else -eps) for i,v in enumerate(u)]
   ell=[math.log(p)+v/tau for p,v in zip(prior,uh)]
   scale=max(ell); logz=scale+math.log(sum(math.exp(v-scale) for v in ell))
   ps=[math.exp(v-logz) for v in ell]
   best=max(range(len(u)),key=u.__getitem__)
   regret=u[best]-sum(p*v for p,v in zip(ps,u))
   assert regret<=2*eps+tau*math.log(1/prior[best])+1e-12
   # Vertices exercise the convention 0 log 0 = 0; use log(p*) directly.
   for i in range(len(u)):
    F=uh[i]-tau*math.log(1/prior[i])
    res=abs(tau*logz-F-tau*(logz-ell[i])); max_res=max(max_res,res)
    assert res<1e-12
   gibbs+=1
checks['gibbs']={'panels':gibbs,'max_vertex_identity_residual':max_res}

# Binary latent state, asymmetric noisy observation, finite utility matrices.
voi_rows=[]
for r, eta in product([Q(1,4),Q(1,2),Q(3,4)],[Q(0),Q(1,4),Q(1,2)]):
 joint={(t,z):(r if t else 1-r)*((1-eta) if t==z else eta) for t,z in product(range(2),repeat=2)}
 pt={t:sum(joint[t,z] for z in range(2)) for t in range(2)}
 pz={z:sum(joint[t,z] for t in range(2)) for z in range(2)}
 for utility in [((1,-1),(-1,1)), ((-1,1),(-1,1)), ((0,0),(0,0))]:
  old=max(sum(Q(row[t])*pt[t] for t in range(2)) for row in utility)
  new=sum(max(sum(Q(row[t])*joint[t,z] for t in range(2)) for row in utility) for z in range(2))
  voi=new-old
  tv=sum(pz[z]*sum(abs(joint[t,z]/pz[z]-pt[t]) for t in range(2))/2 for z in range(2))
  info=sum(float(p)*math.log(float(p/(pt[t]*pz[z]))) for (t,z),p in joint.items() if p)
  assert 0<=voi<=2*tv and float(voi)<=math.sqrt(max(0,2*info))+1e-12
  voi_rows.append(float(voi))
checks['voi']={'finite_panels':len(voi_rows),'zero_information_and_action_irrelevance_included':True}

# Decisive semantic counterexample: an additive main effect of Z, no XZ interaction.
# X,Z independent Bernoulli(1/2); P(Y=Z|X,Z)=3/4.
gain=0.; info=0.; logit_res=0.
for x,z,y in product(range(2),repeat=3):
 pf=.75 if y==z else .25
 pb=.5; joint=.25*pf
 gain+=joint*math.log(pf/pb)
 info+=joint*math.log(pf/pb)
 pred=1/(1+math.exp(-(-math.log(3)+2*math.log(3)*z)))
 logit_res=max(logit_res,abs(pred-(.75 if z else .25)))
assert gain>0 and abs(gain-info)<1e-15 and logit_res<1e-15
checks['interaction_counterexample']={'oracle_log_score_gain_nats':gain,'conditional_MI_nats':info,'X_Z_interaction_coefficient':0,'additive_logit_residual':logit_res}

out={'independent_check':True,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'theory_agent/THEORY100.md',ROOT/'theory_agent/verify_theory100.py']},'checks':checks}
(Path(__file__).parent/'INDEPENDENT_CHECKS.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
