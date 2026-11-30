#!/usr/bin/env python3
"""New exact/float checks for the Origin94 derivations, independent of ZIP scripts."""
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path
import platform

import numpy as np
import sympy as sp
from scipy.integrate import quad

from theory94_kernel import (Outcome, contrast_projection, finite_bellman,
    finite_connection_bound, hurdle_advantage, posterior_law,
    selection_corrected_probability, stable_two_action_kg,
    posterior_net_lower,robust_retention,entropic_certainty_equivalent)

records = []
def record(name, condition, **details):
    assert condition, (name, details)
    records.append({"name":name, "passed":True, **details})


# New exact change-event expectation/variance fixtures with coupled root cost.
# rows = probability, change, downstream net contrast, incremental physical calls
fixtures = 0
for pnum, gap, c0, c1, price in itertools.product(range(6),range(-2,3),
                                                range(3),range(3),(F(0),F(1,100),F(1,3))):
    p=F(pnum,5)
    rows=[(1-p,0,F(0),F(c0)),(p,1,F(gap),F(c1))]
    direct=sum(q*(a*l-price*d) for q,a,l,d in rows)
    c=(1-p)*c0+p*c1
    h=hurdle_advantage(p,F(gap),c,price)
    assert direct==h
    direct_var=sum(q*(a*l-price*d-direct)**2 for q,a,l,d in rows)
    lvar=F(0)
    costvar=(1-p)*(c0-c)**2+p*(c1-c)**2
    cov=p*gap*c1-p*gap*c
    formula=p*lvar+p*(1-p)*gap**2+price**2*costvar-2*price*cov
    assert direct_var==formula
    fixtures += 1
record("change_event_expectation_and_covariance",True,exact_cases=fixtures)
record("no_change_still_pays_root_cost",hurdle_advantage(F(0),F(100),F(7),F(1,100))==F(-7,100))
record("changed_gain_can_still_fail_cost",hurdle_advantage(F(1,100),F(1),F(2),F(1,100))==F(-1,100))

# Unknown enrichment must not be treated as natural event probability.
corrected=0
for p,r1,r0 in itertools.product([F(i,10) for i in range(11)],
                                [F(1,10),F(1,2),F(1)],[F(1,10),F(1,2),F(1)]):
    q=p*r1/(p*r1+(1-p)*r0)
    assert selection_corrected_probability(q,r1,r0)==p
    corrected+=1
record("known_enrichment_inverse",True,exact_cases=corrected)
try:
    selection_corrected_probability(F(1,2),F(1),F(0))
    raise AssertionError("unknown support accepted")
except ValueError:
    record("positivity_required_for_enrichment",True)

# Covariance cannot be dropped: two joint models have identical marginal vars.
price=F(1,10)
vplus=F(1)+price**2*100-2*price*10
vminus=F(1)+price**2*100+2*price*10
record("joint_payoff_cost_covariance_changes_net_variance",vplus==0 and vminus==4,
       positive_covariance_variance=str(vplus),negative_covariance_variance=str(vminus))

# Supplied joint Gaussian model: Y=(X+epsX,Z+epsZ), D=(X+Z,X-Z).
D=np.array([[2.,0.],[0.,2.]])
S=np.diag([2.,2.])
C=np.array([[1.,1.],[1.,-1.]])
good=contrast_projection(D,S,C,[[0.,1.]],[1.,-1.])
bad=contrast_projection(D,S,C,[[1.,0.]],[1.,-1.])
record("contrast_relevant_quotient_loss_zero",abs(good["lost_net_innovation"])<1e-12)
record("common_mode_quotient_loses_decision_information",abs(bad["lost_net_innovation"]-2)<1e-12)
record("exact_contrast_KG_bound",abs(bad["kg_loss_bound"]-1/np.sqrt(np.pi))<1e-12)
try:
    contrast_projection([[1]],[[1]],[[2]],[[1]],[1])
    raise AssertionError("nonjoint covariance accepted")
except ValueError:
    record("invalid_common_joint_covariance_rejected",True)
dup=contrast_projection([[1]],[[2,2],[2,2]],[[1,1]],[[1,0]],[1])
record("duplicate_has_zero_additional_innovation",abs(dup["lost_net_innovation"])<1e-12)
mixed=contrast_projection([[1]],[[1,0],[0,1e-16]],[[0,1e-8]],[[0,1]],[1])
record("mixed_units_common_support_regression",mixed["lost_net_innovation"]<1e-24
       and abs(mixed["tau_full"]-1)<1e-12 and abs(mixed["tau_compressed"]-1)<1e-12)
try:
    contrast_projection([[1]],[[0]],[[1e-5]],[[1]],[1])
    raise AssertionError("impossible zero-variance cross covariance accepted")
except ValueError:
    record("zero_variance_support_violation_rejected",True)

# Stable KG versus direct nonnegative integrals and the proved compression bound.
kgcases=0
max_rel=0.
for d,t in itertools.product((0.,0.01,0.5,2.,8.,16.,30.),(0.1,1.,4.)):
    got=stable_two_action_kg(d,t)
    z=abs(d)/t
    if z < 37:
        direct=t*quad(lambda u:u*np.exp(-.5*(z+u)**2)/np.sqrt(2*np.pi),0,np.inf,
                      epsabs=1e-250,epsrel=1e-10)[0]
        rel=abs(got-direct)/max(direct,1e-250)
        assert rel<2e-9,(d,t,got,direct,rel)
        max_rel=max(max_rel,rel)
    assert got>=0
    kgcases+=1
record("stable_KG_nonnegative_integral_comparison",True,float_cases=kgcases,max_relative_error=max_rel)
boundcases=0
for d,tf,tc in itertools.product(np.linspace(-2,2,17),[.1,.3,1,3],[0,.05,.1]):
    if tc>tf: continue
    loss=stable_two_action_kg(float(d),tf)-stable_two_action_kg(float(d),tc)
    bound=np.sqrt((tf*tf-tc*tc)/(2*np.pi))
    assert -1e-12<=loss<=bound+1e-12
    boundcases+=1
record("KG_compression_bound_grid",True,float_cases=boundcases)

# Common-law posterior update is executable and affects control.
b0=(F(1,2),F(1,2))
bplus=posterior_law(b0,(F(3,4),F(1,4)))
bminus=posterior_law(b0,(F(1,4),F(3,4)))
def stops(stage,b):
    return {"plus":b[0]-b[1],"minus":b[1]-b[0]}
def acquisitions(stage,b):
    return {"probe":[Outcome(F(1,2),bplus,F(1)),Outcome(F(1,2),bminus,F(1))]}
value,cache,decisions=finite_bellman(1,b0,stops,acquisitions,F(1,10))
record("common_law_belief_Bellman",value==F(2,5) and decisions[(0,b0)]=="probe",
       exact_value=str(value),posterior_plus=[str(x) for x in bplus])
forget,_,_=finite_bellman(1,b0,stops,lambda j,b:{"probe":[Outcome(F(1),b0,F(1))]},F(1,10))
record("discarding_posterior_witness_loses_option_value",forget==0 and value-forget==F(2,5))

# Nonlinear backward closure; agreement on separate means does not protect max.
P=(F(1,2),F(0),F(1,2));Q=(F(0),F(1),F(0))
f=(F(0),F(1,2),F(1));g=tuple(reversed(f))
expect=lambda p,v:sum(x*y for x,y in zip(p,v))
record("linear_observables_not_max_closed",expect(P,f)==expect(Q,f) and expect(P,g)==expect(Q,g)
       and expect(P,tuple(map(max,f,g)))-expect(Q,tuple(map(max,f,g)))==F(1,2))
record("unknown_connection_error_not_zero",finite_connection_bound([0,None],[0]) is None)
record("connection_error_recurrence",finite_connection_bound([F(1,10),F(1,20),F(1,50)],
       [F(1,5),F(1,20)])==(F(27,100),F(7,100),F(1,50)))

# Exact finite occupancy identity and exact defect bound.
# rho: root->x, x terminal mean0; pi: root->y, y terminal mean -9/10.
# rho terminal y=1/10; pi terminal x=1/10.
adv_root=F(1,10);adv_x=F(1,10);adv_y=F(-1)
true=F(-9,10)
under_candidate=adv_root+adv_y
under_reference=adv_root+adv_x
tv=F(1,2);span=F(11,10);H=2
record("candidate_occupancy_performance_difference",true==under_candidate)
record("reference_occupancy_can_reverse_sign",under_reference==F(1,5) and true<0)
record("occupancy_defect_bound_sharp",abs(true-under_reference)==H*tv*span)

# Symbolic total variance / product error decomposition identity.
p,m,l,v,c,d2,ld=sp.symbols("p m l v c d2 ld",real=True)
formula=sp.expand(p*(v+m*m)-p*p*m*m+l*l*(d2-c*c)-2*l*(p*ld-p*m*c))
target=p*v+p*(1-p)*m*m+l*l*(d2-c*c)-2*l*p*(ld-m*c)
record("symbolic_hurdle_variance_identity",sp.simplify(formula-target)==0)

# Mean-posterior risk: correlation reverses decision despite identical marginals.
pos=posterior_net_lower(.2,0,[[1,10],[10,100]],.1,.5)
neg=posterior_net_lower(.2,0,[[1,-10],[-10,100]],.1,.5)
record("net_mean_risk_preserves_covariance",abs(pos["mean_variance"])<1e-12 and
       abs(neg["mean_variance"]-4)<1e-12 and pos["lower"]>0 and neg["lower"]<0)
lp=robust_retention([[.15,-.05],[-.05,.15]])
record("common_law_LP_positive_value",abs(lp["primal"]-.1)<1e-12 and abs(lp["duality_gap"])<1e-12)
rect=robust_retention([[-.05,-.05]])
record("rectangular_enlargement_changes_problem",abs(rect["primal"])<1e-12)
fractional=robust_retention([[.5,-.5],[-.05,.1]])
binary=max(min(np.array([[.5,-.5],[-.05,.1]])@np.array(p)) for p in itertools.product([0,1],repeat=2))
record("randomized_and_deterministic_retention_classes_differ",abs(fractional["primal"]-1/24)<1e-12
       and abs(binary)<1e-12,randomized_value=fractional["primal"],deterministic_value=float(binary))

beta=sp.log(2); pp=[sp.Rational(1,3),sp.Rational(2,3)];zz=[-1,2]
normal=sum(p*sp.exp(-beta*z) for p,z in zip(pp,zz))
tilted=[sp.simplify(p*sp.exp(-beta*z)/normal) for p,z in zip(pp,zz)]
qq=[sp.Rational(1,2),sp.Rational(1,2)]
kl=lambda q,p:sum(qi*sp.log(qi/pi) for qi,pi in zip(q,p))
rho=-sp.log(normal)/beta
identity=sum(q*z for q,z in zip(qq,zz))+kl(qq,pp)/beta-rho-kl(qq,tilted)/beta
record("Gibbs_variational_identity_exact",sp.simplify(sp.expand_log(identity,force=True))==0
       and tilted==[sp.Rational(4,5),sp.Rational(1,5)])
ec=entropic_certainty_equivalent([1/3,2/3],[-1,2],float(beta))
record("finite_entropic_native_form",abs(ec["certainty_equivalent"]-float(rho))<1e-12
       and np.max(np.abs(np.array(ec["tilted_probability"])-[.8,.2]))<1e-12)
mu,var,b=sp.symbols("mu var b",real=True,positive=True)
normal_mgf=sp.exp(-b*mu+b*b*var/2)
record("Gaussian_entropic_joint_variance",sp.simplify(-sp.log(normal_mgf)/b-(mu-b*var/2))==0)
record("entropic_zero_temperature_parameter_limit",entropic_certainty_equivalent([.3,.7],[-2,1],0)["certainty_equivalent"]==float(np.dot([.3,.7],[-2,1])))
record("entropic_tiny_beta_limit_regression",all(abs(entropic_certainty_equivalent([.5,.5],[0,2],b)["certainty_equivalent"]-1)<2e-15 for b in [1e-20,1e-16]))

output={"schema":"origin94-theory-checks/v1","status":"pass_scoped",
        "scope":"new exact finite and numerical reference checks; no fitted posterior or game claim",
        "python":platform.python_version(),"numpy":np.__version__,"sympy":sp.__version__,
        "records":records,"named_records":len(records),
        "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "kernel_sha256":hashlib.sha256(Path(__file__).with_name("theory94_kernel.py").read_bytes()).hexdigest()}
dest=Path(__file__).with_name("THEORY94_CHECKS.json")
dest.write_text(json.dumps(output,indent=2)+"\n")
print(json.dumps({"status":output["status"],"named_records":len(records),"output":str(dest)}))
