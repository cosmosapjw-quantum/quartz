#!/usr/bin/env python3
"""Independent, bounded R6 fixtures; writes only this review directory."""
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
from fractions import Fraction as F
import sys
sys.dont_write_bytecode = True
import numpy as np
import sympy as s
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parent
KERNEL = ROOT.parent / 'theory/theory94_kernel.py'
spec = importlib.util.spec_from_file_location('reviewed_kernel94', KERNEL)
k = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = k
spec.loader.exec_module(k)
records = []

def record(name, okay, evidence_kind, **extra):
    records.append(dict(name=name, passed=bool(okay), evidence_kind=evidence_kind, **extra))

# Epistemic covariance and predictive covariance differ by the observation noise.
S=s.Matrix([[4,2],[2,9]]); v=s.Matrix([1,-s.Rational(1,3)]); h=s.Rational(1,5)
mean_var=(v.T*(h*S)*v)[0]; predictive_var=(v.T*((1+h)*S)*v)[0]
record('mean_posterior_not_predictive',mean_var==s.Rational(11,15) and predictive_var==s.Rational(22,5),
       'exact_finite_checked',mean_variance=str(mean_var),predictive_variance=str(predictive_var))

# Enumerate deterministic policies exactly. The mixed optimum is an analytic LP vertex.
A=((F(1,2),F(-1,2)),(F(-1,20),F(1,10)))
binary={str(p):min(sum(a*x for a,x in zip(row,p)) for row in A)
        for p in itertools.product((F(0),F(1)),repeat=2)}
pm=(F(1),F(11,12)); vals=[sum(a*x for a,x in zip(row,pm)) for row in A]
alpha=(F(1,6),F(5,6)); dual=sum(max(F(0),sum(alpha[l]*A[l][i] for l in range(2))) for i in range(2))
record('common_law_deterministic_and_randomized_optima',max(binary.values())==0 and vals==[F(1,24)]*2 and dual==F(1,24),
       'exact_finite_checked',binary_values={a:str(b) for a,b in binary.items()},randomized_value=str(vals[0]),dual_value=str(dual))

# A singular observation with a duplicate linear combination; exact support is retained.
G=s.Matrix([[1,0],[0,1],[1,1]]); S=G*G.T; C=s.Matrix([[1,-2]])*G.T; T=s.Matrix([[0,1,0]])
full=(C*S.pinv()*C.T)[0]; compressed=(C*T.T*(T*S*T.T).pinv()*T*C.T)[0]
record('singular_Gaussian_exact_projection',full==5 and compressed==4,'exact_finite_checked',
       full=str(full),compressed=str(compressed),lost=str(full-compressed))
numeric=k.contrast_projection([[5]],np.array(S,dtype=float),np.array(C,dtype=float),[[0,1,0]],[1])
record('singular_Gaussian_kernel_projection',abs(numeric['lost_net_innovation']-1)<1e-12,'implementation_checked',result=numeric)

# Exact Gram representation proves this scaled covariance is PSD, without a float PSD test.
eps=s.Rational(1,10**8); G=s.Matrix([[0,1],[1,0],[0,eps]])
joint=G*G.T; S=joint[1:,1:]; C=joint[:1,1:]; T=s.Matrix([[0,1]])
loss=(C*S.pinv()*C.T-C*T.T*(T*S*T.T).pinv()*T*C.T)[0]
try:
    result=k.contrast_projection([[1]],[[1,0],[0,1e-16]],[[0,1e-8]],[[0,1]],[1])
    error=None
except Exception as exc:
    result=None;error=type(exc).__name__+': '+str(exc)
record('scaled_valid_support',loss==0 and result is not None and abs(result['lost_net_innovation'])<1e-12,
       'exact_fixture_and_implementation_checked',exact_loss=str(loss),observed=result,error=error)

# A zero-variance observable cannot have a nonzero cross covariance.
det=s.det(s.Matrix([[1,s.Rational(1,100000)],[s.Rational(1,100000),0]]))
try:
    result=k.contrast_projection([[1]],[[0]],[[1e-5]],[[1]],[1]); rejected=False; error=None
except ValueError as exc:
    result=None; rejected=True; error=str(exc)
record('invalid_singular_support_rejected',det<0 and rejected,'exact_fixture_and_implementation_checked',
       exact_principal_determinant=str(det),observed=result,error=error)

# KG is the integral of a positive improvement; compare a fresh, non-grid fixture.
delta=3/8; tau=13/16
direct=quad(lambda x:max(delta+tau*x,0)*np.exp(-x*x/2)/np.sqrt(2*np.pi),-np.inf,np.inf,
            epsabs=1e-12,epsrel=1e-12,points=None)[0]-max(delta,0)
computed=k.stable_two_action_kg(delta,tau)
record('KG_independent_positive_part_integral',abs(direct-computed)<1e-11,'numerically_checked',
       integral=direct,computed=computed,absolute_error=abs(direct-computed))

# Same move with changed carry-over can reduce future calls even when A=0.
actual=F(0)-F(1,100)*F(-3)-F(1,100)*F(1)
naive=k.hurdle_advantage(F(0),F(0),F(1),F(1,100))
record('action_equality_requires_equal_continuation_state',actual==F(1,50) and naive==F(-1,100),
       'exact_finite_checked',same_action_carryover_gain=str(actual),inapplicable_change_only_formula=str(naive))

# Finite Gibbs variational identity: Q differs from the adversarial tilted law.
beta=s.log(2); p=(s.Rational(1,3),s.Rational(2,3)); z=(-1,2); q=(s.Rational(1,2),s.Rational(1,2))
Z=sum(pi*s.exp(-beta*zi) for pi,zi in zip(p,z)); qs=[s.simplify(pi*s.exp(-beta*zi)/Z) for pi,zi in zip(p,z)]
rho=-s.log(Z)/beta
left=sum(qi*zi for qi,zi in zip(q,z))+sum(qi*s.log(qi/pi) for qi,pi in zip(q,p))/beta
right=rho+sum(qi*s.log(qi/qi_star) for qi,qi_star in zip(q,qs))/beta
record('finite_Gibbs_variational_identity',s.simplify(s.expand_log(left-right,force=True))==0,'exact_finite_checked',
       tilted=[str(x) for x in qs],certainty_equivalent=str(rho))
if hasattr(k,'entropic_certainty_equivalent'):
    out=k.entropic_certainty_equivalent([.5,.5],[0,2],1e-20)
    record('entropic_small_beta_limit',abs(out['certainty_equivalent']-1)<1e-13,
           'implementation_checked',beta=1e-20,result=out,expected_float=1.0)
    zero=k.entropic_certainty_equivalent([0,.5,.5],[-1e6,0,2],1.0)
    expected=1-np.log(np.cosh(1.0))
    record('entropic_zero_mass_support',zero['tilted_probability'][0]==0 and abs(zero['certainty_equivalent']-expected)<1e-13,
           'implementation_checked',result=zero,expected=expected)

out={'schema':'origin94-independent-R6-checks/v1','scope':'selected finite checks and implementation fixtures; no universal theorem proof by test',
     'kernel_sha256':hashlib.sha256(KERNEL.read_bytes()).hexdigest(),
     'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
     'named_checks':len(records),'passed':sum(r['passed'] for r in records),'failed':sum(not r['passed'] for r in records),
     'records':records}
dest=ROOT/'REVIEW94_CHECKS.json';dest.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'output':str(dest),'passed':out['passed'],'failed':out['failed'],'kernel_sha256':out['kernel_sha256']}))
