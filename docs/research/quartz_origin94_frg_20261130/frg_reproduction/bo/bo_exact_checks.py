#!/usr/bin/env python3
"""Exact finite evidence for the declared BO/FRG prelude; no actual Quartz run."""
import argparse
import itertools
import json
from pathlib import Path
import platform
import sympy as s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    records = []

    def eq(a, b):
        if isinstance(a, s.MatrixBase) or isinstance(b, s.MatrixBase):
            return (s.Matrix(a) - s.Matrix(b)).applyfunc(s.simplify) == s.zeros(*s.Matrix(a).shape)
        return s.simplify(a - b) == 0

    def record(name, condition, actual):
        passed = bool(condition)
        records.append({"name": name, "passed": passed, "actual": str(actual)})
        if not passed:
            raise AssertionError(name + ": " + str(actual))

    def psd(m):
        # For these finite rational symmetric matrices: all principal minors >=0.
        if m != m.T:
            return False
        for k in range(1, m.rows + 1):
            for ix in itertools.combinations(range(m.rows), k):
                if not bool(m.extract(ix, ix).det() >= 0):
                    return False
        return True

    def innovation(c, cov):
        return s.simplify((c * cov.pinv() * c.T)[0])

    R = s.Rational
    # U=(X+Z,X-Z), independent X,Z and two independent unit-noise observations.
    su = 2 * s.eye(2)
    common = s.Matrix([1, 1])
    contrast = s.Matrix([1, -1])
    ell = s.Matrix([[1, -1]])
    for name, cross in [("common", common), ("contrast", contrast)]:
        joint = su.row_join(cross).col_join(cross.T.row_join(s.Matrix([[2]])))
        record(name + "_joint_covariance_psd", psd(joint), joint)
    tau_common_sq = s.simplify((ell * common)[0] ** 2 / 2)
    tau_contrast_sq = s.simplify((ell * contrast)[0] ** 2 / 2)
    record("common_probe_no_contrast_innovation", eq(tau_common_sq, 0), tau_common_sq)
    record("contrast_probe_innovation_two", eq(tau_contrast_sq, 2), tau_contrast_sq)
    pc = su - common * common.T / 2
    pd = su - contrast * contrast.T / 2
    ic = s.log(su.det() / pc.det()) / 2
    iz = s.log(su.det() / pd.det()) / 2
    record("equal_total_mutual_information", eq(ic, s.log(2)/2) and eq(iz, ic), (ic, iz))
    record("equal_posterior_marginal_variances", pc.diagonal() == pd.diagonal(), (pc, pd))
    record("different_posterior_contrast_variances",
           eq((ell*pc*ell.T)[0], 4) and eq((ell*pd*ell.T)[0], 2),
           ((ell*pc*ell.T)[0], (ell*pd*ell.T)[0]))
    z = s.symbols("z", real=True)
    phi = s.exp(-z*z/2) / s.sqrt(2*s.pi)
    integral = s.integrate(s.sqrt(2)*z*phi, (z, 0, s.oo))
    record("contrast_KG_exact_gaussian_integral", eq(integral, 1/s.sqrt(s.pi)), integral)

    # Current-target Gaussian quotient, including a singular observation covariance.
    S = 2*s.eye(2)
    C = s.Matrix([[0, 2]])
    full = innovation(C, S)
    for name, T, expected in [
        ("retain_contrast", s.Matrix([[0,1]]), 2),
        ("retain_common", s.Matrix([[1,0]]), 0),
        ("sum_observations", s.Matrix([[1,1]]), 1),
    ]:
        part = innovation(C*T.T, T*S*T.T)
        record(name+"_projected_innovation", eq(part, expected), part)
        lost = s.simplify(full-part)
        Rmap = C*S.pinv()-C*T.T*(T*S*T.T).pinv()*T
        record(name+"_lost_covariance_identity",
               eq((Rmap*S*Rmap.T)[0], lost) and bool(lost >= 0), lost)
    # Y=(X,X,Z), D=2Z, exactly duplicated first coordinate.
    Ss = s.Matrix([[1,1,0],[1,1,0],[0,0,1]])
    Cs = s.Matrix([[0,0,2]])
    Ts = s.Matrix([[0,0,1]])
    record("singular_observation_support_rank", Ss.rank() == 2 and psd(Ss), Ss.rank())
    record("singular_safe_compression",
           eq(innovation(Cs,Ss),4) and eq(innovation(Cs*Ts.T,Ts*Ss*Ts.T),4),
           (innovation(Cs,Ss),innovation(Cs*Ts.T,Ts*Ss*Ts.T)))
    record("singular_kernel_annihilation", Cs*s.Matrix([1,-1,0]) == s.zeros(1,1),
           Cs*s.Matrix([1,-1,0]))
    x0,x1 = s.symbols("x0 x1", real=True)
    y=s.Matrix([x0,x0,x1])
    mf=Cs*Ss.pinv()*y
    mt=Cs*Ts.T*(Ts*Ss*Ts.T).pinv()*Ts*y
    record("singular_conditional_mean_equality_on_support", eq(mf,mt), (mf,mt))

    # Symbolic derivative identities establish the constants actually used in B8/B9.
    d,t = s.symbols("d t", positive=True)
    F=t*s.exp(-d*d/(2*t*t))/s.sqrt(2*s.pi)-d*s.erfc(d/(s.sqrt(2)*t))/2
    record("KG_gap_derivative", eq(s.diff(F,d),-s.erfc(d/(s.sqrt(2)*t))/2), s.diff(F,d))
    record("KG_innovation_derivative",
           eq(s.diff(F,t),s.exp(-d*d/(2*t*t))/s.sqrt(2*s.pi)), s.diff(F,t))
    record("zero_gap_KG_limit", eq(s.limit(F,d,0,dir="+"),t/s.sqrt(2*s.pi)),
           s.limit(F,d,0,dir="+"))
    record("zero_innovation_KG_limit", eq(s.limit(F,t,0,dir="+"),0),
           s.limit(F,t,0,dir="+"))
    loss0=(s.sqrt(2)-1)/s.sqrt(2*s.pi)
    bound0=1/s.sqrt(2*s.pi)
    record("sum_compression_loss_bound", bool(loss0>0) and bool(loss0<bound0), (loss0,bound0))

    # Duplicate information versus genuinely independent replicate noise.
    dup=s.Matrix([[2,2],[2,2]])
    indep=s.Matrix([[2,1],[1,2]])
    c=s.Matrix([[1,1]])
    record("duplicate_has_original_information", eq(innovation(c,dup),R(1,2)),innovation(c,dup))
    record("independent_replicate_has_more_information", eq(innovation(c,indep),R(2,3)),innovation(c,indep))
    # Persistent source bias: repeated noise removal cannot separate theta+b.
    n=s.symbols("n",positive=True)
    variance=1-1/(2+1/n)
    record("persistent_bias_floor", eq(s.limit(variance,n,s.oo),R(1,2)),s.limit(variance,n,s.oo))
    record("one_noisy_low_fidelity_variance", eq(variance.subs(n,1),R(2,3)),variance.subs(n,1))
    # Same payoff and cost variances, different cross-covariance.
    l=s.Matrix([[1,-R(1,4)]])
    Kp=s.Matrix([[1,1],[1,4]])
    Km=s.Matrix([[1,-1],[-1,4]])
    vp=(l*Kp*l.T)[0];vm=(l*Km*l.T)[0]
    record("payoff_cost_covariance_preserved", psd(Kp) and psd(Km) and eq(vp,R(3,4)) and eq(vm,R(7,4)),(vp,vm))

    # Exact erasure experiment from a common finite witness law.
    def erasure_gain(p):
        theta=[-1,1]
        joint={}
        for th in theta:
            joint[(th,th)]=p/2
            joint[(th,"?")]=(1-p)/2
        value=s.Integer(0)
        for obs in [-1,1,"?"]:
            mass=sum(w for (th,o),w in joint.items() if o==obs)
            m=sum(th*w for (th,o),w in joint.items() if o==obs)/mass
            value += mass*max(m,-m)
        return s.simplify(value)
    p1,p2=R(1,5),R(2,5);k1,k2=R(1,10),R(1,4)
    g1,g2=erasure_gain(p1),erasure_gain(p2)
    record("erasure_KG_from_joint_witness", eq(g1,p1) and eq(g2,p2),(g1,g2))
    record("ratio_prefers_first", bool(g1/k1>g2/k2),(g1/k1,g2/k2))
    record("net_prefers_second", bool(g1-k1<g2-k2),(g1-k1,g2-k2))
    # A fixed deterministic observation has no nonzero covariance with D.
    invalid=s.Matrix([[1,1],[1,0]])
    record("zero_variance_nonzero_crosscov_is_invalid", invalid.det()<0,invalid.det())

    result={
        "status":"all_named_exact_records_passed",
        "assertion_count":len(records),
        "records":records,
        "software":{"python":platform.python_version(),"sympy":s.__version__},
        "domain":"Explicit finite rational Gaussian covariance and finite-erasure fixtures plus symbolic derivatives; no actual data fit",
        "non_claims":["No Quartz execution or playing-strength result","Finite records do not prove universal statements","No calibrated posterior supplied"]
    }
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"assertion_count":len(records),"output":str(output)}))


if __name__=="__main__":
    main()
