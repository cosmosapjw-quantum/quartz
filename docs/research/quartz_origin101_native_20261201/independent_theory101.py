#!/usr/bin/env python3
"""Independent R06 finite checks. No project scorer import, evaluator calls or games."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import hashlib, json, math, os, platform, random, subprocess, sys, time
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
P100 = D.parent / "quartz_origin100_divergent_20261201"
START = time.perf_counter()
COUNTS = Counter()
RESULT = {"status": "running", "scope": "independent exact algebra and bounded synthetic checks; no arena or native implementation validation"}
def check(ok, group):
    COUNTS[group] += 1
    if not ok:
        raise AssertionError(group)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def bounds(n, w, k, delta):
    return ((delta*w-k)/(delta*n+k), (delta*w+k)/(delta*n+k))
def clamp(x, lo, hi):
    return max(lo, min(hi, x))
def key(score, action, base):
    return (round(float(score), 12), action == base, -action)

deltas = [F(0), F(1,8), F(1,4), F(1,2), F(3,4), F(1)]
clamps = [(F(-1),F(1)), (F(-3,4),F(1,2)), (F(0),F(1,4)), (F(1,4),F(1,4))]
states = [(n,F(w)) for n in range(9) for w in range(-n,n+1)]
for n,w in states:
    for k0 in range(1,5):
        k = F(k0)
        previous = None
        for delta in deltas:
            lo,hi = bounds(n,w,k,delta)
            check(lo <= hi and -1 <= lo <= 1 and -1 <= hi <= 1, "raw_interval")
            for s0 in range(-k0,k0+1):
                q = (delta*w+F(s0))/(delta*n+k)
                check(lo <= q <= hi, "exact_enclosure")
                for l,u in clamps:
                    check(clamp(lo,l,u) <= clamp(q,l,u) <= clamp(hi,l,u), "clamp_enclosure")
            if previous is not None:
                old_delta,old_lo,old_hi = previous
                den = (delta*n+k)*(old_delta*n+k)
                check(lo-old_lo == k*(w+n)*(delta-old_delta)/den, "lower_derivative_identity")
                check(hi-old_hi == k*(w-n)*(delta-old_delta)/den, "upper_derivative_identity")
                check(old_lo <= lo <= hi <= old_hi, "interval_nesting")
                for l,u in clamps:
                    check(clamp(old_lo,l,u) <= clamp(lo,l,u) <= clamp(hi,l,u) <= clamp(old_hi,l,u), "clamp_nesting")
            previous = (delta,lo,hi)
eps = F(1,10**10)
for i,(nb,wb) in enumerate(states):
    for j,(nr,wr) in enumerate(states):
        lb,ub = clamps[i%len(clamps)]
        lr,ur = clamps[j%len(clamps)]
        kb,kr = F(1+i%4),F(1+j%4)
        flags = []
        for delta in deltas:
            b = bounds(nb,wb,kb,delta)
            r = bounds(nr,wr,kr,delta)
            flags.append(clamp(b[0],lb,ub)-clamp(r[1],lr,ur)>eps)
        check(flags == sorted(flags), "fixed_pair_guard_nesting")
RESULT["interval_domain"] = {"n": [0,8], "w": "all integers -n..n", "k": [1,4], "s": "all integers -k..k", "deltas": list(map(str,deltas)), "clamps": [[str(a),str(b)] for a,b in clamps], "old_states":len(states), "guard_pairs":len(states)**2}
RESULT["counterexamples"] = {}
counter = RESULT["counterexamples"]
gaps={}
for delta in (F(1),F(1,2)):
    b=(delta*3-2)/(delta*10+2)
    r=(-delta*3+2)/(delta*10+2)
    gaps[str(delta)]={"guard_b":list(map(str,bounds(10,F(3),F(2),delta))),"guard_r":list(map(str,bounds(10,F(-3),F(2),delta))),"same_batch_readout_gap":str(b-r)}
check(F(gaps["1"]["same_batch_readout_gap"])>0>F(gaps["1/2"]["same_batch_readout_gap"]), "hybrid_not_global_half")
counter["guard1_does_not_certify_global_half"]={"n_each":10,"w_b":3,"w_r":-3,"k_each":2,"s_b":-2,"s_r":2,"results":gaps}
gaps={}
for delta in (F(1),F(1,2)):
    b=(delta*F(3,2)-F(3,2))/(delta*10+2)
    r=(-delta*F(3,2)+1)/(delta*10+2)
    gaps[str(delta)]=str(b-r)
check(F(gaps["1"])>0>F(gaps["1/2"]), "fixed_purchase_readout_reversal")
counter["unguarded_same_purchase_reversal"]={"n_each":10,"w_b":"3/2","w_r":"-3/2","k_each":2,"s_b":"-3/2","s_r":1,"gaps":gaps}
counter["changing_k_breaks_nesting"]={"n":10,"w":0,"delta_half_k1":list(map(str,bounds(10,F(0),F(1),F(1,2)))),"delta1_k100":list(map(str,bounds(10,F(0),F(100),F(1))))}
counter["changing_clamp_breaks_nesting"]={"delta_half_clamp":[0,0],"delta1_clamp":[-1,1],"delta1_raw_interval":list(map(str,bounds(10,F(0),F(2),F(1))))}

rng=random.Random(1010601)
for p in [1,2,3,5,8]:
    for trial in range(50):
        d=[F(rng.randint(-9,9),7) for _ in range(p)]
        m=[[F(rng.randint(-9,9),11) for _ in range(2)] for _ in range(p)]
        for v in ([F(1),F(-4,25)],[F(1),F.from_float(-.16)]):
            reference=sum(sum(d[i]*m[i][j] for i in range(p))*v[j] for j in range(2))
            beta=[sum(m[i][j]*v[j] for j in range(2)) for i in range(p)]
            check(reference==sum(d[i]*beta[i] for i in range(p)), "rational_compilation")

def exact_ldlt(matrix):
    """Positive exact pivots certify the symmetric part over stored binary rationals."""
    n=len(matrix)
    a=[[ (F.from_float(float(matrix[i][j]))+F.from_float(float(matrix[j][i])))/2 for j in range(n)] for i in range(n)]
    l=[[F(0) for _ in range(n)] for _ in range(n)]
    pivots=[]
    for j in range(n):
        pivot=a[j][j]-sum(l[j][k]*l[j][k]*pivots[k] for k in range(j))
        check(pivot>0, "stored_matrix_exact_positive_pivot")
        pivots.append(pivot)
        l[j][j]=F(1)
        for i in range(j+1,n):
            l[i][j]=(a[i][j]-sum(l[i][k]*l[j][k]*pivots[k] for k in range(j)))/pivot
    return {"dimension":n,"all_exact_pivots_positive":True,"min_pivot_float":float(min(pivots)),"pivots_sha256":hashlib.sha256("\n".join(map(str,pivots)).encode()).hexdigest()}

models=json.loads((P100/"NN_MODELS100.json").read_text())
v=np.array([1.,-.16])
np_rng=np.random.default_rng(1010601)
model_checks=[]
for kind,model in models.items():
    for stage,head in model["read"].items():
        if head is None:
            continue
        M,P,S=[np.asarray(head[z],dtype=float) for z in ("M","P","S")]
        p=len(P)
        check(M.shape==(p,2) and P.shape==(p,p) and S.shape==(2,2), "stored_matrix_shape")
        check(all(np.isfinite(a).all() for a in (M,P,S)), "stored_matrix_finite")
        psd_p=exact_ldlt(P)
        psd_s=exact_ldlt(S)
        gate=model["spec"]["gate"]
        Sgate=np.diag(np.diag(S)) if gate=="DIAG_LCB" else S
        beta=M@v
        rho=float(v@Sgate@v)
        X=np_rng.uniform(-2,2,(256,p))
        original=(X@M)@v
        compiled=X@beta
        var=np.maximum(0.,np.einsum("ij,jk,ik->i",X,P,X)*rho)
        original_score=original-np.sqrt(var) if gate in ("NET_LCB","DIAG_LCB") else original-var if gate=="ENTROPIC" else original
        compiled_score=compiled-np.sqrt(var) if gate in ("NET_LCB","DIAG_LCB") else compiled-var if gate=="ENTROPIC" else compiled
        model_checks.append({"kind":kind,"stage":stage,"gate":gate,"dimension":p,"P_symmetry_residual":float(np.max(np.abs(P-P.T))),"S_symmetry_residual":float(np.max(np.abs(S-S.T))),"P_exact_ldlt":psd_p,"S_exact_ldlt":psd_s,"rho":rho,"finite_sample_d_vectors":len(X),"max_abs_mean_reassociation_error":float(np.max(np.abs(original-compiled))),"max_abs_score_reassociation_error":float(np.max(np.abs(original_score-compiled_score))),"rounded_score_mismatches":sum(round(float(a),12)!=round(float(b),12) for a,b in zip(original_score,compiled_score))})
RESULT["stored_model_checks"]=model_checks
RESULT["stored_model_checks_scope"]="Exact LDLT certifies the symmetric parts of all stored binary matrices, hence their exact real quadratic forms. Float residual maxima describe only the listed synthetic samples; they are not universal bounds or root-feature coverage."

lazy={"cases":0,"quadratic_evaluations":0,"quadratic_skips":0,"candidate_bounds":0}
for n in [1,2,3,8,49]:
    for trial in range(200):
        base=rng.randrange(n)
        mu=[rng.uniform(-2,2) if trial%2 else rng.randint(-8,8)*5e-13 for _ in range(n)]
        var=[rng.random()**2 if trial%2 else (rng.randint(0,8)*1e-13)**2 for _ in range(n)]
        mu[base]=var[base]=0.
        order=[a for a in range(n) if a!=base]
        rng.shuffle(order)
        for gate in ("NET_LCB","DIAG_LCB","ENTROPIC","MEAN"):
            penalty=lambda z:math.sqrt(max(0.,z)) if gate in ("NET_LCB","DIAG_LCB") else max(0.,z) if gate=="ENTROPIC" else 0.
            scores=[mu[a]-penalty(var[a]) for a in range(n)]
            eager=max(range(n),key=lambda a:key(scores[a],a,base))
            best=base
            bestkey=key(0.,base,base)
            for a in order:
                upper=key(mu[a],a,base)
                check(key(scores[a],a,base)<=upper,"lazy_lex_bound")
                lazy["candidate_bounds"]+=1
                if upper<=bestkey:
                    lazy["quadratic_skips"]+=1
                    continue
                lazy["quadratic_evaluations"]+=1
                scorekey=key(mu[a]-penalty(var[a]),a,base)
                if scorekey>bestkey:
                    best,bestkey=a,scorekey
            check(best==eager,"lazy_argmax_parity")
            lazy["cases"]+=1
RESULT["same_arithmetic_lazy_checks"]=lazy
check(key(1.,0,2)>key(1.,1,2), "scalar_tie_counterexample")
counter["scalar_only_pruning_wrong"]={"base":2,"processing_order":[2,1,0],"scores":{"2":0.,"1":1.,"0":1.},"scalar_le_pruning_winner":1,"full_lex_winner":0}

x=5e-13
xabove=math.nextafter(x,math.inf)
check(round(x,12)==0. and round(xabove,12)==1e-12,"python_round_boundary")
counter["arbitrarily_small_error_can_change_rounded_winner"]={"base_score":0.,"candidate_reference":xabove,"candidate_approximate":x,"absolute_error":xabove-x,"reference_round":round(xabove,12),"approximate_round":round(x,12),"reference_winner":1,"approximate_winner":0}
d=np.array([0.3737210156441153,0.5675024036407887,-0.6441937601997594])
M=np.array([[0.5634959432894435,0.7593623987158542],[-0.20253543333259016,0.08956513057427062],[-0.5755655565856377,-0.9525788593054336]])
original=float(d@M@v)
compiled=float(d@(M@v))
check(original>compiled,"compiled_mean_not_reference_upper")
counter["compiled_mean_not_reference_upper"]={"d":d.tolist(),"M":M.tolist(),"v":v.tolist(),"reference":original,"compiled":compiled,"difference":original-compiled,"scope":"synthetic finite vectors; not claimed to be an actual game-root counterexample"}

ellipsoid={"cases":0,"max_residual":0.}
for p in [1,2,5]:
    for trial in range(50):
        L=np_rng.normal(size=(p,max(1,p-1)))
        d=np_rng.normal(size=p)
        beta=np_rng.normal(size=p)
        y=L.T@d
        norm=float(np.linalg.norm(y))
        z=-y/norm if norm else np.zeros_like(y)
        observed=float(d@(beta+L@z))
        expected=float(d@beta)-norm
        residual=abs(observed-expected)
        check(residual<1e-12,"ellipsoid_witness")
        ellipsoid["cases"]+=1
        ellipsoid["max_residual"]=max(ellipsoid["max_residual"],residual)
check(float(np.array([0.,1.])@np.diag([1.,0.])@np.array([0.,1.]))==0.,"singular_null_direction")
RESULT["ellipsoid_witness_checks"]=ellipsoid
counter["variance_penalty_not_fixed_ellipsoid_support"]={"C":[[1.]],"d1_penalty":1.,"d2_penalty":4.,"support_function_required_d2":2.}
counter["indefinite_clipping_not_support_function"]={"P":[[1,0],[0,-1]],"d1":[1,1],"d2":[1,-1],"clipped_sqrt_penalty_d1":0,"clipped_sqrt_penalty_d2":0,"clipped_sqrt_penalty_sum":2,"defect":"violates subadditivity"}
counter["singular_pseudoinverse_without_range_is_wrong"]={"C":[[1,0],[0,0]],"d":[0,1],"image_ellipsoid_minimum":0,"pseudoinverse_only_minimum":"-infinity"}
counter["pure_robust_policy_is_not_full_mixed_minimax"]={"beta":["6/5",0],"C":[[1,0],[0,1]],"contrasts":[[0,0],[1,1],[1,-1]],"pure_value":0,"pure_nonbase_value":"6/5-sqrt(2)","half_half_mixture_value":"1/5"}

inputs=[D/n for n in ["CLAIMS101.md","PORTFOLIO101.md","NATIVE_DESIGN101.md","THEORY101.md"]]
inputs += [P100/"neural100.py",P100/"NN_MODELS100.json",ROOT/"src/mcts/four_axis.rs"]
RESULT["input_identities"]={str(p.relative_to(ROOT)):sha(p) if p.exists() else "ABSENT" for p in inputs}
RESULT["provenance"]={"independence":"separately authored subagent computation; no imports of constructor checks, neural100, native scorer, or project runtime","seed":1010601,"python":platform.python_version(),"numpy":np.__version__,"head_at_completion":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),"script_sha256":sha(Path(__file__)),"seconds":time.perf_counter()-START,"evaluator_calls":0,"new_games":0}
RESULT["counts"]=dict(COUNTS)
RESULT["status"]="passed_in_stated_ranges"
out=D/"independent_theory101.json"
out.write_text(json.dumps(RESULT,indent=2,sort_keys=True,allow_nan=False)+"\n")
print(json.dumps({"status":RESULT["status"],"counts":RESULT["counts"],"lazy":lazy,"model_heads":len(model_checks),"max_observed_mean_error":max(x["max_abs_mean_reassociation_error"] for x in model_checks),"rounded_score_mismatches":sum(x["rounded_score_mismatches"] for x in model_checks),"seconds":RESULT["provenance"]["seconds"],"output":str(out),"output_sha256":sha(out)},indent=2))
