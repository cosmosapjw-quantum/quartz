"""Origin101 constructive finite checks; no new evaluator calls or arena labels."""
from pathlib import Path
import os, sys, json, math, gzip, hashlib, random, time
from fractions import Fraction as F
import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
P100 = D.parent / "quartz_origin100_divergent_20261201"
R100 = ROOT.parent / "quartz_origin100_divergent_run_20261201"
RUN = ROOT.parent / "quartz_origin101_native_run_20261201" / "theory101"
sys.path.insert(0, str(P100))
import neural100 as ref

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, x):
    Path(p).write_text(json.dumps(x, indent=2, sort_keys=True, allow_nan=False) + "\n")

def key(score, a, base):
    return round(float(score), 12), a == base, -a

def retained_contexts():
    contexts = {}
    seen_rows = bypass = 0
    for seed in (41, 101, 211):
        p = R100 / "evidence" / f"NN100_{seed}.jsonl.gz"
        with gzip.open(p, "rt") as f:
            for game in map(json.loads, f):
                for row in game["rows"]:
                    tr = row.get("trace", [])
                    snaps = row["receipt"].get("prefix87", {}).get("trace", [])
                    stops = [x for x in tr if x.get("go") is False]
                    if not stops or not snaps:
                        bypass += 1
                        continue
                    stop = stops[-1]
                    s = next(x for x in reversed(snaps) if x["k"] == stop["k"])
                    record = dict(seed=seed, s=s, initial=snaps[0], base=stop["base"])
                    ident = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
                    contexts[ident] = record
                    seen_rows += 1
    return contexts, seen_rows, bypass

def head(model, k):
    kk = str(k)
    if kk not in model["read"]:
        kk = str(max(int(j) for j in model["read"] if int(j) <= k))
    return model["read"][kk]

def projected(model, s, initial, seed, base):
    safe, X = ref.features(s, initial, seed, model)
    m = head(model, s["k"])
    if m is None:
        return None
    d = X - X[safe.index(base)]
    M, P, S = (np.asarray(m[z]) for z in ("M", "P", "S"))
    v = np.array([1., -.16])
    gate = model["spec"]["gate"]
    if gate == "DIAG_LCB":
        S = np.diag(np.diag(S))
    beta, rho = M @ v, float(v @ S @ v)
    mean_ref, mean_new = d @ M @ v, d @ beta
    var_ref = np.maximum(0., np.einsum("ij,jk,ik->i", d, P, d) * rho)
    var_new = np.maximum(0., np.asarray([rho * (x @ P @ x) for x in d]))
    penalty = lambda z: np.sqrt(z) if gate in ("NET_LCB", "DIAG_LCB") else z if gate == "ENTROPIC" else np.zeros_like(z)
    score_ref, score_new = mean_ref - penalty(var_ref), mean_new - penalty(var_new)
    a0 = max(range(len(safe)), key=lambda i:key(score_ref[i],safe[i],base))
    a1 = max(range(len(safe)), key=lambda i:key(score_new[i],safe[i],base))
    best = safe.index(base)
    best_score = 0.
    computed = skipped = 0
    for i in sorted(range(len(safe)), key=lambda i:key(mean_new[i], safe[i], base), reverse=True):
        if i == safe.index(base):
            continue
        if key(mean_new[i], safe[i], base) <= key(best_score, safe[best], base):
            skipped += 1
            continue
        computed += 1
        sc = float(score_new[i])
        if key(sc, safe[i], base) > key(best_score, safe[best], base):
            best, best_score = i, sc
    assert safe[best] == safe[a1], "safe screening failed"
    assert safe[a0] == int(ref.select(model, s, initial, seed, base)), "reference reconstruction"
    return dict(safe=safe, X=X, d=d, P=P, rho=rho, beta=beta,
                score_ref=score_ref,score_new=score_new,
                original=safe[a0],compiled=safe[a1],screened=safe[best],
                skipped=skipped,computed=computed,
                mean_error=float(np.max(np.abs(mean_ref-mean_new))),
                var_error=float(np.max(np.abs(var_ref-var_new))),
                score_error=float(np.max(np.abs(score_ref-score_new))))

def algebra_checks():
    rng=random.Random(10120261201)
    cl=[(F(-1),F(1)),(F(-1),F(0)),(F(0),F(1)),(F(1),F(1)),(F(-1),F(-1))]
    grid=[F(i,16) for i in range(17)]
    checks=hybrid_checks=0
    for _ in range(2500):
        nb,nr=rng.randrange(10),rng.randrange(10)
        wb,wr=F(rng.randrange(-2*nb,2*nb+1),2),F(rng.randrange(-2*nr,2*nr+1),2)
        bounds=[rng.choice(cl),rng.choice(cl)]
        clip=lambda q,i:max(bounds[i][0],min(bounds[i][1],q))
        old=[(nb,wb),(nr,wr)]
        margins=[]
        for de in grid:
            lo=[clip((de*w-2)/(de*n+2),i) for i,(n,w) in enumerate(old)]
            hi=[clip((de*w+2)/(de*n+2),i) for i,(n,w) in enumerate(old)]
            margins.append(lo[0]-hi[1])
        assert all(a<=b for a,b in zip(margins,margins[1:]));checks+=16
        guard1=margins[-1]>0
        for de in [F(0),F(1,4),F(1,2),F(3,4),F(1)]:
            chosen_de=F(1) if guard1 else de
            lo=[clip((chosen_de*w-2)/(chosen_de*n+2),i) for i,(n,w) in enumerate(old)]
            hi=[clip((chosen_de*w+2)/(chosen_de*n+2),i) for i,(n,w) in enumerate(old)]
            assert (lo[0]>hi[1])==guard1;hybrid_checks+=1
        if _<500:
            for sb in map(F,[-2,-1,0,1,2]):
                for sr in map(F,[-2,-1,0,1,2]):
                    de=F(rng.randrange(17),16)
                    gap=(de*wr+sr)/(de*nr+2)-(de*wb+sb)/(de*nb+2)
                    poly=de*de*(wr*nb-wb*nr)+de*(2*(wr-wb)+sr*nb-sb*nr)+2*(sr-sb)
                    assert gap==poly/((de*nr+2)*(de*nb+2))
    rounding=[]
    for n in range(10000):
        x=(n+.5)/1e12
        naive=round(x*1e12)/1e12
        if round(x,12)!=naive:
            rounding.append(dict(x=repr(x),python=round(x,12),scaled=naive))
            if len(rounding)==5:break
    assert rounding
    return dict(exact_snapshots=2500,monotone_comparisons=checks,
                hybrid_purchase_equivalence=hybrid_checks,exact_gap_polynomial_cases=12500,
                scaled_rounding_counterexamples=rounding)

def robust_checks(contexts, models):
    stats={}
    for name, model in models.items():
        sm=dict(contexts=0,actions=0,variance_computed=0,variance_skipped=0,selection_mismatches=0,
                maximum_mean_error=0.,maximum_var_error=0.,maximum_score_error=0.,
                near_raw_top_ties_1e_10=0, minimax_regret_policy_differences=0,
                robust_support_max_residual=0.)
        witness=None
        for ident,c in contexts.items():
            z=projected(model,c["s"],c["initial"],c["seed"],c["base"])
            if z is None:continue
            sm["contexts"]+=1;sm["actions"]+=len(z["safe"])-1
            sm["variance_computed"]+=z["computed"];sm["variance_skipped"]+=z["skipped"]
            sm["selection_mismatches"]+=int(z["original"]!=z["compiled"])
            for field in ("mean","var","score"):
                sm["maximum_"+field+"_error"]=max(sm["maximum_"+field+"_error"],z[field+"_error"])
            sr=sorted(map(float,z["score_ref"]),reverse=True)
            if len(sr)>1 and sr[0]-sr[1]<=1e-10:sm["near_raw_top_ties_1e_10"]+=1
            # Symmetrization is used only for the mathematical diagnostic.
            P=(z["P"]+z["P"].T)/2
            eig,V=np.linalg.eigh(P*z["rho"])
            assert eig.min()>=-1e-9
            B=V*np.sqrt(np.maximum(0,eig))
            X=z["X"];mu=X@z["beta"];Y=X@B
            dif=Y[:,None,:]-Y[None,:,:]
            norms=np.linalg.norm(dif,axis=2)
            regrets=np.max(mu[:,None]-mu[None,:]+norms,axis=0)
            rb=min(range(len(z["safe"])),key=lambda i:(round(float(regrets[i]),12),z["safe"][i]!=c["base"],z["safe"][i]))
            chosen=z["safe"].index(z["original"])
            if rb!=chosen:
                sm["minimax_regret_policy_differences"]+=1
                if witness is None:witness=dict(context=ident,reference_action=z["original"],minimax_action=z["safe"][rb],
                    reference_predicted_regret=float(regrets[chosen]),minimax_predicted_regret=float(regrets[rb]))
            # Construct attaining adversary for one nonzero action gap.
            i=len(X)-1;d=X[i]-X[0];bd=B.T@d;norm=float(np.linalg.norm(bd))
            if norm>0:
                theta=z["beta"]-B@(bd/norm)
                residual=abs(float(d@theta)-(float(d@z["beta"])-norm))
                sm["robust_support_max_residual"]=max(sm["robust_support_max_residual"],residual)
        assert sm["selection_mismatches"]==0
        sm["variance_skip_fraction"]=sm["variance_skipped"]/max(1,sm["actions"])
        sm["robust_regret_example"]=witness
        stats[name]=sm
    return stats

def mean_variance_checks(models):
    out={}
    for name,m in models.items():
        stages={}
        for k,h in m["read"].items():
            if h is None:continue
            P=np.asarray(h["P"]);S=np.asarray(h["S"]);v=np.array([1.,-.16])
            if m["spec"]["gate"]=="DIAG_LCB":S=np.diag(np.diag(S))
            stages[k]=dict(dimension=len(P),max_asymmetry=float(np.max(np.abs(P-P.T))),
                min_eigenvalue=float(np.linalg.eigvalsh((P+P.T)/2).min()),
                rho=float(v@S@v))
        out[name]=dict(kind=m["kind"],spec=m["spec"],stages=stages)
    return out

def main():
    t=time.monotonic();RUN.mkdir(parents=True,exist_ok=True)
    models={k:ref.compile_model(v) for k,v in json.loads((P100/"NN_MODELS100.json").read_text()).items()}
    contexts,rows,bypass=retained_contexts()
    # Input/content identity; all are old evidence used solely as calculation fixtures.
    inputs={str(p):sha(p) for p in [P100/"neural100.py",P100/"NN_MODELS100.json",P100/"THEORY100.md",P100/"DISCOUNT_FIT100.json",
        *[R100/"evidence"/f"NN100_{seed}.jsonl.gz" for seed in (41,101,211)]]}
    result=dict(status="PASS",scope="finite exact/numerical algebra and historical NN fixture replay; zero new engine calls, no fresh payoff evidence",
        parent_head="409efc35a4dbc7f94d221257ab9b6cf9c580d779",source_sha256=sha(__file__),inputs=inputs,
        exact=algebra_checks(),historical_rows=rows,unique_contexts=len(contexts),excluded_no_controller_or_proof_rows=bypass,
        model_checks=mean_variance_checks(models),native_compilation=robust_checks(contexts,models))
    result["seconds"]=time.monotonic()-t
    write(RUN/"THEORY_CHECKS101.json",result);write(D/"THEORY_CHECKS101.json",result)
    with gzip.open(RUN/"NN_CONTEXTS101.jsonl.gz","wt") as f:
        for ident,c in sorted(contexts.items()):f.write(json.dumps(dict(identity=ident,**c),sort_keys=True)+"\n")
    print(json.dumps({k:result[k] for k in ("status","exact","historical_rows","unique_contexts","native_compilation","seconds")},sort_keys=True))
if __name__=="__main__":main()
