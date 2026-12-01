"""Verify frozen NN102 games and compute opening-family paired contrasts, with no NN calls."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import random
from pathlib import Path

from paths102 import D, P101, ROOT, RUN, read, write
import audit_main101 as prior
from audit_main100 import arm_summary, cache_audit, contrast, means, measure, replay, require, sha
import numpy as np


MODEL_ARMS = ("CAL_PRIOR", "FIXED_ADD", "FIXED_FULL", "KG_ADD", "KG_FULL")
ARMS = ("B32", "PAID_PRIOR", *MODEL_ARMS)
SEEDS = (41, 101, 211)
BB_SEED, REPS, PRICE = 2026120110271, 8192, .01
PLAN, FREEZE, LOCK = [D / f"NN_{s}102.json" for s in ("PLAN", "FREEZE", "LOCK")]
MODEL = D / "PAIR_MODEL102.json"
CONTRACT = D / "NN_ANALYSIS_PLAN102.md"
ANALYSIS = RUN / "analysis_nn102"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def draws(n, seed):
    rng = random.Random(seed)
    x = np.array([[rng.expovariate(1) for _ in range(n)] for _ in range(REPS)])
    return x / x.sum(axis=1, keepdims=True)


def reference_features(snapshot, seed, pair):
    safe = snapshot["safe"]
    raw = {a:p for a,n,w,p in snapshot["edges"] if a in safe}
    mass = math.fsum(raw.values())
    prob = {a:p/mass for a,p in raw.items()}
    ent = -math.fsum(p * math.log(p) for p in prob.values() if p > 0)/math.log(49)
    top = sorted(prob.values(), reverse=True)
    gap = top[0] - top[1]
    geometry = dict(snapshot["geometry"])
    bounds = {a:(lo,hi) for a,lo,hi in snapshot["bounds"]}
    features = []
    for a in pair:
        p = prob[a]
        g = [v/(1+abs(v)) for v in geometry[a][:6]]
        features.extend([1, len(snapshot["history"])/49, len(safe)/49, int(seed==41), int(seed==211),
                         p, math.sqrt(p), ent, gap, *g, *bounds[a], p*ent, *(p*v for v in g)])
    return np.asarray(features)


def direct(x, matrices, mode, observations=None):
    M, P, S = matrices
    mu = x @ M
    t = 1 + x @ P @ x
    cov = t * S
    if mode=="ADD":
        cov[:2, 2:] = 0.
        cov[2:, :2] = 0.
    obs = [0,2]
    V = cov[np.ix_(obs,obs)]
    C = cov[:,obs]
    conditioned = cov - C @ np.linalg.solve(V,C.T)
    gap = np.array([0.,-1.,0.,1.])
    m = float(mu @ gap)
    # The fitted law is exactly swap-equivariant. Equal raw arms and observations
    # imply exact zero contrast; separate dot products may differ by one ulp.
    symmetric = np.array_equal(x[:24],x[24:])
    if symmetric:
        m = 0.
    v = float(gap @ cov @ gap)
    v_post = float(gap @ conditioned @ gap)
    obs_cov = C.T @ gap
    explained = float(obs_cov @ np.linalg.solve(V,obs_cov))
    sd = math.sqrt(explained)
    z = abs(m)/sd if sd else 0.
    G = max(0.,sd * math.exp(-z*z/2)/math.sqrt(2*math.pi)-abs(m)*math.erfc(z/math.sqrt(2))/2) if sd else 0.
    result = dict(m=m, mO=mu[obs], t=t, s2=explained, v=v, post_variance=v_post, gain=G)
    if observations is not None:
        mu_post = mu + C @ np.linalg.solve(V,np.asarray(observations)-mu[obs])
        result["posterior"] = 0. if symmetric and observations[0]==observations[1] else float(mu_post @ gap)
    return result


def agreement(a,b,key):
    require(np.allclose(a,b,rtol=5e-12,atol=5e-13,equal_nan=False),("Gaussian reference",key,a,b))


def initial(s,h):
    require(s["history"]==h and s["k"]==0 and s["max_visits"]==2, "initial view")
    require(s["last_batch"] is None and s["steps"]==s["paths"]==[], "empty initial tree")
    require(s["logical"]==s["physical"]==1, "common root call")
    legal = sorted(set(range(49))-set(h))
    edges, bounds, safe = s["edges"],s["bounds"],s["safe"]
    require([a for a,n,w,p in edges]==legal and sorted(a for a,l,u in bounds)==legal, "legal root pool")
    require(all(n==0 and w==0 and math.isfinite(p) and p>=0 for a,n,w,p in edges) and
            abs(math.fsum(e[3] for e in edges)-1)<=1e-9,"zero edges/normalized priors")
    require(all(l in (-1,0,1) and u in (-1,0,1) and l<=u for a,l,u in bounds), "proof intervals")
    mask = sorted(a for a,l,u in bounds if u>-1) or legal
    require(safe==mask and s["incumbent"] in safe and [a for a,g in s["geometry"]]==safe,"proof-safe geometry")
    unresolved = {a for a,l,u in bounds if a in safe and l<u}
    return [e[0] for e in sorted(edges,key=lambda e:(-e[3],e[0])) if e[0] in unresolved][:2]


def first_batch(r, init, now, pair):
    b = now["last_batch"]
    require(now["k"]==now["max_visits"]==2 and now["type"]=="information102_mid" and
            b["k_before"]==0 and b["k_after"]==2 and b["actions"]==pair,"purchase schedule")
    require(all(init[k]==now[k] for k in ("history","bounds","geometry","safe")), "persistent root")
    require(now["incumbent"] in now["safe"], "safe updated incumbent")
    require(len(now["steps"])==len(now["paths"])==len(b["visits"])==2,"two first visits")
    require(r["batches102"]==r["information102"]["batches"]==[b],"batch copies")
    hh = init["history"]
    sums = {a:[n,w,p] for a,n,w,p in init["edges"]}
    logical = physical = 1
    o = []
    for a,visit,path,step in zip(pair,b["visits"],now["paths"],now["steps"]):
        val, term = visit["root_return"],visit["terminal"]
        require(visit["action"]==a and path==visit["path"]==[a],"first visit at depth one")
        require(type(term) is bool and math.isfinite(val) and -1<=val<=1, "bounded root return")
        outcome = replay(hh+path,7,4)[2]
        require(term==(outcome is not None), "independent terminal outcome")
        if term:
            require(val==outcome*(1-2*(len(hh)%2)), "first terminal return sign")
        require(visit["before"]==[0,0.] and visit["after"]==[1,val], "first edge backup")
        require(visit["logical"]==int(not term) and visit["physical"]==visit["logical"] and
                visit["cache_hits"]==0, "distinct one-ply states, one common cache")
        logical += visit["logical"]
        physical += visit["physical"]
        require(step==[a,val,term,logical,physical], "path/sample/cost filtration")
        sums[a][:2]=[1,val]
        o.append(val)
    require(now["edges"]==[[a,*v] for a,v in sums.items()], "exact all-edge update")
    require(now["logical"]==logical and now["physical"]==physical and
            b["logical"]==b["physical"]==logical-1 and b["cache_hits"]==0,"batch counters")
    require(r["terminal_leaves"]==sum(v["terminal"] for v in b["visits"]), "terminal count")
    keys = r["cache_receipt"]["keys"]
    require([key[3] for key in keys]==[[]]+[[a] for a,v in zip(pair,b["visits"]) if not v["terminal"]],
            "physical cache keys correspond to ordered first visits")
    return o


class Auditor(prior.Auditor):
    def __init__(self):
        super().__init__()
        fit=read(MODEL)
        self.matrices=tuple(np.array(fit[k],float) for k in ("M","P","S"))
        self.matched = {}

    def match(self,seed,h,arm,state,batch=None):
        key = seed,tuple(h)
        row = self.matched.setdefault(key,dict(state=state,arms=set(),buyers=set(),batch=None))
        require(row["state"]==state, ("matched-state disagreement",key,arm))
        row["arms"].add(arm)
        if batch is not None:
            if row["batch"] is not None:
                require(row["batch"]==batch, ("matched observations disagree",key,arm))
            row["batch"]=batch
            row["buyers"].add(arm)

    def nn(self,row,seed):
        arm,r,h=row["arm"],row["receipt"],row["history"]
        if arm not in MODEL_ARMS:
            require(arm in ("PAID_PRIOR","B32"), "registered comparator")
            if arm=="B32":
                require(r["cap"]==32, "B32 cap")
            return super().nn(row,seed)
        q=dict(cmd="research_gomoku7_origin76", history=h, cap=16, quartz=True, cache=True,
               allocation=3, history_encoding=True, prefix87=True, geom89_seed=seed,compact90=True,
               information102={"max_visits":2})
        require(row["request"]==r["request102"]==q and r["compact90"] is True, "production information request")
        require(r["history"]==h and row["move"]==r["move"] and r["move"] in set(range(49))-set(h),"legal output")
        require(row["calls"]==r["actual_nn"]==r["physical_nn"] and row["visits"]==r["visits"]
                and row["cap"]==r["cap"],"NN row accounting")
        cache_audit(r,h,self.ct)
        diag=self.nn_diag[arm]
        diag.update(moves=1,calls=row["calls"])
        self.ct["nn_receipts"]+=1
        ss, ev, ct = r["snapshots102"], row["model_trace102"], r["controllertrace102"]
        require(len(ss)==len(ev)==len(ct),"decision/snapshot count")
        if not ss:
            require(r["kind"] in ("CERTIFICATE","PARTIAL47") and row["calls"]==r["visits"]==0
                    and not r["batches102"] and "information102" not in r,"proof bypass")
            diag["proof_bypass"]+=1
            self.match(seed,h,arm,("proof",r["move"],r["kind"]))
            return
        require(r["kind"]=="CAP" and r["visits"]==r["cap"] in (0,2) and
                [s["k"] for s in ss]==list(range(0,r["visits"]+1,2)), "information stages")
        s, event=ss[0],ev[0]
        pair=initial(s,h)
        require(s["type"]=="information102_mid" and event["arm"]==arm and event["k"]==0
                and event["pair"]==pair, "independent pair selection")
        require(r["information102"]["chosen"]==r["move"] and r["information102"]["max_visits"]==2
                and ss[-1]["physical"]==r["physical_nn"] and ss[-1]["logical"]==r["cache_receipt"]["logical"]
                and r["nn"]==ss[-1]["logical"] and r["votes"]==[[a,n] for a,n,w,p in ss[-1]["edges"]],
                "final counters/edge votes")
        signature=digest(s)
        if len(pair)<2:
            require(event["bypass_reason"]=="fewer_than_two_safe_unresolved" and not event["bought"]
                    and event["move"]==r["move"]==s["incumbent"],"single-eligible fallback")
            buy=False
        else:
            x=reference_features(s,seed,pair)
            mode="ADD" if arm.endswith("ADD") else "FULL"
            p=direct(x,self.matrices,mode)
            for key,value in p.items():
                agreement(event[key],value,key)
            prior_move=pair[int(p["m"]>0)]
            buy=arm.startswith("FIXED") or (arm.startswith("KG") and p["gain"]>.02)
            require(event["prior"]==prior_move and event["bought"] is buy, "strict purchase gate/prior tie")
            diag["eligible"]+=1
            diag["prior_predicted_gain_sum"]+=p["gain"]
            if not buy:
                require(event["move"]==r["move"]==prior_move, "Gaussian prior stop")
        require(len(ss)==1+int(buy) and r["move"] in ss[-1]["safe"],"one-pair production horizon")
        if buy:
            require(ct[0]==dict(k=0,actions=pair),"actual buy command")
            o=first_batch(r,s,ss[1],pair)
            posterior=direct(x,self.matrices,mode,o)["posterior"]
            last=ev[1]
            require(last["pair"]==pair and last["k"]==2 and last["arm"]==arm and
                    last["observation"]==o, "direct observations used at k2")
            agreement(last["posterior"],posterior,"posterior")
            require(last["move"]==r["move"]==pair[int(posterior>0)],"posterior tie and decision")
            diag["bought"]+=1
            diag["purchased_physical_calls"]+=ss[1]["last_batch"]["physical"]
            diag["posterior_changed_prior_move"]+=r["move"]!=prior_move
            diag["posterior_shift_sum"]+=posterior-p["m"]
            diag["posterior_shift_abs_sum"]+=abs(posterior-p["m"])
            diag["first_return_abs_error_sum"]+=sum(abs(np.asarray(o)-p["mO"]))
            diag["first_return_squared_error_sum"]+=sum((np.asarray(o)-p["mO"])**2)
            self.match(seed,h,arm,signature,digest(ss[1]))
        else:
            require(r["batches102"]==r["information102"]["batches"]==[] and
                    r["terminal_leaves"]==0 and r["cache_receipt"]["keys"][0][3]==[],"no purchase")
            self.match(seed,h,arm,signature)
        require(ct[-1]==dict(k=ss[-1]["k"],move=r["move"]), "actual stop command")

    def matching_report(self):
        import itertools
        interesting={}
        for a,b in itertools.combinations(MODEL_ARMS,2):
            shared=[v for v in self.matched.values() if {a,b}<=v["arms"]]
            interesting[a+"__"+b]=dict(exact_seed_history_roots=len(shared),
                active=sum(isinstance(v["state"],str) for v in shared),
                both_bought=sum({a,b}<=v["buyers"] for v in shared))
        return dict(unique_exact_roots=len(self.matched),pairs=interesting,
                    all_five_roots=sum(len(v["arms"])==5 for v in self.matched.values()),
                    all_five_active=sum(len(v["arms"])==5 and isinstance(v["state"],str) for v in self.matched.values()))

def summarize(index,jobs,seeds,offset=0):
    weights=draws(len(jobs),BB_SEED+offset)
    result=dict(cluster_unit="opening family; colors and checkpoints averaged within family",
                families=len(jobs),checkpoints=list(seeds),price=PRICE,baseline="B32",
                posterior_method=dict(name="Bayesian bootstrap",draws=REPS,seed=BB_SEED+offset,
                    weights="normalized expovariate(1) from random.Random; common to all contrasts",
                    independent_clusters=len(jobs),certification=False),arms={},contrasts={})
    family = {}
    for arm in ARMS:
        ff, seats=[], []
        for job in jobs:
            checkpoint=[]
            for seed in seeds:
                cc=[index[job["id"],seed,arm,1 if arm=="B32" else color][color] for color in (-1,1)]
                avg=means(cc)
                if arm=="B32":
                    require(avg["Y"]==0. and avg["score"]==.5,"mirror sign cancellation")
                checkpoint.append(dict(seed=seed,**avg))
                seats.extend(cc)
            ff.append(dict(job_id=job["id"],family=job["family"],stratum=job["stratum"],
                       checkpoints=len(seeds),logical_seats=2*len(seeds),per_checkpoint=checkpoint,
                       **means(checkpoint)))
        family[arm]=ff
        result["arms"][arm]=arm_summary(ff,seats,weights,len(jobs)*len(seeds)*(1 if arm=="B32" else 2))
    for i,a in enumerate(ARMS):
        for b in ARMS[:i]:
            result["contrasts"][a+"__minus__"+b]=contrast(family[a],family[b],weights,a,b)
    return result


def verify_inputs():
    plan,fr,lock = read(PLAN),read(FREEZE),read(LOCK)
    require(lock["freeze"]==sha(FREEZE) and fr["planned_games"]==plan["planned_games"]==936,"freeze identity/count")
    require(fr["nn_arms"]==plan["nn_arms"]==list(ARMS[1:]),"registered arms")
    require(tuple(sorted(map(int,plan["models"])))==SEEDS and plan["baseline"]=="B32" and
            plan["price_nn"]==PRICE and plan["bootstrap_seed"]==BB_SEED and plan["bootstrap_draws"]==REPS,
            "model/utility/bootstrap authority")
    mandatory=[PLAN,CONTRACT,Path(__file__).resolve(),MODEL,D/"pair102.py",D/"native102.py",
               D/"NATIVE_VERIFY102.json",D/"PAIR_VERIFY102.json",D/"NN_FAMILY_EXCLUSION102.json",
               D/"nn_arena102.py",P101/"audit_main101.py",Path(prior.legacy.__file__).resolve(),RUN/"mcts_native102"]
    require(all(str(p) in fr["files"] for p in mandatory),"mandatory frozen inputs")
    for p,hashval in fr["files"].items():
        require(sha(p)==hashval,("frozen file changed",p))
    for a in plan["models"].values():
        require(fr["files"][a["path"]]==a["sha256"],"frozen checkpoint binding")
    require(len(lock["files"])==3 and {f["shard"] for f in lock["files"]}==set(SEEDS),"three shards")
    for item in lock["files"]:
        seed=item["shard"]
        require(item["lane"]=="NN" and item["freeze"]==lock["freeze"] and
                item["file"]==f"evidence/NN102_{seed}.jsonl.gz" and
                item==read(RUN/f"NN102_{seed}_DONE.json"),"locked shard/DONE identity")
        require(sha(RUN/item["file"])==item["sha256"],"evidence digest")
    return plan,lock


def audit():
    plan,lock=verify_inputs()
    jobs=plan["nn"]
    byid={j["id"]:j for j in jobs}
    require(len(byid)==len(set(j["family"] for j in jobs))==len(jobs)==24,"unique family identities")
    primary=[j for j in jobs if j["primary"]]
    proof=[j for j in jobs if not j["primary"]]
    require([j["id"] for j in primary]==plan["primary_nn_families"] and
            [j["id"] for j in proof]==plan["structural_nn_families"] and
            Counter(j["stratum"] for j in primary)=={"early":12,"mid":8} and
            Counter(j["stratum"] for j in proof)=={"proof":4}, "registered strata")
    required={(j["id"],s,a,c) for j in jobs for s in SEEDS for a in ARMS
              for c in ((1,) if a=="B32" else (-1,1))}
    auditor,idx,totals=Auditor(),{},Counter()
    for item in lock["files"]:
        counts,ids=Counter(),set()
        seed=item["shard"]
        with gzip.open(RUN/item["file"],"rt") as f:
            for line in f:
                g=json.loads(line)
                j,a,c=g["job"],g["arm"],g["color"]
                key=j["id"],seed,a,c
                require(key in required and key not in idx and g["seed"]==seed and
                        j==byid[j["id"]],("registered game/shard",key))
                auditor.game(g,"NN")
                idx[key]={side:measure(g,side,PRICE) for side in ((-1,1) if a=="B32" else (c,))}
                calls=sum(r["calls"] for r in g["rows"])
                if a=="B32":
                    require(means(list(idx[key].values()))["own_calls"]==calls/2,"half selfmirror cost")
                ids.add(j["id"])
                counts.update(games=1,moves=len(g["rows"]),calls=calls)
        counts["families"]=len(ids)
        require(dict(counts)==item["counts"],"shard counts")
        totals.update(counts)
        print("NN102 audited",seed,dict(counts),flush=True)
    require(set(idx)==required and len(idx)==936 and dict(totals)==lock["counts"],"complete locked game population")
    report=auditor.matching_report()
    diag={a:dict(v) for a,v in auditor.nn_diag.items()}
    for a in MODEL_ARMS:
        z=diag[a]
        n=z.get("bought",0)
        z["buy_rate_given_eligible"]=n/z["eligible"] if z.get("eligible") else None
        z["first_return_rmse_on_purchases"]=math.sqrt(z["first_return_squared_error_sum"]/(2*n)) if n else None
        z["mean_abs_posterior_shift_on_purchases"]=z["posterior_shift_abs_sum"]/n if n else None
    out=dict(schema="quartz_nn_analysis102_v1",status="implementation-verified",
             provenance=dict(contract_sha=sha(CONTRACT),analysis_source_sha=sha(__file__),model_sha=sha(MODEL),
                             plan_sha=sha(PLAN),freeze_sha=sha(FREEZE),lock_sha=sha(LOCK),
                             evidence=lock["files"],numpy_version=np.__version__),
             physical_totals=dict(totals),physical_lanes={"NN":dict(totals)},audit=dict(auditor.ct),
             lanes={"NN":summarize(idx,primary,SEEDS)},structural_NN=summarize(idx,proof,SEEDS,1),
             subgroup_diagnostics={name:summarize(idx,[j for j in primary if j["stratum"]==name],SEEDS,i+2)
                                   for i,name in enumerate(("early","mid"))},
             checkpoint_diagnostics={str(s):summarize(idx,primary,(s,)) for s in SEEDS},
             diagnostics={"NN":diag,"matched_roots":report},
             limits=["Primary inference uses 20 families. Four structural families have their own summary.",
                     "Matched-root diagnostics use exact checkpoint and full history. Divergent histories are distinct.",
                     "The trial observes one played continuation per game. Counterfactual terminal utility calibration remains historical.",
                     "CPU includes audited transport and concurrent host contention. Opportunity cost uses physical NN calls."])
    write(D/"NN_ANALYSIS102.json",out)
    print("NN102 complete",dict(totals),sha(D/"NN_ANALYSIS102.json"),flush=True)


def self_test():
    prior.legacy.self_test()
    jobs=[dict(id=i,family=str(i),stratum="synthetic") for i in range(3)]
    ix={}
    for j in jobs:
        for s in SEEDS:
            for a in ARMS:
                for c in ((1,) if a=="B32" else (-1,1)):
                    g=dict(winner=(1 if j["id"] else -1),rows=[dict(side=1,calls=3,cpu_ns=3,wall_ns=7),
                                                               dict(side=-1,calls=7,cpu_ns=5,wall_ns=9)])
                    ix[j["id"],s,a,c]={k:measure(g,k,PRICE) for k in ((-1,1) if a=="B32" else (c,))}
    z=summarize(ix,jobs,SEEDS)
    require(z["arms"]["B32"]["summary"]["own_calls"]==5 and z["arms"]["B32"]["summary"]["Y"]==0
            and len(z["contrasts"])==21, "physical mirror/logical seats")
    require(all(p["posterior"]["delta_net"]["q025"]==p["posterior"]["delta_net"]["q975"]==0
                for p in z["contrasts"].values()),"paired identical family contrasts")
    # Exact, analytic direct conditioner with independent arms and a single known within-arm slope.
    x=np.zeros(48)
    S=np.eye(4)
    S[0,1]=S[1,0]=S[2,3]=S[3,2]=.5
    for mode in ("FULL","ADD"):
        ref=direct(x,(np.zeros((48,4)),np.eye(48),S),mode,[-1,1])
        agreement(ref["posterior"],1.,"known signs")
        agreement(ref["s2"],.5,"known variance reduction")
        agreement(ref["gain"],.5/math.sqrt(math.pi),"known gain")
    result=dict(status="implementation-verified",evaluator_calls=0,synthetic_families=3,
                contrasts=21,source_sha=sha(__file__),contract_sha=sha(CONTRACT))
    ANALYSIS.mkdir(exist_ok=True)
    write(ANALYSIS/"SELF_TEST102.json",result)
    print("NN102 self-test",result)


def preflight_test():
    from copy import deepcopy
    p=RUN/"NN_PREFLIGHT102.json"
    data=read(p)
    expected={(seed,i,a) for seed in SEEDS for i in (0,8,16) for a in ARMS}
    seen=set()
    audit=Auditor()
    calls=0
    bought_fixture=None
    for item in data["rows"]:
        row,seed,job=item["row"],item["seed"],item["job"]
        key=seed,job["id"],row["arm"]
        require(key in expected-seen and row["history"]==job["opening"],"exact preflight fixture")
        seen.add(key)
        audit.nn(row,seed)
        calls+=row["calls"]
        if row["arm"]=="FIXED_FULL" and row["visits"]==2:
            bought_fixture=row,seed
    require(seen==expected and data["counts"]==dict(queries=63,calls=calls),"complete historical preflight")
    require(bought_fixture is not None,"observed purchase fixture")
    for corrupt in ("root_sign","gain","first_pair","early_stop"):
        row,seed=deepcopy(bought_fixture)
        if corrupt=="root_sign":
            row["receipt"]["snapshots102"][1]["last_batch"]["visits"][0]["root_return"]+=.01
        elif corrupt=="gain":
            row["model_trace102"][0]["gain"]+=.01
        elif corrupt=="first_pair":
            row["model_trace102"][0]["pair"].reverse()
        else:
            row["model_trace102"][0]["bought"]=False
        try:
            audit.nn(row,seed)
        except AssertionError:
            pass
        else:
            raise AssertionError(("corrupted receipt accepted",corrupt))
    report=audit.matching_report()
    result=dict(status="implementation-verified",evaluator_calls=0,recorded_evaluator_calls=calls,
                rows=len(seen),four_corruptions_rejected=True,matched_roots=report,
                preflight_sha=sha(p),source_sha=sha(__file__),contract_sha=sha(CONTRACT))
    ANALYSIS.mkdir(exist_ok=True)
    write(ANALYSIS/"PREFLIGHT_TEST102.json",result)
    print("NN102 preflight-test",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--self-test",action="store_true")
    modes.add_argument("--preflight-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif args.preflight_test:
        preflight_test()
    else:
        audit()
