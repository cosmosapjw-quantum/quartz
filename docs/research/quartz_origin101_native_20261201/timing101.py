"""Serial paired cost measurement; fixed before arena outcomes, no payoff credit."""
from paths101 import *
import gzip, random, time, statistics as st, collections as C
import numpy as np
import live95 as old, neural100, native101
import arena100 as reference

MODES = ["PYTHON", "NATIVE_REFERENCE", "NATIVE_FULL", "NATIVE_LAZY"]

def prepare():
    target = D / "TIMING_PLAN101.json"
    assert not target.exists()
    src = RUN / "theory101/NN_CONTEXTS101.jsonl.gz"
    with gzip.open(src, "rt") as f:
        hist = [json.loads(line) for line in f]
    contexts = []
    seen = set()
    import fit_neural100 as fit
    for x in hist:
        h, seed = x["s"]["history"], int(x["seed"])
        k = (seed, tuple(h))
        if k in seen:
            continue
        seen.add(k)
        contexts.append(dict(id="historical:"+x["identity"], seed=seed, history=h,
            family=fit.canonical(h), stratum="historical_active"))
    assert len(contexts) == 76
    p = read(D / "PLAN101.json")
    for j in p["nn"]:
        if j["id"] not in [0,1,2,3,8,9,10,11,16,17,18,19]:
            continue
        for seed in sorted(map(int,p["models"])):
            h = j["opening"]
            assert (seed,tuple(h)) not in seen
            seen.add((seed,tuple(h)))
            contexts.append(dict(id=f"fresh:{j['id']}:{seed}", seed=seed,
                history=h, family=j["family"], stratum="fresh_"+j["stratum"]))
    write(target, dict(contexts=contexts, arms=list(native101.ARMS), modes=MODES,
        repetitions=2, seed=2026120110181, bootstrap_draws=8192,
        historical_source=dict(path=str(src),sha256=sha(src)),
        scope="Serial paired workload microbenchmark, not population speed or strength.",
        cpu_definition="Python process CPU + native child CPU; includes synchronous NN callbacks.",
        warmup="Before measured pairs: each arm/mode once per checkpoint; recorded separately. First native lazy call initializes projection per child process.",
        order="Contexts by checkpoint then seeded shuffle; arm/mode order randomized within each matched repetition.",
        parity="Each matched context/arm compares move, cap, visits, physical calls, paths and full cache receipt across all modes.",
        cold_scope="First query per mode/arm is marked; model load and server spawn separately. Not a universal cold-start benchmark.",
        comparators=dict(PYTHON="Frozen arena100 callback path, same new binary",
             NATIVE_REFERENCE="New integrated GEOM but forced Python frozen selector",
             NATIVE_FULL="New native scalar projection; all candidate quadratics",
             NATIVE_LAZY="New native scalar projection with mean upper-bound screening")))
    print("TIMING_PLAN101",len(contexts),len(contexts)*3*4*2,sha(target),flush=True)

def one(s, h, arm, seed, ctx, m, models, mode):
    wi, wo = s.wire_in, s.wire_out
    if mode == "PYTHON":
        z = reference.nn_move(s,h,arm,seed,ctx,m,models)
        r = z["receipt"]
        cpu, wall = z["cpu_ns"], z["wall_ns"]
        tr = z["trace"]
        fallback = []
    else:
        r = s.paid(h,seed,arm,ctx,models=models,audit=False,
            reference=mode=="NATIVE_REFERENCE",full_variance=mode=="NATIVE_FULL")
        cpu, wall = r["cpu_ns"],r["wall_ns"]
        tr = r.get("readout101",{}).get("trace",[])
        fallback = r.get("fallback101",[])
    detail = tr[-1].get("detail",{}) if tr else {}
    cache = r["cache_receipt"]
    sig = dict(move=int(r["move"]), calls=r["actual_nn"], visits=r["visits"],
               cap=r["cap"], paths=r.get("prefix87",{}).get("paths",[]),cache=cache)
    return dict(cpu_ns=cpu,wall_ns=wall,wire_in=s.wire_in-wi,wire_out=s.wire_out-wo,
        active=bool(tr),fallbacks=len(fallback),quadratics=detail.get("quadratics"),
        screened=detail.get("screened"),auxiliary_quadratics=detail.get("auxiliary_quadratics"),
        candidate_count=detail.get("candidate_count"),signature=sig)

def stats(records, plan):
    out = {}
    for arm in plan["arms"]:
        for strat in sorted({r["stratum"] for r in records}):
            rr = [r for r in records if r["arm"]==arm and r["stratum"]==strat]
            families = sorted({str(r["family"]) for r in rr})
            groups = C.defaultdict(list)
            for r in rr:
                groups[(str(r["family"]),r["mode"])].append(r)
            modes = {}
            for mode in MODES:
                x = [r for r in rr if r["mode"]==mode]
                modes[mode] = dict(queries=len(x),mean_cpu_ms=st.mean(r["cpu_ns"]/1e6 for r in x),
                    mean_wall_ms=st.mean(r["wall_ns"]/1e6 for r in x),
                    mean_response_bytes=st.mean(r["wire_in"] for r in x),
                    physical_calls=sum(r["signature"]["calls"] for r in x),
                    fallbacks=sum(r["fallbacks"] for r in x),
                    quadratics=sum(r["quadratics"] or 0 for r in x),
                    screened=sum(r["screened"] or 0 for r in x),
                    auxiliary_quadratics=sum(r["auxiliary_quadratics"] or 0 for r in x))
            rng = np.random.default_rng(plan["seed"]+len(out))
            weights = rng.dirichlet(np.ones(len(families)),size=plan["bootstrap_draws"])
            comparisons = {}
            for x,y in [("NATIVE_LAZY","PYTHON"),("NATIVE_LAZY","NATIVE_FULL"),
                        ("NATIVE_LAZY","NATIVE_REFERENCE")]:
                a = np.array([st.mean(r["cpu_ns"]/1e6 for r in groups[f,x]) for f in families])
                b = np.array([st.mean(r["cpu_ns"]/1e6 for r in groups[f,y]) for f in families])
                diff = weights@(a-b)
                ratio = (weights@a)/(weights@b)
                comparisons[x+"-"+y] = dict(mean_cpu_delta_ms=float(np.mean(a-b)),
                    delta_credible95=np.quantile(diff,[.025,.975]).tolist(),
                    ratio_of_family_means=float(np.mean(a)/np.mean(b)),
                    ratio_credible95=np.quantile(ratio,[.025,.975]).tolist(),
                    probability_lower_cpu=float(np.mean(diff<0)))
            out[arm+":"+strat] = dict(families=len(families),modes=modes,contrasts=comparisons)
    return out

def run():
    import arena101
    p,m,models,_ = arena101.check()
    plan = read(D/"TIMING_PLAN101.json")
    assert sha(plan["historical_source"]["path"])==plan["historical_source"]["sha256"]
    assert (D/"ARENA_LOCK101.json").exists() and (D/"MULTILOCK101.json").exists(), "Run serially after arenas."
    target = RUN/"TIMING_RAW101.jsonl.gz"
    assert not target.exists() and not target.with_suffix(".gz.partial").exists()
    records, warm, startup = [],[],[]
    with gzip.open(target.with_suffix(".gz.partial"),"wt",compresslevel=3) as output:
        for seed in sorted(map(int,p["models"])):
            t,c = time.perf_counter_ns(),time.process_time_ns()
            ev = old.load_eval(seed)
            ctx = old.nn_setup()
            with native101.NativeResident(ev,bin=native101.NATIVE) as s:
                startup.append(dict(seed=seed,wall_ns=time.perf_counter_ns()-t,python_cpu_ns=time.process_time_ns()-c))
                candidates = [q for q in plan["contexts"] if q["seed"]==seed]
                rng = random.Random(plan["seed"]+seed)
                rng.shuffle(candidates)
                h = next(q["history"] for q in candidates if q["stratum"]=="historical_active")
                for arm in plan["arms"]:
                    for mode in ["NATIVE_LAZY","NATIVE_FULL","NATIVE_REFERENCE","PYTHON"]:
                        r=one(s,h,arm,seed,ctx,m,models,mode)
                        warm.append(dict(seed=seed,arm=arm,mode=mode,**r))
                for q in candidates:
                    for rep in range(plan["repetitions"]):
                        arms=plan["arms"].copy();rng.shuffle(arms)
                        for arm in arms:
                            modes=MODES.copy();rng.shuffle(modes);sig=None
                            for mode in modes:
                                r=one(s,q["history"],arm,seed,ctx,m,models,mode)
                                if sig is None:sig=r["signature"]
                                else:assert r["signature"]==sig,(q["id"],arm,mode)
                                row=dict(id=q["id"],seed=seed,family=q["family"],stratum=q["stratum"],
                                         repetition=rep,arm=arm,mode=mode,**r)
                                records.append(row)
                                output.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
                    output.flush()
                print("TIMING101_CHECKPOINT",seed,len(records),flush=True)
    target.with_suffix(".gz.partial").rename(target)
    assert len(records)==len(plan["contexts"])*len(plan["arms"])*len(MODES)*plan["repetitions"]
    write(RUN/"TIMING_WARMUP101.json",dict(startup=startup,warmup=warm))
    out=dict(plan=sha(D/"TIMING_PLAN101.json"),code=sha(Path(__file__)),
        raw=dict(path=str(target),sha256=sha(target)),queries=len(records),
        physical_calls=sum(r["signature"]["calls"] for r in records),
        parity_mismatches=0,bootstrap_draws=plan["bootstrap_draws"],
        summaries=stats(records,plan),scope=plan["scope"],
        warmup=dict(path=str(RUN/"TIMING_WARMUP101.json"),sha256=sha(RUN/"TIMING_WARMUP101.json")),
        production_claim="Workload paired CPU only; fresh arena audit serialization excluded.")
    write(D/"TIMING101.json",out)
    wp=D/"MATHHARNESS101.json";s=read(wp)
    assert "measured_cost101" not in s
    s["measured_cost101"]=dict(evidence=sha(D/"TIMING101.json"),
        independent_strength_observations=0,summary=out["summaries"])
    write(wp,s)
    print("TIMING101_COMPLETE",len(records),out["physical_calls"],flush=True)

if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    else:
        assert sys.argv[1]=="run"
        run()
