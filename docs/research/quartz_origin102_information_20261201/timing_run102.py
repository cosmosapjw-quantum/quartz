"""Serial Origin102 cost measurement on preselected historical roots."""
import argparse
import collections
import gzip
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

from paths102 import D, RUN, read, sha, write


DATA = RUN / "theory/PAIRED_HISTORICAL_ROOTS102.jsonl"
PLAN = D / "TIMING_PLAN102.json"
TARGET = RUN / "timing/TIMING_RAW102.jsonl.gz"
EXPECTED_DATA = "6a709e3d19a4e45d47712e39d9f50aa3215380197778fa60610ca1e73ea8949a"
ARMS = ["B32","PAID_PRIOR","CAL_PRIOR","FIXED_ADD","FIXED_FULL","KG_ADD","KG_FULL"]
SEED = 2026120110281
METRICS = ("calls","visits","cpu_ns","wall_ns","wire_read_bytes","wire_write_bytes","wire_bytes")
CONTRASTS = [(a,"B32") for a in ARMS[1:]] + [(a,"PAID_PRIOR") for a in ARMS[2:]] + [
    ("FIXED_ADD","CAL_PRIOR"),("FIXED_FULL","CAL_PRIOR"),("KG_ADD","CAL_PRIOR"),
    ("KG_FULL","CAL_PRIOR"),("FIXED_FULL","FIXED_ADD"),("KG_FULL","KG_ADD"),
    ("KG_ADD","FIXED_ADD"),("KG_FULL","FIXED_FULL")]


def family_digest(family):
    return hashlib.sha256(family.encode("utf-8")).hexdigest()


def plan():
    if sha(DATA) != EXPECTED_DATA:
        raise ValueError("historical data changed")
    selected = {}
    for line in DATA.read_text().splitlines():
        item = json.loads(line)
        family = item["family"]
        key = (item["seed"], tuple(item["history"]))
        if family not in selected or key < selected[family]:
            selected[family] = key
    order = sorted(selected, key=lambda f:(family_digest(f), f))[:24]
    if len(order) != 24:
        raise ValueError("expected 24 distinct historical families")
    rng = random.Random(SEED)
    contexts = []
    for rank,f in enumerate(order):
        seed,history = selected[f]
        rounds = []
        for rep in (-1,0,1,2):
            arms = ARMS.copy()
            rng.shuffle(arms)
            rounds.append(dict(rep=rep,arms=arms))
        contexts.append(dict(rank=rank,family=f,family_sha256=family_digest(f),
                             seed=seed,history=list(history),rounds=rounds))
    p = dict(schema="origin102-historical-timing-v1",code_sha256=sha(__file__),
             historical=dict(path=str(DATA),sha256=EXPECTED_DATA),arms=ARMS,contexts=contexts,
             selection="First 24 distinct UTF-8 family strings by SHA-256 then string; lexicographically minimum (integer seed, integer history tuple) for each family. Uses no model or outcome.",
             order="Checkpoint ascending, then family rank ascending. The four round orders for each family are allocated by SHA rank with random.Random(order_seed).shuffle.",
             first_query="rep=-1: one first query per context and arm; separate from measured repetitions 0..2. First-in-process and first-in-process-arm also marked.",
             order_seed=SEED,bootstrap_seed=SEED,draws=8192,measured_repetitions=3,
             prospective_games=0,independent_strength_observations=0,
             raw_queries=24*7*4,measured_queries=24*7*3,contrasts=CONTRASTS,metrics=METRICS,
             scope="Historical matched root calls through the frozen nn_arena102.nn_move audited production path, real checkpoint evaluator. One synchronous worker, after all arenas. Workload-specific cost only.",
             cpu="Python process CPU plus resident native process CPU around common nn_move boundary, including NN callbacks; wall uses monotonic performance clock. Setup and first queries excluded from repeat summaries.",
             wire="Native JSON-line request plus response bytes, including NN callback IPC; summed and separate direction counters.",
             bootstrap="Average three repeats within each family/arm. Equal weight for 24 families; common normalized random.Random(bootstrap_seed).expovariate(1) draws for every paired metric/contrast. Report 2.5%, median, 97.5% linear quantiles.",
             validation="Validate complete NN freeze and launch identity before measurements. Retain compact receipt signatures and require repeat identity per family/arm. Record startup costs separately.")
    # Idempotent only for the identical plan. Preserve an already frozen selection.
    canonical = json.loads(json.dumps(p))
    if PLAN.exists() and read(PLAN) != canonical:
        raise ValueError("existing timing plan differs")
    if not PLAN.exists():
        write(PLAN,p)
    print("TIMING_PLAN102",sha(PLAN),len(contexts),p["raw_queries"],flush=True)


def timed_setup(fn):
    t,c = time.perf_counter_ns(),time.process_time_ns()
    result = fn()
    return result, dict(wall_ns=time.perf_counter_ns()-t,python_cpu_ns=time.process_time_ns()-c)


def receipt_signature(row):
    r = row["receipt"]
    key = dict(move=row["move"],visits=row["visits"],calls=row["calls"],route=row["route"],
               cache=r.get("cache_receipt"),pair_batches=r.get("batches102"),model_trace=row.get("model_trace102"))
    encoded = json.dumps(key,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def query(arena,s,q,arm,ctx,m,legacy,model):
    wi,wo,rows = s.wire_in,s.wire_out,s.ev.rows
    wp,cp,rp = time.perf_counter_ns(),time.process_time_ns(),time.clock_gettime_ns(s.clock)
    result = arena.nn_move(s,q["history"],arm,q["seed"],ctx,m,legacy,model)
    rust = time.clock_gettime_ns(s.clock)-rp
    python = time.process_time_ns()-cp
    wall = time.perf_counter_ns()-wp
    assert result["history"]==q["history"] and result["calls"]==s.ev.rows-rows
    rd,wr = s.wire_in-wi,s.wire_out-wo
    return dict(move=result["move"],visits=result["visits"],calls=result["calls"],cap=result["cap"],
                route=result["route"],cpu_ns=rust+python,python_cpu_ns=python,native_cpu_ns=rust,
                wall_ns=wall,wire_read_bytes=rd,wire_write_bytes=wr,wire_bytes=rd+wr,
                embedded_cpu_ns=result["cpu_ns"],embedded_wall_ns=result["wall_ns"],
                receipt_signature=receipt_signature(result))


def summaries(rows,p):
    import numpy as np
    families = sorted(q["family"] for q in p["contexts"])
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["family"],row["arm"]].append(row)
    repeats = {f:{} for f in families}
    for f in families:
        for arm in ARMS:
            rs = groups[f,arm]
            if sorted(r["rep"] for r in rs)!=[0,1,2]:
                raise ValueError("incomplete family/arm repetitions")
            repeats[f][arm] = {k:statistics.mean(r[k] for r in rs) for k in METRICS}
    # One matrix for every metric/contrast, matching the family-level Exp(1) generator.
    rng = random.Random(p["bootstrap_seed"])
    draws = np.array([[rng.expovariate(1.) for f in families] for _ in range(p["draws"])])
    draws /= draws.sum(axis=1,keepdims=True)
    arms = {a:{k:statistics.mean(repeats[f][a][k] for f in families) for k in METRICS} for a in ARMS}
    contrasts = {}
    for a,b in p["contrasts"]:
        pair = {}
        for k in METRICS:
            x = np.array([repeats[f][a][k]-repeats[f][b][k] for f in families])
            sample = draws @ x
            pair[k] = dict(mean=float(np.mean(x)),q025_q50_q975=np.quantile(sample,[.025,.5,.975]).tolist(),
                           probability_lower=float(np.mean(sample<0)))
        contrasts[a+"-"+b] = pair
    return dict(family_repeat_means=repeats,arms=arms,contrasts=contrasts)


def write_report(out):
    lines = ["# Origin102 serial matched-root cost", "",
             f'The measured workload contains {out["measured_queries"]} requests from {out["families"]} historical opening families. Each arm replayed each root three times. The {out["first_queries"]} first context/arm requests and process setup costs are reported separately.', "",
             "| Arm | Calls | Visits | Own CPU (ms) | Wall (ms) | Bridge bytes |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm,z in out["summaries"]["arms"].items():
        lines.append(f'| {arm} | {z["calls"]:.3f} | {z["visits"]:.3f} | {z["cpu_ns"]/1e6:.4f} | {z["wall_ns"]/1e6:.4f} | {z["wire_bytes"]:.1f} |')
    lines += ["","Each value is the equal-family mean per measured query through the frozen audited arena entry point.",
              "","| Matched contrast | CPU difference (ms) | 95% family bootstrap interval (ms) |",
              "|---|---:|---:|"]
    for name,z in out["summaries"]["contrasts"].items():
        cpu=z["cpu_ns"]
        lo,_,hi=cpu["q025_q50_q975"]
        lines.append(f'| {name} | {cpu["mean"]/1e6:.4f} | [{lo/1e6:.4f}, {hi/1e6:.4f}] |')
    lines += ["","The Bayesian bootstrap uses 8,192 shared Dirichlet draws over the observed families. TIMING102.json contains all cost contrasts and intervals, the family means, startup measurements and raw receipt identity. This replay contributes zero game-strength observations.",""]
    (D/"TIMING102.md").write_text("\n".join(lines))


def run():
    import nn_arena102 as arena
    p = read(PLAN)
    freeze = D/"NN_FREEZE102.json"
    fr = read(freeze)
    amendment = read(D/"TIMING_EXECUTION102.json")
    original = D/"timing102.py"
    assert sha(__file__) == amendment["corrected_source_sha256"]
    assert sha(original) == amendment["original_source_sha256"] == p["code_sha256"]
    assert sha(PLAN) == amendment["original_plan_sha256"]
    assert sha(freeze) == amendment["original_nn_freeze_sha256"]
    if sha(DATA)!=EXPECTED_DATA:
        raise ValueError("timing historical input changed")
    for path,digest in fr["files"].items():
        if sha(path)!=digest:
            raise ValueError(f"frozen input changed: {path}")
    for path in (PLAN,original):
        assert str(path) in fr["files"]
    assert read(D/"ARENA_LAUNCH102.json")["nn_freeze"]==sha(freeze)
    for name in ("NN_LOCK102.json","MULTILOCK102.json","RAPFILOCK102.json"):
        assert (D/name).is_file(), "serial measurement follows arena completion"
    state = read(RUN/"STATE102.json")["stage"]
    assert state in ("C07","C08","C09","C10"), "serial run follows C07"
    TARGET.parent.mkdir(parents=True,exist_ok=True)
    partial = TARGET.with_suffix(TARGET.suffix+".partial")
    if TARGET.exists() or (D/"TIMING102.json").exists():
        raise FileExistsError("existing timing result")
    startup = []
    (_,m,legacy,model),load_times = timed_setup(arena.load)
    rows = []
    signatures = {}
    with gzip.open(partial,"xt",compresslevel=3) as stream:
        for seed in sorted({q["seed"] for q in p["contexts"]}):
            ev,ev_t = timed_setup(lambda:arena.old.load_eval(seed))
            ctx,ctx_t = timed_setup(arena.old.nn_setup)
            server,spawn_t = timed_setup(lambda:arena.native102.Native102(ev,bin=arena.BIN))
            first_arm = set()
            with server as s:
                spawn_t["resident_cpu_since_birth_ns"] = time.clock_gettime_ns(s.clock)
                startup.append(dict(seed=seed,checkpoint_load=ev_t,policy_context_load=ctx_t,resident_spawn=spawn_t))
                initial_rows=ev.rows
                for q in [q for q in p["contexts"] if q["seed"]==seed]:
                    for rnd in q["rounds"]:
                        for pos,arm in enumerate(rnd["arms"]):
                            row = query(arena,s,q,arm,ctx,m,legacy,model)
                            key = (q["family"],arm)
                            if key in signatures and signatures[key] != row["receipt_signature"]:
                                raise ValueError(f"replay signature drift: {key} rep {rnd['rep']}")
                            signatures[key] = row["receipt_signature"]
                            row.update(seed=seed,family=q["family"],rank=q["rank"],history=q["history"],
                                       rep=rnd["rep"],position=pos,arm=arm,first_process_query=not first_arm,
                                       first_process_arm=arm not in first_arm,first_context_arm=rnd["rep"]==-1)
                            first_arm.add(arm)
                            rows.append(row)
                            stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
                    stream.flush()
                assert ev.rows-initial_rows==sum(r["calls"] for r in rows if r["seed"]==seed)
    assert len(rows)==p["raw_queries"]
    measured=[r for r in rows if r["rep"]>=0]
    first=[r for r in rows if r["rep"]==-1]
    summary=summaries(measured,p)
    partial.rename(TARGET)
    out = dict(schema=p["schema"],plan_sha256=sha(PLAN),code_sha256=sha(__file__),
               execution_amendment_sha256=sha(D/"TIMING_EXECUTION102.json"),
               original_code_sha256=sha(original),
               nn_freeze_sha256=sha(freeze),frozen_files_validated=len(fr["files"]),historical_sha256=EXPECTED_DATA,
               physical_calls_including_first=sum(r["calls"] for r in rows),raw_queries=len(rows),
               measured_queries=len(measured),first_queries=len(first),families=len(p["contexts"]),
               policy_model_bundle_load=load_times,by_checkpoint_startup=startup,
               first_context_arm_means={a:{k:statistics.mean(r[k] for r in first if r["arm"]==a) for k in METRICS} for a in ARMS},
               raw=dict(path=str(TARGET),sha256=sha(TARGET)),bootstrap_seed=SEED,draws=p["draws"],
               summaries=summary,independent_strength_observations=0,scope=p["scope"])
    write(D/"TIMING102.json",out)
    write_report(out)
    print("TIMING102_COMPLETE",sha(D/"TIMING102.json"),len(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=parser.parse_args()
    if args.plan:
        raise ValueError("Original selection plan is immutable; this entry point only executes it.")
    run()
