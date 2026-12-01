"""Prospective same-checkpoint NN arena for the frozen Origin102 information policy."""
from paths102 import *
import collections as C
import gzip
import multiprocessing as mp
import random
from concurrent.futures import ProcessPoolExecutor
import live95 as old
import native101
import native102
import pair102

P100 = D.parent / "quartz_origin100_divergent_20261201"
BIN = RUN / "mcts_native102"

def load():
    p = read(D / "NN_PLAN102.json")
    parent, m, _ = old.load()
    assert p["models"] == parent["models"]
    for a in p["models"].values():
        assert sha(a["path"]) == a["sha256"]
    model = pair102.Model(read(D / "PAIR_MODEL102.json"))
    models100 = read(P100 / "NN_MODELS100.json")
    return p, m, models100, model

def nn_move(s, h, arm, seed, ctx, m, models, model):
    if arm == "B32":
        return native101.nn_move(s, h, arm, seed, ctx, m, models)
    if arm == "PAID_PRIOR":
        r = s.paid(h, seed, arm, ctx, models=models, audit=True)
        return dict(move=int(r["move"]), calls=r["actual_nn"], visits=r["visits"],
                    cap=r["cap"], route=r["kind"], arm=arm, history=h.copy(),
                    cpu_ns=r["cpu_ns"], wall_ns=r["wall_ns"],
                    trace=r.get("readout101", {}).get("trace", []),
                    receipt=r, request=r["request101"])
    assert arm in pair102.PAIR_ARMS
    controller = pair102.Controller(model, seed, arm)
    r = s.information(h, seed, controller, max_visits=2)
    return dict(move=int(r["move"]), calls=r["actual_nn"], visits=r["visits"],
                cap=r["cap"], route=r["kind"], arm=arm, history=h.copy(),
                cpu_ns=r["cpu_ns"], wall_ns=r["wall_ns"], receipt=r,
                request=r["request102"], model_trace102=controller.events)

def game(s, j, seed, color, arm, ctx, m, models, model):
    h, rows, before = j["opening"].copy(), [], s.ev.rows
    while old.outcome(h) is None:
        side = 1 - 2*(len(h) % 2)
        r = nn_move(s, h, arm if side == color else "B32", seed, ctx, m, models, model)
        r["side"] = side
        assert r["move"] not in h and r["history"] == h
        rows.append(r)
        h.append(r["move"])
    assert s.ev.rows-before == sum(r["calls"] for r in rows)
    return dict(job=j, seed=seed, color=color, arm=arm, history=h,
                winner=old.outcome(h), rows=rows)

def smoke():
    p, m, models, model = load()
    prior = read(P101 / "PLAN101.json")
    rows, ct = [], C.Counter()
    ctx = old.nn_setup()
    for seed in (41,101,211):
        with native102.Native102(old.load_eval(seed), bin=BIN) as s:
            for job in (prior["nn"][0], prior["nn"][8], prior["nn"][16]):
                for arm in p["nn_arms"] + ["B32"]:
                    r = nn_move(s, job["opening"], arm, seed, ctx, m, models, model)
                    r["side"] = 1-2*(len(job["opening"]) % 2)
                    rows.append(dict(seed=seed, job=job, row=r))
                    ct.update(queries=1, calls=r["calls"])
    target = RUN / "NN_PREFLIGHT102.json"
    write(target, dict(rows=rows, counts=dict(ct), scope="Old101 roots only; zero fresh games."))
    write(D / "NN_PREFLIGHT102.json", dict(path=str(target), sha256=sha(target),
          counts=dict(ct), arena_sha=sha(__file__), binary_sha=sha(BIN)))
    print("NN_PREFLIGHT102", dict(ct), flush=True)

def freeze():
    p, _, _, _ = load()
    assert read(RUN / "STATE102.json")["stage"] == "C05"
    names = ["NN_PLAN102.json", "NN_FAMILY_EXCLUSION102.json", "plan_nn102.py",
             "nn_arena102.py", "audit_nn102.py", "NN_ANALYSIS_PLAN102.md",
             "native102.py", "verify_native102.py", "NATIVE_VERIFY102.json",
             "PAIR_MODEL102.json", "PAIR_FIT102.json", "PAIR_VERIFY102.json", "pair102.py",
             "paths102.py", "BINARY102.json", "NN_PREFLIGHT102.json",
             "weights102.py", "WEIGHT_UPDATE_PLAN102.md", "TIMING_PLAN102.json", "timing102.py",
             "COMPUTATIONAL_CONTRACT102.md"]
    paths = {D/f for f in names} | {BIN, ROOT/"Cargo.lock", ROOT/"Cargo.toml"}
    for i in range(95,102):
        paths.update(next(D.parent.glob(f"quartz_origin{i}_*")).glob("*.py"))
    sourcepaths = {ROOT/f for f in read(D/"SOURCE_PATHS102.json")["paths"]}
    paths |= sourcepaths
    paths.update(Path(v["path"]) for v in p["models"].values())
    inherited = read(P100/"ARENA_FREEZE100.json")
    changed = {}
    for f, h in inherited["files"].items():
        path = Path(f)
        now = sha(path)
        if now != h:
            assert path in sourcepaths, ("unexpected inherited mutation", f)
            changed[f] = dict(historical=h, current=now)
        paths.add(path)
    paths.add(P100/"ARENA_FREEZE100.json")
    result = dict(files={str(f):sha(f) for f in sorted(paths)},
                  nn_arms=p["nn_arms"], workers=p["workers"], planned_games=936,
                  primary_families=20, structural_families=4,
                  inherited_source_revisions=changed,
                  scope="Frozen before fresh NN games; historical source revisions explicitly separated from frozen assets.")
    target = D/"NN_FREEZE102.json"
    assert not target.exists()
    write(target, result)
    print("NN_FREEZE102", sha(target), len(paths), flush=True)

def check(launch=True):
    fr = read(D/"NN_FREEZE102.json")
    for path, digest in fr["files"].items():
        assert sha(path) == digest, path
    if launch:
        gate = read(D/"ARENA_LAUNCH102.json")
        assert gate["stage"] == "C06" and gate["authorized_bounded_games"] == 1584
        assert gate["nn_freeze"] == sha(D/"NN_FREEZE102.json")
    return (*load(), fr)

def worker(seed):
    p, m, models, model, fr = check()
    target = RUN/"evidence"/f"NN102_{seed}.jsonl.gz"
    target.parent.mkdir(exist_ok=True)
    done = RUN/f"NN102_{seed}_DONE.json"
    if done.exists():
        r = read(done)
        assert sha(target) == r["sha256"] and r["freeze"] == sha(D/"NN_FREEZE102.json")
        return r
    tmp = target.with_suffix(target.suffix+".partial")
    assert not tmp.exists() and not target.exists(), "Preserve and diagnose any partial shard before retry."
    ct = C.Counter()
    ev, ctx = old.load_eval(seed), old.nn_setup()
    with native102.Native102(ev, bin=BIN) as s, gzip.open(tmp,"wt",compresslevel=3) as out:
        for j in p["nn"]:
            turns = [("B32",1)] + [(a,c) for a in p["nn_arms"] for c in j["color_order"]]
            random.Random(2026120110210+j["id"]+seed*100).shuffle(turns)
            for arm,color in turns:
                g = game(s,j,seed,color,arm,ctx,m,models,model)
                out.write(json.dumps(g,separators=(",",":"),allow_nan=False)+"\n")
                ct.update(games=1,moves=len(g["rows"]),calls=sum(r["calls"] for r in g["rows"]))
            out.flush()
            ct["families"] += 1
            print("NN102_PROGRESS",seed,j["id"],dict(ct),flush=True)
        assert ev.rows == s.checked == ct["calls"]
    tmp.rename(target)
    result = dict(lane="NN",shard=seed,file=str(target.relative_to(RUN)),sha256=sha(target),
                  counts=dict(ct),freeze=sha(D/"NN_FREEZE102.json"))
    write(done,result)
    return result

def main():
    mode = sys.argv[1]
    if mode == "smoke":
        return smoke()
    if mode == "freeze":
        return freeze()
    assert mode == "run"
    p,_,_,_,fr = check()
    with ProcessPoolExecutor(max_workers=fr["workers"],mp_context=mp.get_context("spawn")) as ex:
        files = list(ex.map(worker,sorted(map(int,p["models"]))))
    ct = C.Counter()
    for f in files:
        ct.update(f["counts"])
    assert ct["games"] == 936
    write(D/"NN_LOCK102.json",dict(files=files,counts=dict(ct),freeze=sha(D/"NN_FREEZE102.json")))
    print("NN102_COMPLETE",dict(ct),flush=True)

if __name__ == "__main__":
    main()
