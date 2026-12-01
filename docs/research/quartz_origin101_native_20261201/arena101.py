"""Prospective Origin101 same-evaluator arena. No refit or adaptive game selection."""
from paths101 import *
import live95 as old, resident99 as res99, native101, verify_guard101
import time, random, gzip, collections as C, multiprocessing as mp, subprocess
from concurrent.futures import ProcessPoolExecutor

RAP = RUN / "mcts_native101"

def load():
    p = read(D / "PLAN101.json")
    pp, m, _ = old.load()
    models = read(P100 / "NN_MODELS100.json")
    assert p["models"] == pp["models"] and p["rapfi_assets"] == pp["rapfi_assets"]
    assert set(models) == set(native101.ARMS)
    for v in p["models"].values():
        assert sha(v["path"]) == v["sha256"]
    for v in p["rapfi_assets"]:
        assert sha(v["path"]) == v["sha256"]
    return p, m, models

def freeze():
    p, _, _ = load()
    assert read(RUN / "STATE101.json")["stage"] == "C05"
    names = ["PLAN101.json", "FAMILY_EXCLUSION101.json", "native101.py",
             "PROJECTED101.json", "PROJECTION101.json", "verify_guard101.py",
             "arena101.py", "audit_main101.py", "MAIN_ANALYSIS_PLAN101.md",
             "weights101.py", "WEIGHT_UPDATE_PLAN101.md", "timing101.py",
             "TIMING_PLAN101.json", "paths101.py", "BINARY101.json",
             "NATIVE_VERIFY101.json", "MAIN_PREFLIGHT101.json"]
    paths = {D / f for f in names}
    paths |= {RAP, old.NATIVE, P100 / "NN_MODELS100.json"}
    for x in range(95, 101):
        prior = next(D.parent.glob(f"quartz_origin{x}_*"))
        paths.update(prior.glob("*.py"))
    for f in read(D / "SOURCE_PATHS101.json")["paths"]:
        paths.add(ROOT / f)
    for v in p["models"].values():
        paths.add(Path(v["path"]))
    for v in p["rapfi_assets"]:
        paths.add(Path(v["path"]))
    # Frozen prior runtime manifests include the model/config files used by old.load.
    for name in ("ARENA_FREEZE100.json",):
        fr = read(P100 / name)
        paths.add(P100 / name)
        for f, h in fr["files"].items():
            assert sha(f) == h, f
            paths.add(Path(f))
    for module in (old, res99):
        paths.add(Path(module.__file__))
    paths.add(ROOT / "Cargo.lock")
    paths.add(ROOT / "Cargo.toml")
    files = {str(f): sha(f) for f in sorted(paths)}
    out = dict(files=files, nn_arms=p["nn_arms"], rapfi_arms=p["rapfi_arms"],
               workers=p["workers"], planned_games=792, primary_nn_families=16,
               structural_nn_families=8, rapfi_families=16,
               scope="Frozen before prospective games; no outcome refit.")
    target = D / "ARENA_FREEZE101.json"
    assert not target.exists(), "Freeze already exists; investigate explicitly."
    write(target, out)
    print("ARENA_FREEZE101", sha(target), len(files), flush=True)

def check(launch=True):
    fr = read(D / "ARENA_FREEZE101.json")
    for p, h in fr["files"].items():
        assert sha(p) == h, p
    if launch:
        gate = read(D / "ARENA_LAUNCH101.json")
        assert gate["stage"] == "C06"
        assert gate["main_freeze"] == sha(D / "ARENA_FREEZE101.json")
        assert gate["authorized_bounded_games"] == 1296
    return (*load(), fr)

def nn_move(s, h, a, seed, ctx, m, models):
    if a not in native101.ARMS:
        return native101.nn_move(s, h, a, seed, ctx, m, models)
    r = s.paid(h, seed, a, ctx, models=models, audit=True)
    return dict(move=int(r["move"]), calls=r["actual_nn"], visits=r["visits"],
                cap=r["cap"], route=r["kind"], arm=a, history=h.copy(),
                cpu_ns=r["cpu_ns"], wall_ns=r["wall_ns"],
                trace=r.get("readout101", {}).get("trace", []), receipt=r,
                request=r["request101"])

def rap_move(s, h, j, a, m):
    if a in ("D50", "D100", "H50"):
        _, side, w = old.rf.e.replay(h, "freestyle")
        assert w is None
        opt = dict(delta=.5 if a in ("D50", "H50") else 1.,
                   guard=True, audit=False, mask=15)
        if a == "H50":
            opt["guard_delta"] = 1.
        q = dict(cmd="research_rapfi_k48", history=h.copy(),
                 seed=old.rf.e.seed(j, len(h)), cap=64, horizons=None,
                 lock=True, trace=False, budget88=True, resident100=opt)
        t = time.perf_counter_ns()
        c = time.process_time_ns()
        r = s.request(q)
        cpu = time.process_time_ns() - c + sum(r["cpu_ns"])
        assert "error" not in r, r
        verify_guard101.verify_rap(r, q)
        return dict(move=r["best"], calls=r.get("physical_nn", r["NN_calls"]),
                    visits=r["visits"], side=side, history=h.copy(),
                    route=r["cause"], cpu_ns=cpu,
                    wall_ns=time.perf_counter_ns() - t, receipt=r,
                    request=q, arm=a)
    if a == "BROAD4":
        z = res99.rap_move(s, h, j, 4)
        z["arm"] = a
        return z
    assert a == "B128"
    return old.rap_move(s, h, j, a, m)

def nn_game(s, j, seed, color, a, ctx, m, models):
    h, rows, n = j["opening"].copy(), [], s.ev.rows
    while old.outcome(h) is None:
        side = 1 - 2*(len(h) % 2)
        r = nn_move(s, h, a if side == color else "B32", seed, ctx, m, models)
        r["side"] = side
        assert r["move"] not in h and r["history"] == h
        rows.append(r)
        h.append(r["move"])
    assert s.ev.rows - n == sum(r["calls"] for r in rows)
    return dict(job=j, seed=seed, color=color, arm=a, history=h,
                winner=old.outcome(h), rows=rows)

def rap_game(s, j, color, a, m):
    h, rows = j["opening"].copy(), []
    while True:
        _, side, w = old.rf.e.replay(h, "freestyle")
        if w is not None:
            break
        r = rap_move(s, h, j, a if side == color else "B128", m)
        assert r["side"] == side and r["history"] == h and r["move"] not in h
        rows.append(r)
        h.append(r["move"])
    return dict(job=j, color=color, arm=a, history=h, winner=w, rows=rows)

def worker(arg):
    lane, i = arg
    p, m, models, fr = check()
    ct = C.Counter()
    out = RUN / "evidence" / f"{lane}101_{i}.jsonl.gz"
    out.parent.mkdir(exist_ok=True)
    done = RUN / f"{lane}101_{i}_DONE.json"
    if done.exists():
        r = read(done)
        assert out.exists() and sha(out) == r["sha256"]
        assert r["freeze"] == sha(D / "ARENA_FREEZE101.json")
        return r
    assert not out.exists()
    tmp = out.with_suffix(out.suffix + ".partial")
    assert not tmp.exists(), "Partial shard exists; diagnose/preserve before retry."
    if lane == "NN":
        ev, ctx = old.load_eval(i), old.nn_setup()
        server = native101.NativeResident(ev, bin=RAP)
        jobs, base, arms = p["nn"], "B32", fr["nn_arms"]
    else:
        server = old.safe.Server(RAP)
        jobs, base, arms = p["rapfi"][i::2], "B128", fr["rapfi_arms"]
    with server as s, gzip.open(tmp, "wt", compresslevel=3) as f:
        for j in jobs:
            turns = [(base, 1)] + [(a, c) for a in arms for c in j["color_order"]]
            random.Random(2026120110110 + j["id"] + i*100).shuffle(turns)
            for a, c in turns:
                g = (nn_game(s, j, i, c, a, ctx, m, models) if lane == "NN"
                     else rap_game(s, j, c, a, m))
                f.write(json.dumps(g, separators=(",", ":"), allow_nan=False) + "\n")
                ct.update(games=1, moves=len(g["rows"]),
                          calls=sum(r["calls"] for r in g["rows"]))
            f.flush()
            ct["families"] += 1
            print("ARENA101_PROGRESS", lane, i, j["id"], dict(ct), flush=True)
        if lane == "NN":
            assert ev.rows == s.checked == ct["calls"]
    tmp.rename(out)
    r = dict(lane=lane, shard=i, file=str(out.relative_to(RUN)),
             sha256=sha(out), counts=dict(ct),
             freeze=sha(D / "ARENA_FREEZE101.json"))
    write(done, r)
    print("ARENA101_DONE", lane, i, r["counts"], flush=True)
    return r

def smoke():
    # Declared old openings only. No prospective family outcome is exposed.
    p, m, models = load()
    prior = read(P100 / "PLAN100.json")
    ct, rows = C.Counter(), []
    with old.safe.Server(RAP) as s:
        j = prior["rapfi"][0]
        for a in p["rapfi_arms"] + ["B128"]:
            r = rap_move(s, j["opening"], j, a, m)
            rows.append(dict(lane="RAPFI", job=j, row=r))
            ct.update(calls=r["calls"], queries=1)
    with native101.NativeResident(old.load_eval(41), bin=RAP) as s:
        j, ctx = prior["nn"][0], old.nn_setup()
        for a in p["nn_arms"] + ["B32"]:
            r = nn_move(s, j["opening"], a, 41, ctx, m, models)
            r["side"] = 1-2*(len(j["opening"]) % 2)
            rows.append(dict(lane="NN", seed=41, job=j, row=r))
            ct.update(calls=r["calls"], queries=1)
    target = RUN / "MAIN_PREFLIGHT101.json"
    write(target, dict(counts=dict(ct), rows=rows, scope="Old roots only; no new games."))
    write(D / "MAIN_PREFLIGHT101.json",
          dict(file=str(target), sha256=sha(target), counts=dict(ct),
               binary=sha(RAP), arena=sha(Path(__file__))))
    print("MAIN101_PREFLIGHT", dict(ct), flush=True)

def main():
    mode = sys.argv[1]
    if mode == "freeze":
        freeze()
        return
    if mode == "smoke":
        smoke()
        return
    assert mode == "run"
    p, _, _, fr = check()
    jobs = [("RAPFI", 0), ("RAPFI", 1)] + [("NN", i) for i in sorted(map(int, p["models"]))]
    with ProcessPoolExecutor(max_workers=fr["workers"], mp_context=mp.get_context("spawn")) as ex:
        fs = list(ex.map(worker, jobs))
    ct = C.Counter()
    for f in fs:
        ct.update(f["counts"])
    assert ct["games"] == 792
    write(D / "ARENA_LOCK101.json", dict(files=fs, counts=dict(ct),
          freeze=sha(D / "ARENA_FREEZE101.json")))
    print("ARENA101_COMPLETE", dict(ct), flush=True)

if __name__ == "__main__":
    main()
