from checkpoint142 import *
import os, random, collections as C, statistics as st

P = read(D / "PLAN142.json")
E = read(D / "ENGINES142.json")
os.environ.update(
    QUARTZ_NO_COMPILE="1",
    QUARTZ_DISABLE_NN_CACHE="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    P2_RECORD_POLICY="1",
    P2_RUST_BINARY=str(RUN / "mcts_demo142"),
)
sys.path.insert(0, str(ROOT / "scripts/p2"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import p2bench as pb
import heldout_openings as ho
import numpy as np, torch

torch.set_num_threads(1)
pb.RECORD_POLICY = True
for model in P["a1_models"]:
    x = E["external"]["NN7_" + model]
    assert sha(x["path"]) == x["sha256"]
    pb.MODELS[model] = (x["path"], x["sha256"])


def openings():
    root = ROOT.parent / "quartz_p2_native_20261201/results_p2"
    seen, fs = ho.recorded_four_stone_positions(str(root))
    historical = json.loads(
        subprocess.check_output(
            [
                "git",
                "show",
                "af2f4c19:docs/research/quartz_p2_native_20261201/heldout_openings.json",
            ],
            cwd=ROOT,
        )
    )
    for o in historical["openings"]:
        a = o["moves"]
        seen.add(pb.canonical(a[::2], a[1::2]))
    # Exclude explicit four-stone opening lists from the immediately preceding local research docs.
    for p in (ROOT / "docs/research").glob("*/*.json"):
        if "opening" not in p.name.lower() and "plan" not in p.name.lower():
            continue
        try:
            x = read(p)
        except (ValueError, OSError):
            continue

        def walk(v):
            if isinstance(v, dict):
                for k, z in v.items():
                    if (
                        k in ("moves", "h", "history", "start")
                        and isinstance(z, list)
                        and len(z) == 4
                        and all(type(q) == int and 0 <= q < 49 for q in z)
                        and len(set(z)) == 4
                    ):
                        seen.add(pb.canonical(z[::2], z[1::2]))
                    elif k in (
                        "openings",
                        "rows",
                        "panels",
                        "calibration",
                        "test",
                        "heldout",
                        "dev",
                        "arena",
                        "train",
                    ):
                        walk(z)
            elif isinstance(v, list):
                for z in v:
                    walk(z)

        walk(x)
    rng = random.Random(14220261203)
    n0 = len(seen)
    out = {}
    for sp, n in (("calibration", P["a1_cal_roots"]), ("arena", P["a1_arena_pairs"])):
        rs = []
        while len(rs) < n:
            a = rng.sample(range(49), 4)
            k = pb.canonical(a[::2], a[1::2])
            if k in seen:
                continue
            seen.add(k)
            b, w = k
            a = [b[0], w[0], b[1], w[1]]
            rs.append(
                dict(
                    opening_id="O4_" + "_".join(f"{x:02}" for x in a), moves=a, split=sp
                )
            )
        out[sp] = rs
    write(
        D / "A1OPEN142.json",
        dict(
            splits=out,
            excluded=n0,
            historical_source_files=fs,
            scope="D4 distinct from inspected P2 4-stone corpus and explicit prior opening lists; not exhaustive exclusion of all past downstream positions",
        ),
    )


def gate_config(g):
    return {} if g is None else dict(origin142_slot=g[0], origin142_share_bp=g[1])


class Side(pb.Side):
    def __init__(self, spec, model, g=None):
        super().__init__(spec, model)
        self.gate = g

    def move(self, b, p, state_meta=None):
        x = dict(state_meta or {})
        x.update(gate_config(self.gate))
        r = super().move(b, p, state_meta=x)
        check_move(
            r, b, p, self.gate, int(self.cfg["iters"]), int(self.cfg["n_threads"])
        )
        return r


def check_move(r, b, p, g, iters, threads):
    assert r["rows"] == r["ec"] and not r.get("server_restart"), r
    assert r["best"] in range(49) and b[r["best"]] == 0, r
    assert r["it"] <= iters + threads - 1, r
    v = (r.get("meta") or {}).get("origin142")
    if v is not None:
        assert (
            g
            and [v["slot"], v["threshold_bp"]] == g
            and v["final_evals"] == r["ec"]
            and v["final_best"] == r["best"]
        )
        assert v["checked"] == (v["snapshot"] is not None)
        if v["checked"]:
            s = v["snapshot"]
            assert (
                s["at"] >= g[0]
                and s["at"] <= v["final_visits"]
                and s["total"] == sum(s["counts"])
            )
            assert s["share_bp"] == (
                10000 * s["chosen_n"] // s["total"] if s["total"] else 0
            )
            assert s["fired"] == v["halt"]
            if v["halt"]:
                assert s["share_bp"] >= g[1] and r["stop"] == "Origin142ApproximateHalt"
        else:
            assert not v["halt"]
    elif g is not None:
        # Root exact certificate short-circuit before the controller, allowed only C3LI.
        assert r["rows"] == 0 or r["stop"] in ("meta_certificate", "MetaCertificate"), r


def board(o):
    b = np.zeros(49, dtype=np.int8)
    for i, m in enumerate(o["moves"]):
        assert b[m] == 0
        b[m] = 1 if i % 2 == 0 else -1
    return b


def tactical_safe(b, p, a):
    legal = [int(i) for i in np.flatnonzero(b == 0)]

    def win(m, c, z=b):
        return pb.winner_after(z, m, c)  # winner_after assumes own center implicit

    wins = [m for m in legal if win(m, p)]
    if wins:
        return a in wins
    threats = [m for m in legal if win(m, -p)]
    if not threats:
        return True

    def safe(m):
        z = b.copy()
        z[m] = p
        return not any(pb.winner_after(z, k, -p) for k in np.flatnonzero(z == 0))

    safe_moves = [m for m in legal if safe(m)]
    return not safe_moves or a in safe_moves


def cal_model(model):
    o = read(D / "A1OPEN142.json")["splits"]["calibration"]
    s = {a: Side(a + "@64", model) for a in ("A1", "C3LI")}
    s["REF"] = Side("A1@128", model)
    # Side instances reuse model/server across gates; request-scoped fields do not leak.
    rr = []
    try:
        for z in o:
            b = board(z)
            res = {a: s[a].move(b, 1) for a in ("A1", "C3LI", "REF")}
            for a in ("A1", "C3LI"):
                for g in P["a1_gates"]:
                    s[a].gate = g
                    res[a + ":" + str(g[0]) + ":" + str(g[1])] = s[a].move(b, 1)
                s[a].gate = None
            rr.append(dict(opening=z, results=res))
    finally:
        for v in s.values():
            v.close()
    write(RUN / f"a1_cal_{model}.json", rr)
    print("A1 CAL", model, len(rr), flush=True)


def select():
    choices = {}
    for model in P["a1_models"]:
        rr = read(RUN / f"a1_cal_{model}.json")
        assert len(rr) == P["a1_cal_roots"]
        choices[model] = {}
        for a in ("A1", "C3LI"):
            opts = []
            for g in P["a1_gates"]:
                key = a + ":" + str(g[0]) + ":" + str(g[1])
                miss = base_miss = unsafe = base_unsafe = stops = saved = 0
                for z in rr:
                    b = board(z["opening"])
                    r = z["results"]
                    ref = dict(r["REF"].get("pi", []))
                    mx = max(ref.values(), default=0)

                    def bad(q):
                        return q["best"] not in ref or ref[q["best"]] < 0.5 * mx

                    v = r[key]
                    base = r[a]
                    miss += bad(v)
                    base_miss += bad(base)
                    unsafe += not tactical_safe(b, 1, v["best"])
                    base_unsafe += not tactical_safe(b, 1, base["best"])
                    stops += bool(
                        (v.get("meta") or {}).get("origin142", {}).get("halt", False)
                    )
                    saved += base["rows"] - v["rows"]
                opts.append(
                    dict(
                        gate=g,
                        stops=stops,
                        saved=saved,
                        miss=miss,
                        base_miss=base_miss,
                        unsafe=unsafe,
                        base_unsafe=base_unsafe,
                        eligible=stops >= 3
                        and saved > 0
                        and miss <= base_miss
                        and unsafe <= base_unsafe,
                    )
                )
            good = [z for z in opts if z["eligible"]]
            chosen = (
                max(
                    good,
                    key=lambda z: (z["saved"], -z["miss"], z["gate"][1], -z["gate"][0]),
                )
                if good
                else None
            )
            choices[model][a] = dict(choice=chosen, candidates=opts)
    write(
        D / "A1SELECT142.json",
        dict(
            models=choices,
            sources={m: sha(RUN / f"a1_cal_{m}.json") for m in choices},
            scope=P["a1_gate_choice"],
        ),
    )
    print(
        "A1 SELECT",
        {m: {a: v["choice"] for a, v in z.items()} for m, z in choices.items()},
        flush=True,
    )


def arena_model(model):
    choices = read(D / "A1SELECT142.json")["models"][model]
    g = {a: (z["choice"]["gate"] if z["choice"] else None) for a, z in choices.items()}
    o = read(D / "A1OPEN142.json")["splits"]["arena"]
    out = []
    skipped = []
    for comp in P["a1_comparisons"]:
        x, y = comp.split(":")
        base = {"A1": "A1", "C3LI": "C3LI", "V": "A1", "VC": "C3LI"}
        gg = g[base[x]] if x in ("V", "VC") else None
        if x in ("V", "VC") and gg is None:
            skipped.append(comp)
            continue
        sides = {
            "X": Side(base[x] + "@64", model, gg),
            "Y": Side(base[y] + "@64", model),
        }
        try:
            for op in o:
                for xb in (True, False):
                    score, moves = pb.play(sides, op, xb)
                    agg = {}
                    for a in ("X", "Y"):
                        ms = [r for r in moves if r["side"] == a]
                        agg[a] = dict(
                            moves=len(ms),
                            rows=sum(r["rows"] for r in ms),
                            ec=sum(r["ec"] for r in ms),
                            wall_ms=sum(r["wall_ms"] for r in ms),
                            cpu_ms=sum(r["srv_cpu_ms"] + r["py_cpu_ms"] for r in ms),
                            halts=sum(
                                bool(
                                    (r.get("meta") or {})
                                    .get("origin142", {})
                                    .get("halt", False)
                                )
                                for r in ms
                            ),
                        )
                    out.append(
                        dict(
                            model=model,
                            comparison=comp,
                            gate=gg,
                            opening=op,
                            x_black=xb,
                            x_score=score,
                            agg=agg,
                            moves=moves,
                            manifest={a: v.manifest_hash for a, v in sides.items()},
                        )
                    )
        finally:
            for v in sides.values():
                v.close()
        print("A1 ARENA", model, comp, len(out), flush=True)
    write(RUN / f"a1_arena_{model}.json", dict(rows=out, skipped=skipped))


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "openings":
        openings()
    elif op == "cal":
        cal_model(sys.argv[2])
    elif op == "select":
        select()
    elif op == "arena":
        arena_model(sys.argv[2])
    else:
        raise ValueError(op)
