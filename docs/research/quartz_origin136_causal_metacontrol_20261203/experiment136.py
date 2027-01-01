from checkpoint136 import *
import os, collections as C, random, statistics
import reference136 as ref

P = read(D / "PLAN136.json")
NEW = RUN / "mcts_demo136"
OLD = ROOT.parent / "quartz_origin135_priced_metacontrol_run_20261203/mcts_demo135"
assert sha(P["model"]) == P["model_sha"] and NEW.is_file() and OLD.is_file()
os.environ["QUARTZ133_BINARY"] = str(NEW)
os.environ.pop("QUARTZ_ORIGIN134", None)
sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin133_graph_obligation_20261203")
)
import experiment133 as e

e.ref133 = ref
e.RUN = RUN
import torch

torch.set_num_threads(1)
TECH = ("B", "D", "AD", "K", "AK")
PAIRS = (
    ("F10", "F00", 4),
    ("F01", "F00", 12),
    ("F11", "F00", 4),
    ("F11", "F10", 12),
    ("R10", "F00", 4),
    ("R01", "F00", 12),
    ("L10", "F00", 4),
    ("L01", "F00", 12),
)
SKIP = (
    "loop_ns",
    "planner_ns",
    "probe_ns",
    "seed_count",
    "seed_band135",
    "seed_ns135",
    "seed_cpu135",
    "planner_cpu135",
    "probe_cpu135",
    "policy135",
    "optimization135",
    "optimization136",
    "index_entries134",
)


def scrub(x):
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items() if k not in SKIP}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    return x


def resident(z):
    return z["meta"]["resident128"]


def acqu(z):
    r = resident(z)
    return r.get("proof133", {}).get("acquisitions", [])


def core(z, include_skips=False):
    r = resident(z)
    if r["certificate"]:
        return (z["best"], z["ec"], z["it"], r["key"], True)
    p = r["proof133"].copy()
    if not include_skips:
        p["acquisitions"] = [q for q in p["acquisitions"] if not q["skipped"]]
    return (
        z["best"],
        z["ec"],
        z["it"],
        r["key"],
        r["start"],
        r["steps"],
        r["end"],
        scrub(r["proof130"]),
        r["proof131"],
        scrub(p),
    )


def check(z, v):
    r = resident(z)
    if r["certificate"]:
        return C.Counter()
    o = r.get("optimization135")
    assert o is not None and o["variant"] == ("B" if v == "OLD" else v)
    c = C.Counter(loop_cpu135=o["loop_thread_cpu_ns"], loop_samples135=1)
    assert isinstance(o["loop_thread_cpu_ns"], int) and o["loop_thread_cpu_ns"] >= 0
    if ref.is136(v):
        a = r["optimization136"]
        assert a["variant"] == v and a["entry_bytes"] > 0
        assert 0 <= a["epoch"] <= 2 and (v in ("K", "AK") or a["epoch"] == 0)
    for q in acqu(z):
        t = q["policy135"]
        assert t["variant"] == ("B" if v == "OLD" else v)
        c["slots"] += 1
        c["planner_cpu"] += q["planner_cpu135"]
        c["planner_wall"] += q["planner_ns"]
        if q["skipped"]:
            c["declined"] += t["reason"] != "no_plan"
            continue
        assert t["buy"] and (q.get("seed_band135") == 3) == (v in ("AD", "AK"))
        assert 0 < q["logical"] <= (t.get("cap136") or 8)
        c["admitted"] += 1
        c["seed_cpu"] += q["seed_cpu135"]
        c["probe_cpu"] += q["probe_cpu135"]
        c["seed_entries"] += q["seed_count"]
        c["entropy_gain"] += sum(
            math.log((u - l + 1) / (v1 - w + 1)) / math.log(3)
            for (l, u), (w, v1) in zip(q["before"], q["after"])
        )
    assert (
        c["admitted"] <= 2 and r["proof133"]["paid"] <= r["proof133"]["logical"] <= 16
    )
    return c


class Side(e.Side):
    def __init__(self, v):
        self.variant = v
        e.b.RUST_BINARY = str(OLD if v == "OLD" else NEW)
        os.environ["QUARTZ_ORIGIN135"] = (
            "B" if v == "OLD" else v if not ref.is136(v) else ""
        )
        os.environ["QUARTZ_ORIGIN136"] = v if ref.is136(v) else ""
        super().__init__("W")

    def step(self, h, b):
        z, c = super().step(h, b)
        c.update(check(z, self.variant))
        return z, c


def fresh(side, h, b):
    side.reset_game()
    return side.step(h, b)


def at(z, t):
    return next((x for x in acqu(z) if x["at"] == t), None)


def context(z1, z0, t):
    r1, r0 = resident(z1), resident(z0)
    assert r1["key"] == r0["key"] and r1["certificate"] == r0["certificate"]
    if r1["certificate"]:
        assert core(z1) == core(z0)
        return dict(reached=False, planned=False)
    assert r1["start"] == r0["start"] and r1["steps"][:t] == r0["steps"][:t], (
        t,
        r1["key"],
    )
    assert scrub([q for q in acqu(z1) if q["at"] < t]) == scrub(
        [q for q in acqu(z0) if q["at"] < t]
    )
    q1, q0 = at(z1, t), at(z0, t)
    assert (q1 is None) == (q0 is None), (t, r1["key"])
    if q1 is None:
        return dict(reached=False, planned=False)
    for k in ("before", "root_index", "root_goal", "need", "headroom", "path"):
        assert q1.get(k) == q0.get(k), (t, k, q1.get(k), q0.get(k))
    return dict(reached=True, planned=q0.get("need") is not None, need=q0.get("need"))


def outcome(z, c, w, b):
    r = resident(z)
    rg = r.get("proof130", {}).get("chosen_regret", 0)
    cert = bool(r["certificate"] or r.get("proof130", {}).get("witness") is not None)
    paid, logical = c["extra_queries"], c["logical133"]
    cost = P["cost"]
    y = (
        cost["wdl"] * w
        - cost["regret"] * rg
        - cost["nn"] * z["ec"] / (b + 1)
        - cost["fresh"] * paid / 16
        - cost["logical"] * logical / 16
    )
    return dict(
        y=y,
        wdl=w,
        regret=rg,
        cert=cert,
        nn=z["ec"],
        visits=z["it"],
        paid=paid,
        logical=logical,
        move=z["best"],
        immediate=c["regret_gain"],
        epistemic=c.get("entropy_gain", 0),
        cpu=c["cpu_ms"],
        wall=c["wall_ms"],
    )


def continuation(side, h, m):
    hh = h + [m]
    moves = []
    while e.terminal(hh) is None:
        z, c = fresh(side, hh, P["continuation_budget"])
        moves.append([z, c])
        hh = hh + [z["best"]]
    term = e.terminal(hh)
    assert term in (-1, 0)
    return dict(
        move=m,
        history=hh,
        wdl=0 if term == 0 else 1 if (len(hh) - len(h)) % 2 == 1 else -1,
        receipts=moves,
    )


def expected_arm(code, z):
    for i, slot in enumerate((4, 12)):
        q = at(z, slot)
        if q is None or q.get("need") is None:
            continue
        a = ref.action(code, slot, q["need"])
        if a:
            return {1: "F", 2: "R", 3: "L"}[a] + ("10" if slot == 4 else "01")
    return "F00"


def panel(split):
    arms = P["arms"] + ["N", "B"]
    code = None
    if split == "holdout":
        m = read(D / "MODEL136.json")
        code = m["code"]
        assert ref.model_valid(code) and m["calibration_sha"] == sha(
            RUN / "calibration136.jsonl"
        )
        arms = arms + ["V", code]
    sides = {a: Side(a) for a in arms}
    cont = Side("N")
    rng = random.Random(1360 if split == "calibration" else 1361)
    n = 0
    fams = 0
    try:
        with (RUN / f"{split}136.jsonl").open("w") as f:
            for family in P["panels"][split]:
                h = family["moves"].copy()
                b = family["budget"]
                fams += 1
                for ri in range(2):
                    if e.terminal(h) is not None:
                        break
                    order = arms.copy()
                    rng.shuffle(order)
                    rs = {}
                    for a in order:
                        z, c = fresh(sides[a], h, b)
                        rs[a] = (z, c)
                    ctx = {
                        a + "__" + b0 + "__" + str(t): context(rs[a][0], rs[b0][0], t)
                        for a, b0, t in PAIRS
                    }
                    assert core(rs["F00"][0]) == core(rs["N"][0])
                    assert core(rs["F11"][0], True) == core(rs["B"][0], True)
                    if code:
                        expected = expected_arm(code, rs["F00"][0])
                        assert core(rs[code][0]) == core(rs[expected][0]), (
                            code,
                            expected,
                            h,
                        )
                    else:
                        expected = None
                    roll = {
                        m: continuation(cont, h, m)
                        for m in sorted({z["best"] for z, c in rs.values()})
                    }
                    outcomes = {
                        a: outcome(z, c, roll[z["best"]]["wdl"], b)
                        for a, (z, c) in rs.items()
                    }
                    row = dict(
                        family=family["family"],
                        opening=family["moves"],
                        h=h,
                        budget=b,
                        root_index=ri,
                        order=order,
                        results=rs,
                        contexts=ctx,
                        continuations=roll,
                        outcomes=outcomes,
                        model_expected=expected,
                    )
                    f.write(
                        json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                    )
                    f.flush()
                    n += 1
                    # Later state chosen strictly from fixed no-buy continuation.
                    h = roll[rs["N"][0]["best"]]["history"][: len(h) + 2]
                print(split, fams, family["opening_id"], "states", n, flush=True)
    finally:
        for s in [*sides.values(), cont]:
            s.close()
    print(split, "states", n, "families", fams, flush=True)


def timing():
    arms = TECH
    ss = {a: Side(a) for a in arms}
    old = Side("OLD")
    totals = {a: C.Counter() for a in arms}
    families = {}
    matches = 0
    n = 0
    rng = random.Random(1362)
    try:
        with (RUN / "timing136.jsonl").open("w") as f:
            for rr in P["panels"]["timing"]:
                fam = {a: C.Counter() for a in arms}
                for b in (16, 32, 64):
                    order = list(arms)
                    rng.shuffle(order)
                    base = []
                    for rep, order2 in enumerate((order, order[::-1])):
                        h = rr["moves"].copy()
                        for i in range(2):
                            if e.terminal(h) is not None:
                                break
                            rows = {}
                            for a in order2:
                                z, c = fresh(ss[a], h, b)
                                rows[a] = (z, c)
                                totals[a].update(c)
                                fam[a].update(c)
                            sig = core(rows["B"][0], True)
                            for a in arms:
                                assert core(rows[a][0], True) == sig, (a, h, b)
                            if rep == 0:
                                z, _ = fresh(old, h, b)
                                assert core(z, True) == sig
                                n += 1
                                base.append(sig)
                            else:
                                assert sig == base[i]
                                matches += len(arms)
                            f.write(
                                json.dumps(
                                    dict(
                                        family=rr["family"],
                                        h=h,
                                        budget=b,
                                        repeat=rep,
                                        order=order2,
                                        results=rows,
                                    ),
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                            f.flush()
                            h = h + [rows["B"][0]["best"]]
                families[rr["family"]] = fam
                print("TIMING136", rr["opening_id"], flush=True)
    finally:
        for s in [*ss.values(), old]:
            s.close()
    write(
        D / "TIMING136.json",
        dict(
            families=families,
            totals=totals,
            repeat_matches=matches,
            old_matches=n,
            raw_sha=sha(RUN / "timing136.jsonl"),
        ),
    )


def arena():
    code = read(D / "MODEL136.json")["code"]
    summary = {}
    for a, b in ((code, "N"), (code, "B")):
        ss = {a: Side(a), b: Side(b)}
        rows = []
        fam = {}
        try:
            with (RUN / f"arena136_{a}_{b}.jsonl").open("w") as f:
                for r in P["panels"]["arena"]:
                    total = {x: C.Counter() for x in ss}
                    scores = []
                    hs = []
                    for black in (a, b):
                        g = e.game(ss, r["moves"], a, black, 32)
                        g["family"] = r["family"]
                        rows.append(g)
                        scores.append(g["score"])
                        for x, t in g["totals"].items():
                            total[x].update(t)
                        hs.append(g["start"] + [z["best"] for z in g["moves"]])
                        f.write(json.dumps(g, separators=(",", ":")) + "\n")
                        f.flush()
                    fam[r["family"]] = dict(
                        score=sum(scores) / 2,
                        totals=total,
                        trajectories_identical=hs[0] == hs[1],
                    )
                    print("ARENA136", a, b, r["opening_id"], scores, flush=True)
        finally:
            for s in ss.values():
                s.close()
        total = {x: C.Counter() for x in (a, b)}
        for z in fam.values():
            for x, t in z["totals"].items():
                total[x].update(t)
        summary[a + "__" + b] = dict(
            games=len(rows),
            families=fam,
            score=sum(v["score"] for v in fam.values()) / len(fam),
            totals=total,
            raw_sha=sha(RUN / f"arena136_{a}_{b}.jsonl"),
        )
    write(D / "ARENA136.json", summary)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("calibration", "holdout"):
        panel(mode)
    elif mode == "timing":
        timing()
    elif mode == "arena":
        arena()
