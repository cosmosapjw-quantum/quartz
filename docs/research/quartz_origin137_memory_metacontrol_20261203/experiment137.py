from checkpoint137 import *
import os, collections as C, random, statistics
import reference137 as ref

P = read(D / "PLAN137.json")
NEW = RUN / "mcts_demo137"
OLD = ROOT.parent / "quartz_origin136_causal_metacontrol_run_20261203/mcts_demo136"
assert sha(P["model"]) == P["model_sha"] and NEW.is_file() and OLD.is_file()
sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin136_causal_metacontrol_20261203")
)
import experiment136 as prior

e = prior.e
e.ref133 = ref
e.RUN = RUN
os.environ["QUARTZ133_BINARY"] = str(NEW)
os.environ.pop("QUARTZ_ORIGIN134", None)
resident = prior.resident
acqu = prior.acqu
core = prior.core
TECH = ("B", "D", "AD", "K", "AK", "Q", "AQ")


def memory_remove(h, z, mem, spec):
    r = resident(z)
    receipt = r.get("memory137")
    if spec and not r["certificate"] and len(h) == int(spec.split(":", 1)[0]):
        ply, selection = spec.split(":", 1)

        def drop(k, c):
            if selection == "all":
                return True
            if selection == "probe":
                return c["probe"]
            if selection == "nonprobe":
                return not c["probe"]
            a = selection.split(":")
            assert len(a) == 4 and a[0] == "drop"
            return tuple(map(int, a[1:])) == tuple(k)

        gone = sorted((c for k, c in mem.items() if drop(k, c)), key=lambda c: c["key"])
        expected = dict(
            ply=int(ply),
            selection=selection,
            before=len(mem),
            after=len(mem) - len(gone),
            removed=gone,
        )
        assert receipt == expected, (h, spec, receipt, expected)
        for c in gone:
            del mem[e.rulekey(tuple(c["key"]))]
        return len(gone)
    assert receipt is None, (h, spec, receipt)
    return 0


# Live replay in e.Side uses the original reference implementation. Abstraction
# over experiment metadata is only for authenticated deletion before normal replay.
orig_verify = e.verify
expected_spec = ""


def verify(h, z, arm, b, mem):
    n = memory_remove(h, z, mem, expected_spec)
    c = orig_verify(h, z, arm, b, mem)
    if n:
        c["memory_deleted137"] = n
    return c


e.verify = verify


def check(z, v):
    r = resident(z)
    if r["certificate"]:
        return C.Counter()
    o = r["optimization135"]
    assert o["variant"] == ("B" if v == "OLD" else v)
    assert isinstance(o["loop_thread_cpu_ns"], int) and o["loop_thread_cpu_ns"] >= 0
    c = C.Counter(loop_cpu135=o["loop_thread_cpu_ns"], loop_samples135=1)
    if ref.is136(v):
        a = r["optimization136"]
        assert a["variant"] == v and a["entry_bytes"] == 72
        assert 0 <= a["epoch"] <= 2 and (v in ("K", "AK") or a["epoch"] == 0)
    for q in acqu(z):
        t = q["policy135"]
        assert t["variant"] == ("B" if v == "OLD" else v)
        c["slots"] += 1
        c["planner_cpu"] += q["planner_cpu135"]
        c["planner_wall"] += q["planner_ns"]
        if "feature137" in q:
            f = q["feature137"]
            c["feature137"] += 1
            c["goal_cert137"] += f["goal_cert"]
            c["any_cert137"] += f["any_cert"]
            c["pivot137"] += f["pivot"]
        if q["skipped"]:
            c["declined"] += t["reason"] != "no_plan"
            continue
        assert t["buy"] and (q.get("seed_band135") == 3) == (v in ("AD", "AK", "AQ"))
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
    def __init__(self, v, spec=""):
        self.variant = v
        self.ablation_spec = spec
        e.b.RUST_BINARY = str(OLD if v == "OLD" else NEW)
        os.environ["QUARTZ_ORIGIN135"] = (
            "B" if v == "OLD" else v if not ref.is136(v) else ""
        )
        os.environ["QUARTZ_ORIGIN136"] = v if ref.is136(v) else ""
        os.environ["QUARTZ_MEMORY137"] = spec
        super().__init__("W")

    def step(self, h, b):
        global expected_spec
        expected_spec = self.ablation_spec
        try:
            z, c = super().step(h, b)
        finally:
            expected_spec = ""
        c.update(check(z, self.variant))
        return z, c


def fresh(s, h, b):
    s.reset_game()
    return s.step(h, b)


def replay(h, z, v, b, c, m=None, spec=""):
    global expected_spec
    expected_spec = spec
    try:
        ct = verify(h, z, "W", b, {} if m is None else m)
    finally:
        expected_spec = ""
    ct.update(check(z, v))
    assert dict(ct) == c, (h, v, ct, c)
    return ct


def outcome(z, c, w, b):
    return prior.outcome(z, C.Counter(c), w, b)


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
        wdl=0 if term == 0 else 1 if (len(hh) - len(h)) % 2 else -1,
        receipts=moves,
    )


def behavior(z):
    r = resident(z)
    if r["certificate"]:
        return (z["best"], z["ec"], z["it"], True)
    return (
        z["best"],
        z["ec"],
        z["it"],
        r["steps"],
        r["end"],
        r["proof130"]["bounds"],
        r["proof130"]["witness"],
        r["proof130"]["stop"],
    )


def fixtures():
    arms = P["arms"]
    ss = {a: Side(a) for a in arms}
    cont = Side("N")
    try:
        h = P["fixtures"]["leaf"]
        rs = {a: fresh(s, h, 32) for a, s in ss.items()}
        rolls = {
            m: continuation(cont, h, m)
            for m in sorted({z["best"] for z, c in rs.values()})
        }
        out = {
            a: outcome(z, c, rolls[z["best"]]["wdl"], 32) for a, (z, c) in rs.items()
        }
        assert out["N"]["nn"] == 30 and out["L10"]["nn"] == 5
        write(
            RUN / "leaf_fixture137.json",
            dict(h=h, budget=32, results=rs, continuations=rolls, outcomes=out),
        )
        print(
            "LEAF_FIXTURE",
            [(a, o["nn"], o["paid"], o["move"], o["wdl"]) for a, o in out.items()],
            flush=True,
        )
    finally:
        for s in [*ss.values(), cont]:
            s.close()
    h = P["fixtures"]["memory"]
    start = h[:4]
    # Exact keys from authenticated prior fixture; selection removes only if stored.
    specs = {
        "Mretain": ("M0300", "", False),
        "Mreset": ("M0300", "", True),
        "Mall": ("M0300", "6:all", False),
        "Mprobe": ("M0300", "6:probe", False),
        "Mnonprobe": ("M0300", "6:nonprobe", False),
        "Mdrop1": ("M0300", "6:drop:4326408:549772623872:1", False),
        "Mdrop2": ("M0300", "6:drop:33686536:549772623872:1", False),
        "Nretain": ("N", "", False),
        "Nreset": ("N", "", True),
    }
    rs = {}
    ss = {a: Side(v, s) for a, (v, s, reset) in specs.items()}
    try:
        for a, (v, spec, reset) in specs.items():
            side = ss[a]
            first = fresh(side, start, 32)
            if reset:
                side.reset_game()
            second = side.step(h, 32)
            rs[a] = dict(variant=v, spec=spec, reset=reset, first=first, second=second)
        for a, x in rs.items():
            if a.startswith("M"):
                assert core(x["first"][0]) == core(rs["Mretain"]["first"][0])
            else:
                assert core(x["first"][0]) == core(rs["Nretain"]["first"][0])
        assert (
            rs["Mretain"]["second"][0]["ec"] == 5
            and rs["Nretain"]["second"][0]["ec"] == 7
        )
        assert behavior(rs["Mreset"]["second"][0]) == behavior(rs["Mall"]["second"][0])
        write(
            RUN / "memory_fixture137.json",
            dict(start=start, h=h, budget=32, results=rs),
        )
        print(
            "MEMORY_FIXTURE",
            [
                (
                    a,
                    x["first"][0]["ec"],
                    x["second"][0]["ec"],
                    x["first"][1]["extra_queries"],
                    len(
                        resident(x["second"][0]).get("proof131", {}).get("imports", [])
                    ),
                )
                for a, x in rs.items()
            ],
            flush=True,
        )
    finally:
        for s in ss.values():
            s.close()


def panel(split):
    arms = P["arms"]
    ss = {a: Side(a) for a in arms}
    cont = Side("N")
    rng = random.Random(1370 if split == "calibration" else 1371)
    n = 0
    try:
        with (RUN / f"{split}137.jsonl").open("w") as f:
            for family in P["panels"][split]:
                h = family["moves"].copy()
                b = family["budget"]
                order = arms.copy()
                rng.shuffle(order)
                first = {a: fresh(ss[a], h, b) for a in order}
                roll1 = {
                    m: continuation(cont, h, m)
                    for m in sorted({z["best"] for z, c in first.values()})
                }
                out1 = {
                    a: outcome(z, c, roll1[z["best"]]["wdl"], b)
                    for a, (z, c) in first.items()
                }
                # Predetermined no-buy continuation to the next own move, regardless of any other recommendation.
                hh = roll1[first["N"][0]["best"]]["history"][: len(h) + 2]
                retained = {}
                reset = {}
                roll2 = {}
                outret = {}
                outreset = {}
                if e.terminal(hh) is None:
                    order2 = arms.copy()
                    rng.shuffle(order2)
                    for a in order2:
                        retained[a] = ss[a].step(hh, b)
                    for a in reversed(order2):
                        reset[a] = fresh(ss[a], hh, b)
                    roll2 = {
                        m: continuation(cont, hh, m)
                        for m in sorted(
                            {
                                z["best"]
                                for z, c in [*retained.values(), *reset.values()]
                            }
                        )
                    }
                    outret = {
                        a: outcome(z, c, roll2[z["best"]]["wdl"], b)
                        for a, (z, c) in retained.items()
                    }
                    outreset = {
                        a: outcome(z, c, roll2[z["best"]]["wdl"], b)
                        for a, (z, c) in reset.items()
                    }
                else:
                    hh = None
                row = dict(
                    family=family["family"],
                    h=h,
                    h2=hh,
                    budget=b,
                    first=first,
                    retained=retained,
                    reset=reset,
                    roll1=roll1,
                    roll2=roll2,
                    out1=out1,
                    outret=outret,
                    outreset=outreset,
                )
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                f.flush()
                n += 1
                print(
                    split, n, family["opening_id"], "second", hh is not None, flush=True
                )
    finally:
        for s in [*ss.values(), cont]:
            s.close()
    print(split, "families", n, flush=True)


def timing():
    ss = {a: Side(a) for a in TECH}
    old = Side("OLD")
    totals = {a: C.Counter() for a in TECH}
    families = {}
    matches = 0
    n = 0
    rng = random.Random(1372)
    try:
        with (RUN / "timing137.jsonl").open("w") as f:
            for rr in P["panels"]["timing"]:
                fam = {a: C.Counter() for a in TECH}
                for b in (16, 32, 64):
                    order = list(TECH)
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
                            for a in TECH:
                                assert core(rows[a][0], True) == sig, (a, h, b)
                            if rep == 0:
                                z, _ = fresh(old, h, b)
                                assert core(z, True) == sig
                                n += 1
                                base.append(sig)
                            else:
                                assert sig == base[i]
                                matches += len(TECH)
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
                print("TIMING137", rr["opening_id"], flush=True)
    finally:
        for s in [*ss.values(), old]:
            s.close()
    write(
        D / "TIMING137.json",
        dict(
            families=families,
            totals=totals,
            repeat_matches=matches,
            old_matches=n,
            raw_sha=sha(RUN / "timing137.jsonl"),
        ),
    )


def arena():
    model = read(D / "MODEL137.json")
    a = model["choice"] if model["choice"] != "N" else "T137"
    summary = {}
    for b in ("N", "B"):
        ss = {a: Side(a), b: Side(b)}
        rows = []
        fam = {}
        try:
            with (RUN / f"arena137_{a}_{b}.jsonl").open("w") as f:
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
                    print("ARENA137", a, b, r["opening_id"], scores, flush=True)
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
            raw_sha=sha(RUN / f"arena137_{a}_{b}.jsonl"),
        )
    write(D / "ARENA137.json", summary)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("calibration", "holdout"):
        panel(mode)
    elif mode == "timing":
        timing()
    elif mode == "arena":
        arena()
    elif mode == "fixtures":
        fixtures()
