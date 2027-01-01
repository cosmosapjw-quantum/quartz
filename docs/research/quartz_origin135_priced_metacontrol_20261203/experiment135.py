from checkpoint135 import *
import os, collections as C, random, time
import reference135 as ref

P = read(D / "PLAN135.json")
NEW = RUN / "mcts_demo135"
OLD = ROOT.parent / "quartz_origin134_incremental_metacontrol_run_20261203/mcts_demo134"
assert (
    sha(P["model"]) == P["model_sha"]
    and sha(D / "CALIBRATION135.json") == P["calibration_sha"]
)
assert NEW.is_file() and OLD.is_file()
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
TECH = ("B", "A", "D", "AD")
SKIP_KEYS = (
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
    "index_entries134",
)


def scrub(x):
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items() if k not in SKIP_KEYS}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    return x


def sem(z):
    r = z["meta"]["resident128"]
    if r["certificate"]:
        return (z["best"], z["ec"], z["it"], r["key"], True)
    return (
        z["best"],
        z["ec"],
        z["it"],
        r["key"],
        r["steps"],
        r["end"],
        scrub(r["proof130"]),
        r["proof131"],
        scrub(r["proof133"]),
    )


def check(z, a):
    r = z["meta"]["resident128"]
    if r["certificate"]:
        return C.Counter()
    q = r.get("optimization135")
    if a == "OLD":
        assert q is None
        return C.Counter()
    assert (
        q is not None
        and q["variant"] == a
        and isinstance(q["loop_thread_cpu_ns"], int)
        and q["loop_thread_cpu_ns"] >= 0
    ), (a, q)
    c = C.Counter(loop_cpu135=q["loop_thread_cpu_ns"], loop_samples135=1)
    for x in r["proof133"]["acquisitions"]:
        t = x["policy135"]
        assert t["variant"] == a
        assert isinstance(x["planner_cpu135"], int)
        c["planner_all_cpu135"] += x["planner_cpu135"]
        c["planner_all_wall135"] += x["planner_ns"]
        c["slots135"] += 1
        c["declined135_actual"] += t["reason"] in ("slot_gate", "price_gate")
        c["slot_gate135"] += t["reason"] == "slot_gate"
        c["price_gate135"] += t["reason"] == "price_gate"
        if x["skipped"]:
            continue
        assert t["buy"] and (x.get("seed_band135") == 3) == (a in ("A", "AD", "AV"))
        for k in ("probe_cpu135", "seed_cpu135", "seed_ns135"):
            assert isinstance(x[k], int) and x[k] >= 0
            c[k] += x[k]
        assert (
            x["probe_cpu135"] >= x["seed_cpu135"] and x["probe_ns"] >= x["seed_ns135"]
        )
        c["seed_entries135"] += x["seed_count"]
        c["admitted135"] += 1
        c["support_gain135"] += sum(
            (
                __import__("math").log((u - l + 1) / (v - w + 1))
                / __import__("math").log(3)
            )
            for (l, u), (w, v) in zip(x["before"], x["after"])
        )
    return c


class Side(e.Side):
    def __init__(self, a):
        self.variant = a
        e.b.RUST_BINARY = str(OLD if a == "OLD" else NEW)
        os.environ["QUARTZ_ORIGIN135"] = "" if a == "OLD" else a
        super().__init__("W")

    def step(self, h, budget):
        z, ct = super().step(h, budget)
        ct.update(check(z, self.variant))
        return z, ct


def dev():
    arms = (*TECH, "OLD", "V", "AV", "E", "N")
    ss = {a: {i: Side(a) for i in (0, 1)} for a in arms}
    totals = {a: C.Counter() for a in arms}
    matches = C.Counter()
    hist = []
    rng = random.Random(135)
    try:
        with (RUN / "dev135.jsonl").open("w") as f:
            for row in P["panels"]["dev"]:
                h = row["moves"].copy()
                for v in ss.values():
                    for s in v.values():
                        s.reset_game()
                while e.terminal(h) is None:
                    # V's continuation may differ from B; per-color memory tracks actual common history,
                    # not the candidate's proposed move, which is legal under certificate pruning.
                    order = list(arms)
                    rng.shuffle(order)
                    results = {}
                    for a in order:
                        z, ct = ss[a][len(h) % 2].step(h, P["budget"])
                        results[a] = (z, ct)
                        totals[a].update(ct)
                    for a in (*TECH, "OLD"):
                        assert sem(results[a][0]) == sem(results["B"][0]), (a, h)
                        matches[a] += 1
                    for a in ("AV", "E"):
                        assert sem(results[a][0]) == sem(results["V"][0]), (a, h)
                        matches[a] += 1
                    f.write(
                        json.dumps(
                            dict(
                                family=row["family"], h=h, results=results, order=order
                            ),
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    f.flush()
                    h = h + [results["B"][0]["best"]]
                hist.append(h)
                print("DEV135", row["opening_id"], len(h) - 4, flush=True)
    finally:
        for v in ss.values():
            for s in v.values():
                s.close()
    write(
        D / "SUMMARY_DEV135.json",
        dict(
            matches=matches,
            totals=totals,
            histories=hist,
            raw_sha=sha(RUN / "dev135.jsonl"),
        ),
    )


def arena():
    summary = {}
    for a, b in P["pairs"]:
        sides = {x: Side(x) for x in (a, b)}
        rows = []
        fam = {}
        try:
            with (RUN / f"arena135_{a}_{b}.jsonl").open("w") as f:
                for r in P["panels"]["arena"]:
                    total = {x: C.Counter() for x in sides}
                    scores = []
                    hs = []
                    for black in (a, b):
                        g = e.game(sides, r["moves"], a, black, P["budget"])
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
                    print("ARENA135", a, b, r["opening_id"], scores, flush=True)
        finally:
            for s in sides.values():
                s.close()
        totals = {x: C.Counter() for x in (a, b)}
        for v in fam.values():
            for x, t in v["totals"].items():
                totals[x].update(t)
        summary[a + "__" + b] = dict(
            families=fam,
            score=sum(v["score"] for v in fam.values()) / len(fam),
            games=len(rows),
            totals=totals,
            raw_sha=sha(RUN / f"arena135_{a}_{b}.jsonl"),
        )
        write(D / "SUMMARY_ARENA135.json", summary)


def timing():
    arms = TECH
    ss = {a: Side(a) for a in arms}
    old = Side("OLD")
    totals = {a: C.Counter() for a in arms}
    families = {}
    repeats = 0
    rng = random.Random(1351)
    n = 0
    try:
        with (RUN / "timing135.jsonl").open("w") as f:
            for r in P["panels"]["timing"]:
                fam = {a: C.Counter() for a in arms}
                for budget in (16, 32, 64):
                    order = list(arms)
                    rng.shuffle(order)
                    base = []
                    for rep, order2 in enumerate((order, order[::-1])):
                        h = r["moves"].copy()
                        for prefix in range(2):
                            if e.terminal(h) is not None:
                                break
                            results = {}
                            for a in order2:
                                ss[a].reset_game()
                                z, c = ss[a].step(h, budget)
                                results[a] = (z, c)
                                totals[a].update(c)
                                fam[a].update(c)
                            sig = sem(results["B"][0])
                            for a in arms:
                                assert sem(results[a][0]) == sig, (a, h, budget, rep)
                            if rep == 0:
                                old.reset_game()
                                z, _ = old.step(h, budget)
                                assert sem(z) == sig
                                base.append(sig)
                                n += 1
                            else:
                                assert sig == base[prefix]
                                repeats += len(arms)
                            f.write(
                                json.dumps(
                                    dict(
                                        family=r["family"],
                                        h=h,
                                        budget=budget,
                                        repeat=rep,
                                        prefix=prefix,
                                        order=order2,
                                        results=results,
                                    ),
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                            f.flush()
                            h = h + [results["B"][0]["best"]]
                families[r["family"]] = fam
                print("TIMING135", r["opening_id"], flush=True)
    finally:
        for s in [*ss.values(), old]:
            s.close()
    write(
        D / "TIMING135.json",
        dict(
            families=families,
            totals=totals,
            repeat_matches=repeats,
            old_matches=n,
            raw_sha=sha(RUN / "timing135.jsonl"),
        ),
    )


if __name__ == "__main__":
    {"dev": dev, "arena": arena, "timing": timing}[sys.argv[1]]()
