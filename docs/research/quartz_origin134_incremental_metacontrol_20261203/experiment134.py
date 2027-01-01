from checkpoint134 import *
import os, collections as C, time, random
import reference134

P = read(D / "PLAN134.json")
OLD = ROOT.parent / "quartz_origin133_graph_obligation_run_20261203/mcts_demo133"
NEW = RUN / "mcts_demo134"
assert sha(P["model"]) == P["model_sha"] and NEW.is_file() and OLD.is_file()
os.environ["QUARTZ133_BINARY"] = str(NEW)
sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin133_graph_obligation_20261203")
)
import experiment133 as e

e.ref133 = reference134
e.RUN = RUN
import torch

torch.set_num_threads(1)


def side(a, old=False):
    e.b.RUST_BINARY = str(OLD if old else NEW)
    os.environ["QUARTZ_ORIGIN134"] = P["modes"].get(a, "")
    return e.Side("W")


def scrub(x):
    if isinstance(x, dict):
        return {
            k: scrub(v)
            for k, v in x.items()
            if k
            not in (
                "loop_ns",
                "planner_ns",
                "probe_ns",
                "seed_count",
                "index_entries134",
                "optimization134",
            )
        }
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
        return
    x = r.get("optimization134")
    if a in ("B", "OLD"):
        assert x is None
    else:
        assert x is not None and x["variant"] == a, (a, x, list(r))
        assert (x["index_entries"] is not None) == ("W" in a)
        assert (x["cached_obligations"] is not None) == ("H" in a)
        for q in r["proof133"]["acquisitions"]:
            if not q["skipped"]:
                assert (q["seed_count"] is None) == ("W" in a)


def compact(z):
    r = z["meta"]["resident128"]
    o = r.get("optimization134", {})
    return dict(
        index_updates=o.get("index_updates", 0),
        index_entries=o.get("index_entries") or 0,
        invalidations=o.get("invalidations", 0),
        cached_obligations=o.get("cached_obligations") or 0,
    )


def run_game_panel(split):
    arms = list(P["modes"])
    controls = arms + (["OLD"] if split == "dev" else [])
    ss = {a: {i: side(a, a == "OLD") for i in (0, 1)} for a in controls}
    totals = {a: C.Counter() for a in controls}
    n = 0
    games = []
    matches = C.Counter()
    rng = random.Random(134 if split == "dev" else 1341)
    try:
        with (RUN / f"{split}134.jsonl").open("w") as f:
            for family in P["panels"][split]:
                h = family["moves"].copy()
                start = h.copy()
                family_total = {a: C.Counter() for a in controls}
                for v in ss.values():
                    for s in v.values():
                        s.reset_game()
                while not e.terminal(h) and e.terminal(h) is None:
                    order = controls.copy()
                    rng.shuffle(order)
                    row = {}
                    for a in order:
                        z, ct = ss[a][len(h) % 2].step(h, P["budget"])
                        check(z, a)
                        ct.update(compact(z))
                        row[a] = (z, ct)
                    base = row["B"][0]
                    for a, (z, ct) in row.items():
                        assert sem(z) == sem(base), (split, family, h, a)
                        matches[a] += 1
                        totals[a].update(ct)
                        family_total[a].update(ct)
                    f.write(
                        json.dumps(
                            dict(
                                family=family["opening_id"],
                                h=h,
                                order=order,
                                results=row,
                            ),
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    f.flush()
                    h = h + [base["best"]]
                    n += 1
                    if e.terminal(h) is not None:
                        break
                games.append(
                    dict(
                        family=family["opening_id"],
                        start=start,
                        history=h,
                        result=e.terminal(h),
                        totals=family_total,
                    )
                )
                print(
                    split,
                    family["opening_id"],
                    "plies",
                    len(h) - len(start),
                    flush=True,
                )
    finally:
        for v in ss.values():
            for s in v.values():
                s.close()
    write(
        D / f"SUMMARY_{split.upper()}134.json",
        dict(
            families=len(games),
            moves=n,
            parity=matches,
            totals=totals,
            games=games,
            raw_sha=sha(RUN / f"{split}134.jsonl"),
            scope="actual paired full trajectories, all variants replay same history per color; deterministic equivalence, not independent arena win-rate",
        ),
    )
    print(split, "matches", matches, flush=True)


def run_timing():
    arms = list(P["modes"])
    ss = {a: side(a) for a in arms}
    rows = []
    first = {a: C.Counter() for a in arms}
    repeat = {a: C.Counter() for a in arms}
    families = {}
    matches = 0
    rng = random.Random(1342)
    try:
        with (RUN / "timing134.jsonl").open("w") as f:
            for family in P["panels"]["timing"]:
                ft = {a: C.Counter() for a in arms}
                for budget in (16, 32, 64):
                    h = family["moves"].copy()
                    # Matched actual root plus own history. Each repeat is reset so it cannot earn duplicate credit.
                    order = arms.copy()
                    rng.shuffle(order)
                    baseline = None
                    for rep, order2 in enumerate((order, list(reversed(order)))):
                        for s in ss.values():
                            s.reset_game()
                        for i in range(2):
                            if e.terminal(h) is not None:
                                break
                            # Reset every prefix for the first/repeat parity: no private cross-arm history effects.
                            for s in ss.values():
                                s.reset_game()
                            row = {}
                            for a in order2:
                                z, ct = ss[a].step(h, budget)
                                check(z, a)
                                ct.update(compact(z))
                                row[a] = (z, ct)
                            for a, (z, ct) in row.items():
                                assert sem(z) == sem(row["B"][0]), (
                                    family,
                                    budget,
                                    rep,
                                    i,
                                    a,
                                )
                                if rep == 0:
                                    first[a].update(ct)
                                else:
                                    repeat[a].update(ct)
                                ft[a].update(ct)
                            sig = [sem(row[a][0]) for a in arms]
                            if rep == 0:
                                if i == 0:
                                    baseline = []
                                baseline.append(sig)
                            else:
                                assert sig == baseline[i], (family, budget, i)
                                matches += len(arms)
                            f.write(
                                json.dumps(
                                    dict(
                                        family=family["opening_id"],
                                        budget=budget,
                                        repeat=rep,
                                        prefix=i,
                                        h=h,
                                        order=order2,
                                        results=row,
                                    ),
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                            f.flush()
                            h = h + [row["B"][0]["best"]]
                        h = family["moves"].copy()
                families[family["opening_id"]] = ft
                print("timing", family["opening_id"], flush=True)
    finally:
        for s in ss.values():
            s.close()
    write(
        D / "TIMING134.json",
        dict(
            families=families,
            first=first,
            repeat=repeat,
            repeat_matches=matches,
            raw_sha=sha(RUN / "timing134.jsonl"),
            scope="B16/32/64, two prefixes, forward/reverse order; fresh reset; wall time and whole request CPU; timing not independent game-strength evidence",
        ),
    )
    print("timing parity", matches, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "timing":
        run_timing()
    else:
        run_game_panel(sys.argv[1])
