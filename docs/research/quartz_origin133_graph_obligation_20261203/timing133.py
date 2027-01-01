from experiment133 import *
import torch

torch.set_num_threads(1)
OLD = ROOT.parent / "quartz_origin132_metacognition_mutation_run_20261203/mcts_demo132"
assert OLD.is_file()


def clean(x):
    if isinstance(x, dict):
        return {
            k: clean(v)
            for k, v in x.items()
            if k not in ("loop_ns", "planner_ns", "probe_ns")
        }
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def semantic(z):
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
        clean(r["proof130"]),
        r["proof131"],
        r.get("proof132"),
        clean(r.get("proof133")),
    )


def run():
    ss = {x: Side(x) for x in ("M", "P", "S", "Z", "G", "C", "W", "L")}
    opp = Side("M")
    b.RUST_BINARY = str(OLD)
    old = Side("M")
    b.RUST_BINARY = str(RUN / "mcts_demo133")
    rows = []
    repeat = []
    old_matches = 0
    matches = 0
    prune_matches = 0
    from audit133 import parity

    try:
        for budget in (16, 32, 64):
            for root in plan["panels"]["timing"]:
                h = root["moves"].copy()
                family = root["opening_id"]
                panel = []
                for x in [*ss.values(), opp, old]:
                    x.reset_game()
                for i in range(3):
                    if terminal(h) is not None:
                        break
                    rr = {}
                    for a, s in ss.items():
                        z, ct = s.step(h, budget)
                        rr[a] = z
                        rows.append(
                            dict(
                                family=family,
                                h=h.copy(),
                                arm=a,
                                budget=budget,
                                ct=ct,
                                result=z,
                            )
                        )
                    z0, _ = old.step(h, budget)
                    assert semantic(z0) == semantic(rr["M"])
                    old_matches += 1
                    assert parity(rr["M"], rr["P"]) and parity(rr["S"], rr["Z"])
                    prune_matches += 2
                    panel.append((h.copy(), rr))
                    h.append(rr["M"]["best"])
                    if terminal(h) is not None:
                        break
                    z, _ = opp.step(h, budget)
                    h.append(z["best"])
                for x in ss.values():
                    x.reset_game()
                for h, rr in panel:
                    for a in reversed(ss):
                        z, ct = ss[a].step(h, budget)
                        assert semantic(z) == semantic(rr[a]), (a, h, budget)
                        repeat.append(
                            dict(
                                family=family,
                                h=h.copy(),
                                arm=a,
                                budget=budget,
                                ct=ct,
                                result=z,
                            )
                        )
                        matches += 1
    finally:
        for x in [*ss.values(), opp, old]:
            x.close()
    write(RUN / "TIMING133.json", rows)
    write(RUN / "REPRO133.json", repeat)
    totals = {}
    for budget in (16, 32, 64):
        totals[str(budget)] = {}
        for a in ss:
            c = C.Counter()
            d = C.Counter()
            for row in rows:
                if row["budget"] == budget and row["arm"] == a:
                    c.update(row["ct"])
            for row in repeat:
                if row["budget"] == budget and row["arm"] == a:
                    d.update(row["ct"])
            totals[str(budget)][a] = dict(first=c, repeat=d)
    write(
        D / "TIMING_SUMMARY133.json",
        dict(
            totals=totals,
            old_matches=old_matches,
            prune_matches=prune_matches,
            repro_matches=matches,
            old_binary_sha=sha(OLD),
            new_binary_sha=sha(RUN / "mcts_demo133"),
            scope="same own histories baseline M; 6 families, B16/32/64; reverse order; CPU mixed, no timing credit",
        ),
    )
    print("TIMING133", old_matches, prune_matches, matches, flush=True)


if __name__ == "__main__":
    run()
