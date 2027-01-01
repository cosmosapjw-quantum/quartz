from experiment132 import *
import torch

torch.set_num_threads(1)
OLD = ROOT.parent / "quartz_origin131_proof_acquisition_run_20261203/mcts_demo131"
assert OLD.is_file()


def semantic(z):
    r = z["meta"]["resident128"]
    if r["certificate"]:
        return (z["best"], z["ec"], z["it"], r["key"], True)
    p = r["proof130"].copy()
    p.pop("loop_ns")
    return (
        z["best"],
        z["ec"],
        z["it"],
        r["key"],
        r["steps"],
        r["end"],
        p,
        r["proof131"],
        r.get("proof132"),
    )


def run():
    ss = {x: Side(x) for x in ("M", "S", "G", "T", "F")}
    opp = Side("M")
    b.RUST_BINARY = str(OLD)
    old = Side("M")
    b.RUST_BINARY = str(RUN / "mcts_demo132")
    rows = []
    repeat = []
    old_matches = 0
    matches = 0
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
    write(RUN / "TIMING132.json", rows)
    write(RUN / "REPRO132.json", repeat)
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
        D / "TIMING_SUMMARY132.json",
        dict(
            totals=totals,
            old_matches=old_matches,
            repro_matches=matches,
            old_binary_sha=sha(OLD),
            new_binary_sha=sha(RUN / "mcts_demo132"),
            scope="same own histories, baseline M continuation, 8 fresh families, B16/32/64, reverse order repeat; not arena strength",
        ),
    )
    print("TIMING132", old_matches, matches, flush=True)


if __name__ == "__main__":
    run()
