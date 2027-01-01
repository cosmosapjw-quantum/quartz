from experiment131 import *
import torch

torch.set_num_threads(1)
OLD = ROOT.parent / "quartz_origin130_proof_metacontrol_run_20261202/mcts_demo130"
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
        r.get("proof131"),
    )


def timing():
    ss = {x: Side(x) for x in plan["arms"]}
    opp = Side("Q")
    b.RUST_BINARY = str(OLD)
    old = Side("Q")
    b.RUST_BINARY = str(RUN / "mcts_demo131")
    rows = []
    repro = []
    old_matches = 0
    prefix_matches = 0
    try:
        for budget in (16, 32, 64):
            for root in plan["panels"]["timing"]:
                h = root["moves"].copy()
                family = root["opening_id"]
                panel = []
                for x in [*ss.values(), opp, old]:
                    x.reset_game()
                for i in range(4):
                    if terminal(h) is not None:
                        break
                    rr = {}
                    for a in ["Q", "M", "V", "R", "H"]:
                        z, ct = ss[a].step(h, budget)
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
                    assert semantic(z0) == semantic(rr["Q"])
                    old_matches += 1
                    panel.append((h.copy(), rr))
                    h.append(rr["Q"]["best"])
                    if terminal(h) is not None:
                        break
                    z, _ = opp.step(h, budget)
                    h.append(z["best"])
                # Repeat the identical own-root histories in reverse arm order with fresh per-game memories.
                for x in ss.values():
                    x.reset_game()
                for h, rr in panel:
                    for a in ["H", "R", "V", "M", "Q"]:
                        z, ct = ss[a].step(h, budget)
                        assert semantic(z) == semantic(rr[a]), (a, h, budget)
                        repro.append(
                            dict(
                                family=family,
                                h=h.copy(),
                                arm=a,
                                budget=budget,
                                ct=ct,
                                result=z,
                            )
                        )
                        prefix_matches += 1
    finally:
        for x in [*ss.values(), opp, old]:
            x.close()
    write(RUN / "TIMING131.json", rows)
    write(RUN / "REPRO131.json", repro)
    totals = {}
    for budget in (16, 32, 64):
        totals[str(budget)] = {}
        for a in ss:
            one = C.Counter()
            two = C.Counter()
            for row in rows:
                if row["budget"] == budget and row["arm"] == a:
                    one.update(row["ct"])
            for row in repro:
                if row["budget"] == budget and row["arm"] == a:
                    two.update(row["ct"])
            totals[str(budget)][a] = dict(first=one, repeat=two)
    write(
        D / "TIMING_SUMMARY131.json",
        dict(
            totals=totals,
            old_matches=old_matches,
            repro_matches=prefix_matches,
            old_binary_sha=sha(OLD),
            new_binary_sha=sha(RUN / "mcts_demo131"),
            scope="same own histories, frozen Q continuation, fresh memory each family/budget; reverse arm repeat; old Q exact semantic equality",
        ),
    )
    print("TIMING131", old_matches, prefix_matches, flush=True)


if __name__ == "__main__":
    timing()
