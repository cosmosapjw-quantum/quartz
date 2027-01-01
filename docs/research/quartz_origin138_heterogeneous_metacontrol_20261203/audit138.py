from checkpoint138 import *
from analyze138 import (
    load,
    check,
    common,
    labels,
    oracle,
    group,
    macro,
    sig,
    ttt_state,
    ttt_value,
    c4_board,
    LINES,
)
import collections as C, statistics, os
from x1138 import x, arms
from quartz_mutation_harness_v8 import credit, digest


def check_mem(q, prior, suffix, retain):
    # Serialized independent reconstruction of typed suffix facts: no search code called.
    old = prior
    if retain:
        before = {
            k[len(suffix) :]: v for k, v in old.items() if k[: len(suffix)] == suffix
        }
        if len(before) > 3000:
            before = {}
    else:
        before = {}
    assert q["memory_before"] == len(before)
    assert q["memory_removed"] == len(old) - len(before)
    for f in q["facts"]:
        k = tuple(f["suffix"])
        assert k and k not in before
        before[k] = f["v"]
    assert len(before) == q["memory_after"]
    bs = [
        [-before[(m,)], -before[(m,)]] if (m,) in before else [-1, 1]
        for m in q["legal_debug"]
    ]
    assert bs == q["bounds"]
    return before


def verify_simple(l, h, q, mem):
    if l == "tictactoe":
        for path, v in mem.items():
            hh = h + [int(m) for m in path]
            b = ttt_state(hh)
            s = 1 if len(hh) % 2 == 0 else -1
            assert ttt_value(b, s) == v
        return len(mem)
    return 0


def generic():
    counts = C.Counter()
    o = oracle()
    for sp in ("calibration", "holdout"):
        rows, _ = load(sp)
        ms = {}
        first = {}
        op = {}
        for r in rows:
            l = r["lane"]
            key = (l, r["family"])
            h = r["history"]
            if r["type"] == "opponent":
                q = r["receipt"]
                check(q)
                mem = check_mem(q, {}, (), False)
                counts["python_ttt_facts"] += verify_simple(l, h, q, mem)
                op[key] = q["best_debug"]
                counts[sp] += 1
                continue
            a = r["arms"]
            common(r, labels(r, o))
            suffix = () if r["root"] == 0 else (first[key], op[key])
            for k, q in a.items():
                check(q)
                mem = check_mem(q, ms.get((key, k), {}), suffix, k in ("R", "M"))
                ms[key, k] = mem
                counts["python_ttt_facts"] += verify_simple(l, h, q, mem)
                counts[sp] += 1
            for k, q in r.get("reset", {}).items():
                check(q)
                mem = check_mem(q, {}, (), False)
                counts["python_ttt_facts"] += verify_simple(l, h, q, mem)
                counts[sp] += 1
            if r["root"] == 0:
                first[key] = a["B"]["best_debug"]
    for r in load("arena")[0]:
        ms = {}
        path = []
        last = {}
        h0 = r["history"][: r["initial_plies"]]
        for i, t in enumerate(r["moves"]):
            q = t["receipt"]
            s = t["player"]
            h = h0 + r["history"][r["initial_plies"] : r["initial_plies"] + i]
            check(q)
            mem = check_mem(
                q,
                ms.get(s, {}),
                tuple(path[last.get(s, len(path)) :]),
                q["arm"] in ("M", "R"),
            )
            ms[s] = mem
            last[s] = len(path)
            counts["python_ttt_facts"] += verify_simple(r["lane"], h, q, mem)
            path.append(q["best_debug"])
            counts["arena"] += 1
    return dict(counts)


def replay_x1():
    ct = C.Counter()
    source = {}

    def call(h, z, a, b, c, m=None, spec=""):
        x.replay(h, z, a, b, c, m, spec)
        ct["receipts"] += 1
        ct["nn"] += c.get("physical", 0)
        ct["fresh"] += c.get("extra_queries", 0)
        ct["logical"] += c.get("logical133", 0)

    def row(r):
        h = r["h"]
        b = r["budget"]
        for a, (z, c) in r["results"].items():
            call(h, z, a, b, c)
            assert (
                x.outcome(z, c, r["continuations"][str(z["best"])]["wdl"], b)
                == r["outcomes"][a]
            )
        for k, v in r["continuations"].items():
            assert int(k) == v["move"]
            hh = h + [int(k)]
            for z, c in v["receipts"]:
                assert x.e.terminal(hh) is None
                call(hh, z, "N", x.P["continuation_budget"], c)
                hh.append(z["best"])
            term = x.e.terminal(hh)
            assert hh == v["history"] and term in (-1, 0)
            assert v["wdl"] == (0 if term == 0 else 1 if (len(hh) - len(h)) % 2 else -1)

    f = read(RUN / "x1_leaf138.json")
    for r in f:
        row(r)
    p = read(RUN / "x1_memory138.json")
    mems = {}
    for a, v in p["results"].items():
        m = {}
        z, c = v["first"]
        call(p["start"], z, "M0300", p["budget"], c, m, v["spec"])
        if v["reset"]:
            m = {}
        zz, cc = v["second"]
        call(p["h"], zz, "N", p["budget"], cc, m, v["spec"])
        assert cc.get("extra_queries", 0) == cc.get("logical133", 0) == 0
        mems[a] = dict(
            first_nn=z["ec"],
            second_nn=zz["ec"],
            first_paid=c.get("extra_queries", 0),
            second_paid=0,
            move=zz["best"],
            first_logical=c.get("logical133", 0),
            second_logical=0,
        )
    assert (
        mems["Mretain"]["second_nn"] == 5
        and mems["Mall"]["second_nn"] == mems["Mreset"]["second_nn"] == 9
    )
    rows = [
        json.loads(l) for l in (RUN / "x1_holdout138.jsonl").read_text().splitlines()
    ]
    for r in rows:
        row(r)
    totals = {
        a: {
            k: sum(r["outcomes"][a][k] for r in rows)
            for k in ("nn", "wdl", "regret", "cert", "paid", "logical", "y")
        }
        for a in arms
    }
    blocks = {}
    for r in rows:
        blocks.setdefault(r["family"], []).append(
            r["outcomes"]["Z138"]["y"] - r["outcomes"]["N"]["y"]
        )
    return dict(
        counts=dict(ct),
        roots=len(rows),
        families=len(blocks),
        totals=totals,
        blocks={k: statistics.mean(v) for k, v in blocks.items()},
        memory=mems,
        fixtures=[dict(h=r["h"], outcomes=r["outcomes"]) for r in f],
        source_sha={
            n: sha(RUN / n)
            for n in ("x1_leaf138.json", "x1_memory138.json", "x1_holdout138.jsonl")
        },
    )


def main():
    g = generic()
    print("GENERIC", g, flush=True)
    x1 = replay_x1()
    print("X1", x1["counts"], x1["totals"], flush=True)
    h = read(D / "SUMMARY_HOLDOUT138.json")
    cal = read(D / "SUMMARY_CALIBRATION138.json")
    a = read(D / "SUMMARY_ARENA138.json")
    w = read(D / "MATHHARNESS138.json")
    p = w["seq138_proposal"]
    before = p["masses"].copy()
    src = sha(D / "SUMMARY_HOLDOUT138.json")
    for arm in ("S", "P", "T"):
        assert credit(p, "game_macro_root", arm, "B", h["group_scores"][arm], src, 0.04)
    assert h["aliases"].get("R") == "S"
    # M receives the incremental retained-vs-reset effect, not M-vs-B again.
    assert credit(
        p,
        "game_macro_memory",
        "M",
        "T_reset",
        h["memory"]["M"]["group_scores"],
        src,
        0.04,
    )
    assert credit(
        p,
        "specialized_root",
        "Z",
        "N",
        x1["blocks"],
        x1["source_sha"]["x1_holdout138.jsonl"],
        0.04,
    )
    assert not credit(
        p,
        "specialized_root",
        "Z",
        "N",
        x1["blocks"],
        x1["source_sha"]["x1_holdout138.jsonl"],
        0.04,
    )
    assert sum(w["bank"].values()) == 16384
    write(D / "MATHHARNESS138.json", w)
    out = dict(
        generic=g,
        x1=x1,
        weight_before=before,
        weight_after=p["masses"],
        credited_events=len(p["events"]),
        credited_blocks=sum(e["n"] for e in p["events"]),
        scope="independent Python serialized accounting, memory reconstruction and exact TTT fact minimax; native all-game fact checker shares engine rules; external exact C4 root oracle; no independent full chess/Go legality model. Exclude censored arena from all strength credit, root R alias, calibration and fixtures not credited. M is incremental memory only. Z is single X1 representative of T/M0300 cohort behavior. Score prices retrospective design, not preregistered or calibrated; results exploratory.",
    )
    write(D / "AUDIT138.json", out)
    print("WEIGHTS", before, p["masses"], flush=True)


if __name__ == "__main__":
    main()
