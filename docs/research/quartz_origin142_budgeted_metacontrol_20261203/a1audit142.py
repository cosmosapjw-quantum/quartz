from checkpoint142 import *
import numpy as np, collections as C, statistics as st, random

P = read(D / "PLAN142.json")
E = read(D / "ENGINES142.json")


def board(o):
    b = [0] * 49
    for i, a in enumerate(o["moves"]):
        assert b[a] == 0
        b[a] = 1 if i % 2 == 0 else -1
    return b


def win(b, m, p):
    y, x = divmod(m, 7)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        n = 1
        for sign in (-1, 1):
            i = 1
            while (
                0 <= x + sign * i * dx < 7
                and 0 <= y + sign * i * dy < 7
                and b[(y + sign * i * dy) * 7 + x + sign * i * dx] == p
            ):
                n += 1
                i += 1
        if n >= 4:
            return True
    return False


def safe(b, p, m):
    l = [i for i, v in enumerate(b) if not v]
    wins = [i for i in l if win(b, i, p)]
    if wins:
        return m in wins
    if not any(win(b, i, -p) for i in l):
        return True
    ok = []
    for i in l:
        x = b.copy()
        x[i] = p
        if not any(win(x, j, -p) for j, v in enumerate(x) if not v):
            ok.append(i)
    return not ok or m in ok


def receipt(r, b, p, g):
    assert (
        r["rows"] == r["ec"]
        and not r.get("server_restart")
        and not r.get("illegal")
        and b[r["best"]] == 0
    )
    assert r["rows"] >= 0
    v = (r.get("meta") or {}).get("origin142")
    if v:
        assert (
            g == [v["slot"], v["threshold_bp"]]
            and v["final_best"] == r["best"]
            and v["final_evals"] == r["ec"]
        )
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
            if v["halt"]:
                assert s["share_bp"] >= g[1] and r["stop"] == "Origin142ApproximateHalt"
        assert v["halt"] == ((v["snapshot"] or {}).get("fired", False))
    else:
        assert (
            not g
            or r["rows"] == 0
            or r["stop"] in ("meta_certificate", "MetaCertificate")
        )
    return bool(v and v["halt"])


def summarize(rs):
    by = C.defaultdict(list)
    for z in rs:
        by[z["opening"]["opening_id"]].append(z)
    assert len(by) == 8 and all(
        len(x) == 2 and {z["x_black"] for z in x} == {True, False} for x in by.values()
    )

    def agg(zs):
        x = C.Counter()
        y = C.Counter()
        score = 0.0
        for z in zs:
            score += z["x_score"]
            x.update(z["agg"]["X"])
            y.update(z["agg"]["Y"])
        return (
            score / len(zs),
            (x["rows"] / x["moves"]) / (y["rows"] / y["moves"]),
            dict(x),
            dict(y),
        )

    score, ratio, x, y = agg(rs)
    samples = list(by.values())
    rng = random.Random(1426789)
    rr = []
    ss = []
    for _ in range(P["bootstrap_draws"]):
        z = [a for i in rng.choices(range(8), k=8) for a in samples[i]]
        s, r, _, _ = agg(z)
        ss.append(s)
        rr.append(r)
    lb = float(np.quantile(ss, 0.05))
    ub = float(np.quantile(rr, 0.95))
    return dict(
        games=len(rs),
        opening_pairs=8,
        score=score,
        ratio=ratio,
        score_lb95_bootstrap=lb,
        ratio_ub95_bootstrap=ub,
        conditional_hoeffding_lower=max(0.0, score - math.sqrt(math.log(20) / 16)),
        historical_numeric_gate=lb > 0.45 and ub <= 0.70,
        X=x,
        Y=y,
        scope="eight paired opening clusters, finite pilot; not research-grade, bootstrap degenerate on all-win samples",
    )


def main():
    s = read(D / "A1SELECT142.json")
    openings = read(D / "A1OPEN142.json")["splits"]
    out = {}
    ct = C.Counter()
    assert len({tuple(z["moves"]) for v in openings.values() for z in v}) == 20
    for m in P["a1_models"]:
        path = RUN / f"a1_cal_{m}.json"
        assert sha(path) == s["sources"][m]
        rs = read(path)
        assert [z["opening"] for z in rs] == openings["calibration"]
        for z in rs:
            b = board(z["opening"])
            for a, r in z["results"].items():
                g = list(map(int, a.split(":")[1:])) if ":" in a else None
                ct["cal_receipts"] += 1
                ct["cal_gated"] += g is not None
                ct["cal_halts"] += receipt(r, b, 1, g)
        for a in ("A1", "C3LI"):
            opts = []
            for g in P["a1_gates"]:
                key = a + ":" + str(g[0]) + ":" + str(g[1])
                miss = base_miss = unsafe = base_unsafe = stops = saved = 0
                for z in rs:
                    b = board(z["opening"])
                    r = z["results"]
                    ref = dict(r["REF"].get("pi", []))
                    mx = max(ref.values(), default=0)
                    bad = lambda q: q["best"] not in ref or ref[q["best"]] < 0.5 * mx
                    v = r[key]
                    base = r[a]
                    miss += bad(v)
                    base_miss += bad(base)
                    unsafe += not safe(b, 1, v["best"])
                    base_unsafe += not safe(b, 1, base["best"])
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
            assert (
                opts == s["models"][m][a]["candidates"]
                and not any(z["eligible"] for z in opts)
                and s["models"][m][a]["choice"] is None
            )
        r = read(RUN / f"a1_arena_{m}.json")
        assert set(r["skipped"]) == {"V:A1", "VC:C3LI", "VC:A1"}
        out[m] = {"C3LI:A1": summarize(r["rows"])}
        if m == "X1":
            diag = read(RUN / "a1_diagnostic_X1.json")["rows"]
            for a in ("V:A1", "VC:C3LI"):
                out[m][a] = summarize([z for z in diag if z["comparison"] == a])
        else:
            diag = []
        for z in r["rows"] + diag:
            assert z["opening"] in openings["arena"]
            b = board(z["opening"])
            p = 1
            winner = 0
            agg = C.defaultdict(C.Counter)
            for j, v in enumerate(z["moves"]):
                side = "X" if (p == 1) == z["x_black"] else "Y"
                assert side == v["side"]
                g = z["gate"] if side == "X" else None
                halt = receipt(v, b, p, g)
                agg[side].update(moves=1, rows=v["rows"], ec=v["ec"], halts=int(halt))
                ct["arena_moves"] += 1
                b[v["best"]] = p
                if win(b, v["best"], p):
                    winner = p
                    assert j == len(z["moves"]) - 1
                    break
                p = -p
            if not winner:
                assert all(b)
            score = 0.5 if not winner else float((winner == 1) == z["x_black"])
            assert score == z["x_score"]
            for a in ("X", "Y"):
                for k, v in agg[a].items():
                    assert z["agg"][a][k] == v
            ct["arena_games"] += 1
    return dict(
        models=out,
        counts=dict(ct),
        source_sha={p.name: sha(p) for p in sorted(RUN.glob("a1_*.json"))},
        scope="historical A1 and C3LI config, actual same-model physical NN rows; 4x16 pilot, X1 fixed gate 32 post-selection diagnostic, no research-grade claim",
    )
