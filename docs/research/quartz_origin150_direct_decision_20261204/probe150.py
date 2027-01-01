"""Actual resource-capped interventions, prospective routing with exact decision labels."""

from checkpoint150 import *
from metrics150 import load, check140
from external150 import replay, pyspiel, minimax, c4
from collections import defaultdict, Counter
from statistics import mean

G = {
    "tictactoe": pyspiel.load_game("tic_tac_toe"),
    "hex5": pyspiel.load_game("hex(board_size=5,swap=False)"),
    "gravity_connect4": pyspiel.load_game("connect_four"),
}
ARMS = ("P0", "PO", "PT", "PP", "PH")
PRICE_CALL = 0.02
PRICE_CPU_MS = 0.02


def cpu(q):
    return sum(
        q[k]
        for k in (
            "thread_cpu_ns",
            "child_cpu_ns",
            "audit_cpu_ns",
            "export_cpu_ns",
            "encoding_cpu_ns",
        )
    )


def label(r):
    l = r["lane"]
    s = replay(G[l], r["history"])
    assert list(s.legal_actions()) == r["legal"]
    start = __import__("time").monotonic_ns()
    if l == "tictactoe" or l == "hex5" and len(s.legal_actions()) <= 6:
        v = minimax(s)
        return (
            [int(z) for z in v],
            "OpenSpiel exact",
            None,
            __import__("time").monotonic_ns() - start,
        )
    if l == "gravity_connect4" and len(r["history"]) >= 28:
        try:
            ref = c4(r)
            assert ref["status"] == "OK"
            return (
                [ref["values"][str(a)] for a in r["legal"]],
                "Pons exact",
                ref,
                __import__("time").monotonic_ns() - start,
            )
        except (AssertionError, OSError, subprocess.TimeoutExpired) as e:
            return (
                None,
                "Pons failed",
                repr(e)[:1000],
                __import__("time").monotonic_ns() - start,
            )
    return None, "not late enough", None, 0


def validate_receipts(r, expected):
    a = r["arms"]
    assert set(a) == set(expected)
    p = next(iter(a.values()))["purchase"]
    contract = (
        "prefix_calls",
        "prefix_visits",
        "prefix_best",
        "prefix_stats",
        "prefix_bounds",
        "bucket",
        "gap",
        "challenger",
        "forced_edge",
    )
    for k, q in a.items():
        check140(q)
        assert q["arm"] == k and q["legal"] == r["legal"]
        z = q["purchase"]
        assert z["contract"] == "resource150_v1" and z["requested"] == k
        assert all(z[t] == p[t] for t in contract)
        assert (
            z["new_calls"]
            == q["evals"] - z["prefix_calls"]
            == sum(t["debit"] for t in z["steps"])
            and 0 <= z["new_calls"] <= 4
        )
        assert q["visits"] == z["prefix_visits"] + len(z["steps"]) <= 44
        assert all(t["debit"] in (0, 1) for t in z["steps"])
        if z["chosen"] == "PT":
            assert all(t["edge"] == z["forced_edge"] for t in z["steps"])
        if z["chosen"] in ("P0", "PP"):
            assert not z["steps"] and z["new_calls"] == 0
        if z["chosen"] not in ("PP", "PH"):
            assert q["paid"]["nodes"] == 0
        assert 0 <= q["paid"]["nodes"] <= 96 and z["bucket"] == (
            "near" if z["gap"] <= 0.25 else "far"
        )
        if z["override"] is not None:
            assert q["best"] == z["override"]
    return p


def panel(split):
    rs, m = load(split)
    n = 96 if split in ("probe_cal", "probe_test") else 48
    assert len(rs) == 3 * n and all(z["status"] == "PASS" for z in m["results"])
    out = []
    for r in rs:
        p = validate_receipts(r, ARMS)
        v, source, raw, ns = label(r)
        arms = r["arms"]
        b = arms["P0"]
        if v is not None:
            assert len(v) == len(r["legal"]) and all(
                l <= x <= u for q in arms.values() for x, (l, u) in zip(v, q["bounds"])
            )
        rr = {
            a: dict(
                chosen=q["purchase"]["chosen"],
                calls=q["evals"],
                new_calls=q["purchase"]["new_calls"],
                cpu_ns=cpu(q),
                wall_ns=q["wall_ns"]
                + q["audit_wall_ns"]
                + q["export_wall_ns"]
                + q["encoding_wall_ns"],
                paid=q["paid"]["nodes"],
                best=q["best_index"],
                cert=q["certificate"],
                regret=None if v is None else max(v) - v[q["best_index"]],
            )
            for a, q in arms.items()
        }
        out.append(
            dict(
                lane=r["lane"],
                family=r["family"],
                history=r["history"],
                legal=r["legal"],
                prefix=p,
                bucket=p["bucket"],
                source=source,
                reference=raw,
                reference_wall_ns=ns,
                values=v,
                informative=bool(v is not None and max(v) > min(v)),
                arms=rr,
            )
        )
    z = dict(
        rows=out,
        source=sha(D / f"RUN_{split.upper()}150.json"),
        scope="all actual roots; exact subset independent of matching; complete arm alternatives, actual evaluator/CPU/proof costs",
    )
    write(D / f"{split.upper()}150.json", z)
    return out


def summary(rs, a, b="P0"):
    assert rs
    x = [r["arms"][a] for r in rs]
    y = [r["arms"][b] for r in rs]
    rows = [(i, j) for i, j in zip(x, y) if i["regret"] is not None]
    g = [j["regret"] - i["regret"] for i, j in rows]
    debit = [i["calls"] - j["calls"] for i, j in zip(x, y)]
    cc = [i["cpu_ns"] - j["cpu_ns"] for i, j in zip(x, y)]
    net = [
        j["regret"]
        - i["regret"]
        - PRICE_CALL * (i["calls"] - j["calls"])
        - PRICE_CPU_MS * max(0, (i["cpu_ns"] - j["cpu_ns"]) / 1e6)
        for i, j in rows
    ]
    return dict(
        n=len(rs),
        exact=len(rows),
        mean_gain=mean(g) if g else None,
        net=mean(net) if net else None,
        improved=sum(v > 0 for v in g),
        worse=sum(v < 0 for v in g),
        changes=sum(i["best"] != j["best"] for i, j in zip(x, y)),
        regret=[sum(j["regret"] for i, j in rows), sum(i["regret"] for i, j in rows)],
        calls=[sum(j["calls"] for j in y), sum(i["calls"] for i in x)],
        new_calls=sum(debit),
        cpu_ns=[sum(j["cpu_ns"] for j in y), sum(i["cpu_ns"] for i in x)],
        mean_cpu_delta_ns=mean(cc),
        proof_nodes=sum(i["paid"] for i in x),
        cert=sum(i["cert"] for i in x),
    )


def fit(rs):
    out = {}
    for l in G:
        z = {}
        for k in ("near", "far"):
            rows = [r for r in rs if r["lane"] == l and r["bucket"] == k]
            if not rows:
                z[k] = dict(choice="P0", candidates={})
                continue
            cand = {a: summary(rows, a) for a in ARMS}
            ok = [
                a
                for a in ARMS[1:]
                if cand[a]["exact"] >= 8
                and cand[a]["net"] > 0
                and cand[a]["mean_gain"] >= 0
            ]
            z[k] = dict(
                choice=max(ok, key=lambda a: (cand[a]["net"], a)) if ok else "P0",
                candidates=cand,
            )
        z["config"] = z["near"]["choice"] + ":" + z["far"]["choice"]
        out[l] = z
    return out


def accept(cal, rs):
    out = {}
    for l in G:
        z = {}
        for k in ("near", "far"):
            a = cal[l][k]["choice"]
            rows = [r for r in rs if r["lane"] == l and r["bucket"] == k]
            s = summary(rows, a) if rows else None
            pass0 = (
                a == "P0"
                or s is not None
                and s["exact"] >= 8
                and s["net"] > 0
                and s["mean_gain"] >= 0
            )
            z[k] = dict(
                proposed=a, choice=a if pass0 else "P0", acceptance=s, passed=pass0
            )
        z["config"] = z["near"]["choice"] + ":" + z["far"]["choice"]
        out[l] = z
    return out


def audit_route(rows):
    raw, _ = load("probe_route")
    lookup = {(r["lane"], r["family"]): r for r in raw}
    conf = read(D / "ROUTE150.json")
    out = []
    for r in rows:
        d = lookup[r["lane"], r["family"]]
        assert d["history"] == r["history"] and d["legal"] == r["legal"]
        p = validate_receipts(d, ("PR",))
        a = d["arms"]["PR"]
        z = a["purchase"]
        assert all(
            z[k] == r["prefix"][k]
            for k in (
                "prefix_calls",
                "prefix_visits",
                "prefix_best",
                "prefix_stats",
                "prefix_bounds",
                "bucket",
                "gap",
                "challenger",
                "forced_edge",
            )
        )
        chosen = conf["lanes"][r["lane"]][r["bucket"]]["choice"]
        if r["arms"]["P0"]["cert"]:
            chosen = "P0"
        assert z["chosen"] == chosen
        q = r["arms"][chosen]
        assert (
            a["best_index"] == q["best"]
            and a["evals"] == q["calls"]
            and a["certificate"] == q["cert"]
            and a["paid"]["nodes"] == q["paid"]
        )
        v = r["values"]
        r["arms"]["PR"] = dict(
            chosen=chosen,
            calls=a["evals"],
            new_calls=z["new_calls"],
            cpu_ns=cpu(a),
            wall_ns=a["wall_ns"] + a["audit_wall_ns"],
            paid=a["paid"]["nodes"],
            best=a["best_index"],
            cert=a["certificate"],
            regret=None if v is None else max(v) - v[a["best_index"]],
        )
        out.append(r)
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "cal":
        rs = panel("probe_cal")
        fit0 = fit(rs)
        write(
            D / "ROUTE_CAL150.json",
            dict(
                lanes=fit0,
                source=sha(D / "PROBE_CAL150.json"),
                prices=[PRICE_CALL, PRICE_CPU_MS],
            ),
        )
        print("PROBE CAL", {l: z["config"] for l, z in fit0.items()}, flush=True)
    elif mode == "accept":
        rs = panel("probe_accept")
        cal = read(D / "ROUTE_CAL150.json")
        x = accept(cal["lanes"], rs)
        write(
            D / "ROUTE150.json",
            dict(
                lanes=x,
                calibration=sha(D / "ROUTE_CAL150.json"),
                acceptance=sha(D / "PROBE_ACCEPT150.json"),
                scope="frozen actual pre-prefix gap routing, no exact oracle in deployment",
            ),
        )
        print("ROUTE FROZEN", {l: z["config"] for l, z in x.items()}, flush=True)
    else:
        rs = panel("probe_test")
        rs = audit_route(rs)
        out = {}
        for l in G:
            a = [r for r in rs if r["lane"] == l]
            b = [r for r in a if r["informative"]]
            c = [r for r in b if r["arms"]["P0"]["regret"] > 0]
            out[l] = dict(
                classes=dict(
                    Counter(str(max(r["values"])) for r in a if r["values"] is not None)
                ),
                all={x: summary(a, x) for x in (*ARMS, "PR")},
                informative={x: summary(b, x) for x in (*ARMS, "PR")} if b else {},
                baseline_error={x: summary(c, x) for x in (*ARMS, "PR")} if c else {},
            )
        write(
            D / "PROBE150.json",
            dict(
                rows=rs,
                summary=out,
                route_sha=sha(D / "ROUTE150.json"),
                scope="actual prospective all-root outcomes; informative/baseline-error diagnostic subgroups, not posthoc equal-call selection. Exact oracle unavailable explicit.",
            ),
        )
        print(
            "PROBE TEST",
            {
                l: {
                    a: (v["regret"], v["new_calls"], v["net"])
                    for a, v in z["all"].items()
                }
                for l, z in out.items()
            },
            flush=True,
        )
