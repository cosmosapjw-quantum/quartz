"""Typed paired policy and cost evidence; no pseudo-replication of aliases.

Masses are exploration proposals, not estimated win probabilities.
Old banks/ledgers are immutable. Only one primary policy contrast per family.
"""

import hashlib, json, math, statistics


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def credit(w, kind, regime, rows, source):
    q = w["seq135_proposal"]
    m = q["masses"]
    before = m.copy()
    assert kind in ("technical", "policy", "alias_cost") and len(source) == 64
    grouped = {}
    pending = {}
    for r in rows:
        f, a, b = r["family"], r["candidate"], r["control"]
        assert a != b and a in m and b in m
        if kind == "technical":
            assert a in ("A", "D", "AD") and b == "B"
        if kind == "policy":
            assert a in ("V", "N") and b == "B"
        if kind == "alias_cost":
            assert a == "AV" and b == "V"
        x, y = r["a"], r["b"]
        assert min(x["moves"], y["moves"]) > 0
        inv = (
            "moves",
            "physical",
            "visits",
            "extra_queries",
            "logical133",
            "regret_gain",
            "width_gain",
        )
        core = [(k, x.get(k, 0), y.get(k, 0)) for k in inv]
        if kind != "policy":
            assert all(i == j for _, i, j in core)
        if kind == "policy":
            assert 0 <= r["score"] <= 1
        tag = digest([kind, regime, f, a])
        sig = digest([b, core, r.get("score")])
        if tag in q["credited"]:
            assert q["credited"][tag] == sig
            continue
        assert tag not in pending
        pending[tag] = sig

        def rate(v, k):
            return v.get(k, 0) / v["moves"]

        cpu = math.log(rate(y, "cpu_ms") / rate(x, "cpu_ms"))
        wall = math.log(rate(y, "wall_ms") / rate(x, "wall_ms"))
        if kind == "policy":
            # Dimensionless, preregistered exploratory weighting; not a strength inference.
            nn = (rate(y, "physical") - rate(x, "physical")) / 33.0
            proof = (rate(y, "extra_queries") - rate(x, "extra_queries")) / 16.0
            z = r["score"] - 0.5 + 0.05 * nn + 0.02 * proof
            details = dict(
                score=r["score"], nn_reduction_cap=nn, proof_reduction_cap=proof
            )
        else:
            z = (cpu + wall) / 2
            details = {}
        grouped.setdefault(a, []).append(
            dict(family=f, signal=z, cpu_log_gain=cpu, wall_log_gain=wall, **details)
        )
    if not pending:
        return False
    for a, rs in grouped.items():
        n = len(rs)
        v = (
            statistics.median(r["signal"] for r in rs)
            if kind != "policy"
            else statistics.mean(r["signal"] for r in rs)
        )
        scale = 0.05 if kind != "policy" else 0.1
        m[a] *= math.exp(max(-0.5, min(0.5, v / scale * n / (n + 8))))
    q["credited"].update(pending)
    q["events"].append(
        dict(
            kind=kind,
            regime=regime,
            source=source,
            prior=before,
            posterior=m.copy(),
            vectors=grouped,
            scope="proposal only; family is a block; repeat cost noise never creates additional credits",
        )
    )
    return True


def propose(w, audit):
    m = w["seq135_proposal"]["masses"]
    return sorted(
        [
            dict(
                name="V136",
                parents=[
                    "V135",
                    "G132",
                    "133:conditional proof",
                    "FEP epistemic/instrumental",
                ],
                priority=m["V"] * 1.3,
                recipe="Replace immediate robust contraction with horizon-aware terminal decision value: randomized purchase/no-buy paired continuations from identical prefixes, estimate marginal NN saved and terminal WDL under fixed cap; calibrate on family split, include conditional complementary proof only if actual benefit.",
                control="V135/N135/B133",
            ),
            dict(
                name="J136",
                parents=["A135", "W134", "121:memo"],
                priority=m["A"] * 1.1,
                recipe="Avoid full graph scan using sparse rank buckets built only for query-admitted slots or direct proof-state lookup with typed rule aliases; instrument construction and destruction plus CPU; exact trace parity.",
                control="A135/B133",
            ),
            dict(
                name="K136",
                parents=["D135", "H134", "124:frontier"],
                priority=m["D"] * 1.05,
                recipe="Use entry-resident slot-generation pair values, avoid HashMap key rehash and per-plan allocations; benchmark on larger graphs and same evaluator.",
                control="D135/B133",
            ),
            dict(
                name="I136",
                parents=["E135", "V135", "G132", "IIT-inspired conditional redundancy"],
                priority=m["E"] * 0.95,
                recipe="Identify feature cells where instrumental and epistemic predictions differ with sufficient support; use posterior action-value distributions and joint two-probe outcomes, not width surrogate or literal Phi.",
                control="V135/E135/N135",
            ),
            dict(
                name="P136",
                parents=["P133", "131:memory"],
                priority=m["B"],
                recipe="Inverted colored-cell memory index and capacity stress, separate byte accounting and exact certificates.",
                control="P133/M131",
            ),
        ],
        key=lambda x: (-x["priority"], x["name"]),
    )
