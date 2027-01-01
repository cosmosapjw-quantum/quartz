"""Typed causal-horizon proposal updates; preserve previous bank and ledgers.

A D4 family is a statistical block. Forced paired rollouts are not arena wins.
All scalarization coefficients are experimental design, not Bayesian utility.
"""

import hashlib, json, math, statistics


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def credit(w, kind, regime, rows, source):
    assert kind in ("causal_holdout", "technical", "arena") and len(source) == 64
    q = w["seq136_proposal"]
    m = q["masses"]
    before = m.copy()
    pending = {}
    groups = {}
    for r in rows:
        a, b, f = r["candidate"], r["control"], r["family"]
        assert a in m and b in m and a != b
        if kind == "causal_holdout":
            assert (
                a in ("F10", "F01", "F11", "R10", "R01", "L10", "L01", "M")
                and b == "F00"
            )
            # Per-state vector is complete, including early stops and negative effects.
            states = r["states"]
            assert states and len({v["state"] for v in states}) == len(states)
            assert all(
                v["buy"]["paid"] <= v["buy"]["logical"] <= 16
                and v["skip"]["paid"] == v["skip"]["logical"] == 0
                for v in states
            )
            z = statistics.mean(v["buy"]["y"] - v["skip"]["y"] for v in states)
            semantic = states
        elif kind == "technical":
            assert a in ("K", "AK") and b == "B"
            x, y = r["a"], r["b"]
            assert min(x["moves"], y["moves"]) > 0
            invariant = (
                "moves",
                "physical",
                "visits",
                "extra_queries",
                "logical133",
                "regret_gain",
                "width_gain",
            )
            semantic = [(k, x.get(k, 0), y.get(k, 0)) for k in invariant]
            assert all(i == j for _, i, j in semantic)
            z = 0.5 * math.log(y["cpu_ms"] / x["cpu_ms"]) + 0.5 * math.log(
                y["wall_ms"] / x["wall_ms"]
            )
        else:
            assert a == "M" and b == "F00" and 0 <= r["score"] <= 1
            x, y = r["a"], r["b"]
            assert min(x["moves"], y["moves"]) > 0
            nn = (y["physical"] / y["moves"] - x["physical"] / x["moves"]) / 33.0
            proof = (
                y.get("extra_queries", 0) / y["moves"]
                - x.get("extra_queries", 0) / x["moves"]
            ) / 16.0
            z = r["score"] - 0.5 + 0.05 * nn + 0.02 * proof
            semantic = [
                r["score"],
                x["moves"],
                y["moves"],
                x["physical"],
                y["physical"],
                x.get("extra_queries", 0),
                y.get("extra_queries", 0),
            ]
        assert math.isfinite(z)
        key = digest([kind, regime, f, a])
        sig = digest([b, semantic])
        if key in q["credited"]:
            assert q["credited"][key] == sig, "conflicting family evidence"
            continue
        assert key not in pending
        pending[key] = sig
        groups.setdefault(a, []).append(dict(family=f, signal=z))
    if not pending:
        return False
    for a, rs in groups.items():
        n = len(rs)
        scale = 0.05 if kind != "arena" else 0.1
        avg = (
            statistics.median(v["signal"] for v in rs)
            if kind == "technical"
            else statistics.mean(v["signal"] for v in rs)
        )
        m[a] *= math.exp(max(-0.5, min(0.5, avg / scale * n / (n + 8))))
    q["credited"].update(pending)
    q["events"].append(
        dict(
            kind=kind,
            regime=regime,
            source=source,
            prior=before,
            posterior=m.copy(),
            vectors=groups,
            scope="family block; no extra credit from repeated timings, training, or secondary contrast",
        )
    )
    return True


def propose(w, result):
    m = w["seq136_proposal"]["masses"]
    h = result["holdout"]["arms"]
    return sorted(
        [
            dict(
                name="V137",
                parents=["L10", "M136", "L133", "V135"],
                priority=max(m["L10"], m["M"]) * 1.25,
                recipe="Targeted rare-event leaf acquisition: learn from actual saved NN and terminal certificates, widen supported pre-query features (root mobility, goal, obligation and path depth); retain no-buy and exact causal heldout. Separate immediate support from horizon effect; never train on holdout.",
                control="F00/N136/L10/M136",
            ),
            dict(
                name="S137",
                parents=["F10", "F01", "F11", "IIT-inspired conditional interaction"],
                priority=m["F11"] * 0.95,
                recipe="If conditional interaction nonzero on larger nontrivial roots, test conditional second acquisition and complementary proof; otherwise use single slot and no-buy. Shared leaf union not literal Phi.",
                control="F00/F10/F01/F11",
            ),
            dict(
                name="J137",
                parents=["A135", "W134", "121:memo"],
                priority=m["B"] * 1.05,
                recipe="Avoid full graph scan with rank buckets or direct proof-state index only on admitted slot, measure build/lookup/destruction and thread/whole CPU.",
                control="B/AK136",
            ),
            dict(
                name="K137",
                parents=["K136", "D135"],
                priority=m["K"] * 1.05,
                recipe="Avoid entry footprint overhead when generation cache inactive (separate compact slot arena/index), larger graph stress, exact parity.",
                control="K136/D135/B",
            ),
            dict(
                name="P137",
                parents=["P133", "131:memory"],
                priority=m["F00"],
                recipe="Certificate capacity stress and inverted cell index; separate actual bytes and whole CPU.",
                control="P133/M131",
            ),
            dict(
                name="I137",
                parents=["V136", "E135", "FEP", "information theory"],
                priority=m["M"],
                recipe="Construct decision-relevant posterior over WDL from paired continuation ensemble, measure calibration and conditional value; product-support entropy only diagnostic. Compare epistemic-only and instrumental on genuine disagreement cells.",
                control="N136/M136",
            ),
        ],
        key=lambda x: (-x["priority"], x["name"]),
    )
