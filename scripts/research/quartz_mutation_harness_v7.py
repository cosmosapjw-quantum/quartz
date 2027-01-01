"""Typed family credit for exact memory and conditional witness mutations.

Fixture evidence is reproducibility only. Paired fixed-history results are not
arena wins. Candidate aliases and secondary comparisons are not recredited.
"""

import hashlib, json, math, statistics


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def credit(w, kind, regime, rows, source):
    q = w["seq137_proposal"]
    m = q["masses"]
    before = m.copy()
    assert (
        kind in ("root_holdout", "memory_holdout", "technical", "arena")
        and len(source) == 64
    )
    groups = {}
    pending = {}
    for r in rows:
        a, b, f = r["candidate"], r["control"], r["family"]
        assert a != b and a in m and b in m
        if kind in ("root_holdout", "memory_holdout"):
            assert (
                kind == "root_holdout" and a in ("T", "U", "L10", "M0300") and b == "N"
            ) or (kind == "memory_holdout" and a == "Resident" and b == "M0300")
            states = r["states"]
            assert states and len({x["state"] for x in states}) == len(states)
            assert all(
                0 <= z["paid"] <= z["logical"] <= 16
                for x in states
                for z in (x["a"], x["b"])
            )
            signal = statistics.mean(x["a"]["y"] - x["b"]["y"] for x in states)
            sem = states
        elif kind == "technical":
            assert a in ("Q", "AQ") and b == "B"
            x, y = r["a"], r["b"]
            assert min(x["moves"], y["moves"]) > 0
            sem = [
                (k, x.get(k, 0), y.get(k, 0))
                for k in (
                    "moves",
                    "physical",
                    "visits",
                    "extra_queries",
                    "logical133",
                    "regret_gain",
                    "width_gain",
                )
            ]
            assert all(i == j for _, i, j in sem)
            signal = 0.5 * math.log(y["cpu_ms"] / x["cpu_ms"]) + 0.5 * math.log(
                y["wall_ms"] / x["wall_ms"]
            )
        else:
            assert a in ("T", "U", "L10", "M0300") and b == "N" and 0 <= r["score"] <= 1
            x, y = r["a"], r["b"]
            assert min(x["moves"], y["moves"]) > 0
            nn = (y["physical"] / y["moves"] - x["physical"] / x["moves"]) / 33.0
            proof = (
                y.get("extra_queries", 0) / y["moves"]
                - x.get("extra_queries", 0) / x["moves"]
            ) / 16.0
            signal = r["score"] - 0.5 + 0.05 * nn + 0.02 * proof
            sem = [
                r["score"],
                x["moves"],
                y["moves"],
                x["physical"],
                y["physical"],
                x.get("extra_queries", 0),
                y.get("extra_queries", 0),
            ]
        assert math.isfinite(signal)
        tag = digest([kind, regime, f, a])
        sig = digest([b, sem])
        if tag in q["credited"]:
            assert q["credited"][tag] == sig, "conflicting family evidence"
            continue
        assert tag not in pending
        pending[tag] = sig
        groups.setdefault(a, []).append(dict(family=f, signal=signal))
    if not pending:
        return False
    for a, rs in groups.items():
        n = len(rs)
        mean = (
            statistics.median(z["signal"] for z in rs)
            if kind == "technical"
            else statistics.mean(z["signal"] for z in rs)
        )
        scale = 0.1 if kind == "arena" else 0.05
        m[a] *= math.exp(max(-0.5, min(0.5, mean / scale * n / (n + 8))))
    q["credited"].update(pending)
    q["events"].append(
        dict(
            kind=kind,
            regime=regime,
            source=source,
            prior=before,
            posterior=m.copy(),
            vectors=groups,
            scope="family block; fixture/training/technical repeat/secondary contrast are not new credits",
        )
    )
    return True


def propose(w, a):
    m = w["seq137_proposal"]["masses"]
    mem = a["fixture"]["memory"]
    return sorted(
        [
            dict(
                name="M138",
                parents=["M137", "131:certificate transport", "136:causal"],
                priority=m["Resident"] * 1.25,
                recipe="Retain authentic proof facts only when their incremental lifetime value justifies storage/retrieval. Train on non-fixture multi-move counterfactuals; include source cost, exact per-key drop and shared provenance, bounded memory cap. Compare no-buy+resident and purchased+resident with resets.",
                control="M137/N137/reset",
            ),
            dict(
                name="V138",
                parents=["T137", "U137", "L10", "M0300"],
                priority=max(m["T"], m["U"], m["M0300"]) * 1.2,
                recipe="Replace conditional witness-only gate with inexpensive tactical likelihood of proving that endpoint and amortized lifetime benefit; compare direct root and pivotal leaf alternatives at equal cap. Independent family calibration, no-buy fallback, use successful fixture only for regression.",
                control="T137/U137/N",
            ),
            dict(
                name="K138",
                parents=["Q137", "K136", "D135"],
                priority=max(m["Q"], m["AQ"], m["K"]) * 1.05,
                recipe="Use compact dense slot index or separate sparse arena and remove inherited permanent generation fields in separate binary; verify previous default entry footprint and benchmark larger B128 graphs. Do not infer whole-engine speed from planner alone.",
                control="Q137/K136/D135/B",
            ),
            dict(
                name="I138",
                parents=["FEP", "IIT-inspired memory overlap", "M137"],
                priority=m["Resident"],
                recipe="Estimate decision-relevant joint outcomes and conditional marginal certificate contributions; separate epistemic uncertainty, instrumental utility and redundant information. Test exact single and joint deletions on prospective families, not literal IIT Phi.",
                control="M137 exact-drop/no-buy",
            ),
            dict(
                name="J138",
                parents=["A135", "W134", "121:memo"],
                priority=m["B"],
                recipe="Sparse rank bucket/direct rule lookup activated only for admitted acquisitions, exact alias completeness and actual maintenance cost.",
                control="AQ137/B",
            ),
            dict(
                name="P138",
                parents=["P133", "131:memory"],
                priority=m["N"],
                recipe="Capacity stress and bounded retention with explicit deletion semantics and real bytes; maintain exact certificate soundness.",
                control="N137/Resident",
            ),
        ],
        key=lambda x: (-x["priority"], x["name"]),
    )
