"""Origin134 cost-only mutation credit, separate from the arena strength ledger.

One family is one paired cost block. Repeat order/budget cells are technical
replicates; old proposal banks and original strength claims remain unchanged.
"""

import hashlib, json, math, statistics


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def record_cost(w, regime, families, source):
    q = w["seq134_proposal"]
    m = q["masses"]
    before = m.copy()
    assert len(source) == 64 and len(families) > 0 and set(m) == {"B", "W", "H", "WH"}
    pending = {}
    vectors = {a: [] for a in ("W", "H", "WH")}
    invariants = (
        "moves",
        "physical",
        "visits",
        "extra_queries",
        "logical133",
        "regret_gain",
        "width_gain",
    )
    for f, t in sorted(families.items()):
        b = t["B"]
        assert b["moves"] > 0
        for a in vectors:
            x = t[a]
            core = [(k, b.get(k, 0), x.get(k, 0)) for k in invariants]
            assert all(u == v for _, u, v in core), (f, a, core)
            tag = digest([regime, f, a])
            sig = digest(core)
            if tag in q["credited"]:
                assert q["credited"][tag] == sig
                continue
            assert min(b["cpu_ms"], x["cpu_ms"], b["wall_ms"], x["wall_ms"]) > 0
            cpu = math.log(b["cpu_ms"] / x["cpu_ms"])
            wall = math.log(b["wall_ms"] / x["wall_ms"])
            vectors[a].append(
                dict(
                    family=f,
                    cpu_log_gain=cpu,
                    wall_log_gain=wall,
                    signal=(cpu + wall) / 2,
                )
            )
            pending[tag] = sig
    if not pending:
        return False
    for a, rs in vectors.items():
        if not rs:
            continue
        n = len(rs)
        z = statistics.median(v["signal"] for v in rs)
        # Exploration weight, not posterior probability or a statistical speedup claim.
        exponent = max(-0.5, min(0.5, (z / 0.05) * n / (n + 8)))
        m[a] *= math.exp(exponent)
    q["credited"].update(pending)
    q["events"].append(
        dict(
            role="matched_cost",
            regime=regime,
            source=source,
            prior=before,
            posterior=m.copy(),
            vectors=vectors,
            rule="median paired log CPU/wall gain; shrink n/(n+8); scale .05; clipped ±.5; same semantic counts required",
        )
    )
    return True


def next_candidates(w, arena, timing):
    masses = w["seq134_proposal"]["masses"]
    b = arena["totals"]["B"]

    def ratio(a, k):
        return arena["totals"][a][k] / b[k]

    return sorted(
        [
            dict(
                name="A135",
                parents=["W134", "121:memo", "133:lazy reuse"],
                priority=masses["W"] * 1.3,
                reason="probe wall saved but index upkeep consumes global savings",
                recipe="Activate only after first admitted probe, keep only until final slot; test target-depth-band or lazy per-query indexed entries. Track index build and update CPU and fresh logical cap.",
                control="W134/B133",
                status="PROPOSED_NOT_EXECUTED",
            ),
            dict(
                name="D135",
                parents=["H134", "124:resumable", "133:reverse cone"],
                priority=masses["H"] * 1.15,
                reason="cached obligation planner saves little versus invalidation/lookup",
                recipe="Replace persistent HashMap with on-demand slot-local indexed entry cache; cache only requested top-two sub-DAG, drop after last slot; compare deterministic path parity and total CPU.",
                control="H134/B133",
                status="PROPOSED_NOT_EXECUTED",
            ),
            dict(
                name="V135",
                parents=["W134", "H134", "132:conditional proof", "133:L"],
                priority=masses["WH"] * 1.2,
                reason="no global improvement at equal decision; buy proof conditional on remaining value/cost",
                recipe="Pre-query cost and outcome model on independent family data; exact stop/no-buy plus bounded paid reinvestment; posterior expected decision gain separate from entropy and robust structural upper bound.",
                control="W133/no-buy/G132",
                status="PROPOSED_NOT_EXECUTED",
            ),
            dict(
                name="P135",
                parents=["P133", "131:memory"],
                priority=masses["B"],
                reason="prior exact certificate pruning still sound, capacity not tested",
                recipe="Inverted colored-cell index and capacity stress separately; compare exact facts, memory bytes and full CPU.",
                control="P133/M131",
                status="PROPOSED_NOT_EXECUTED",
            ),
            dict(
                name="I135",
                parents=["L133", "G132", "132:complementarity"],
                priority=masses["WH"] * 0.6,
                reason="prior leaf and second acquisition not supported by paired regret/debit",
                recipe="Two-frontier distinct queried leaf union and conditional information versus independence null; require measured decision gain before spending extra.",
                control="L133/G132/no-buy",
                status="PROPOSED_NOT_EXECUTED",
            ),
        ],
        key=lambda x: (-x["priority"], x["name"]),
    )
