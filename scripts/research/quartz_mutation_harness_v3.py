"""V3: fixed-cap signed debit, typed cohorts, immutable prior ledgers.
An arena family is an evidence block; timing/replays and training are not
additional independent evidence. Proposal priorities are not probabilities.
"""

import hashlib, json, math
from collections import defaultdict


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def rate(r, who, k):
    v = r[who + "_" + k]
    n = r[who + "_moves"]
    assert n > 0 and v >= 0 and math.isfinite(v)
    return v / n


def proof_delta(a, b, cap):
    assert 0 <= a <= cap and 0 <= b <= cap and cap > 0
    return (b - a) / cap


def nn_delta(a, b):
    return (b - a) / max(a, b, 1e-12)


def generate(w):
    m = w["seq132_proposal"]["masses"]
    return {
        "M": dict(
            mode=6,
            prior=m["M"],
            parents=["131:M"],
            mechanisms=["exact memory", "decision certificate"],
            role="anchor",
        ),
        "S": dict(
            mode=11,
            prior=m["S"],
            parents=["132:S"],
            mechanisms=["D4 memory"],
            role="anchor",
        ),
        "G": dict(
            mode=12,
            prior=m["G"],
            parents=["132:G"],
            mechanisms=["cold learned proof"],
            role="anchor",
        ),
        "P": dict(
            mode=15,
            prior=m["M"],
            parents=["131:M", "126:monotone retention"],
            mechanisms=["descendant proof pruning"],
            role="memory",
        ),
        "Z": dict(
            mode=16,
            prior=m["S"],
            parents=["132:S", "133:P"],
            mechanisms=["orbit pruning"],
            role="memory",
        ),
        "C": dict(
            mode=17,
            prior=m["G"],
            parents=["120:obligation", "132:G"],
            mechanisms=["root headroom", "cold proof"],
            role="control",
        ),
        "W": dict(
            mode=18,
            prior=m["G"],
            parents=["121:memo", "124:incremental", "133:C"],
            mechanisms=["graph seed", "known miss"],
            role="reuse",
        ),
        "L": dict(
            mode=19,
            prior=m["G"] * 1.05,
            parents=["130:proof DAG", "133:W", "132:G"],
            mechanisms=["reverse cone", "pivotal leaf descent"],
            role="acquisition",
        ),
    }


def record(w, role, regime, source, rows=(), diagnostic=None):
    assert role in (
        "verification",
        "dev",
        "shadow",
        "calibration",
        "arena",
        "timing",
        "review",
        "closeout",
    )
    assert isinstance(regime, dict) and set(
        ("model_sha", "game", "nn_cap", "proof_cap", "rules", "policy_epoch")
    ) <= set(regime)
    assert len(source) == 64 and all(c in "0123456789abcdef" for c in source)
    assert 0 < regime["proof_cap"] and 0 < regime["nn_cap"]
    ledger = w.setdefault(
        "mutation_harness_v3",
        dict(version=3, events=[], credited={}, candidates=generate(w)),
    )
    rows = sorted([dict(r) for r in rows], key=lambda r: (r["candidate"], r["family"]))
    if role != "arena":
        assert not rows
    # CPU is not in scientific identity: identical outcomes with rerun timings
    # cannot create a second credited family. Different deterministic data conflict.
    core_rows = [{k: v for k, v in r.items() if not k.endswith("_cpu")} for r in rows]
    key = digest([role, regime, core_rows, diagnostic])
    if any(e["semantic_id"] == key for e in ledger["events"]):
        return False
    masses = w["seq133_proposal"]["masses"]
    prior = masses.copy()
    groups = defaultdict(list)
    pending = {}
    for r, core in zip(rows, core_rows):
        c = r["candidate"]
        assert (
            c in masses
            and r["baseline"] in masses
            and c != r["baseline"]
            and 0 <= r["score"] <= 1
        )
        tag = digest([regime, c, r["family"]])
        sig = digest(core)
        assert tag not in pending
        if tag in ledger["credited"]:
            assert ledger["credited"][tag] == sig, (
                "conflicting credited family or secondary comparison"
            )
            continue
        pending[tag] = sig
        a = rate(r, "candidate", "nn")
        b = rate(r, "baseline", "nn")
        assert a <= regime["nn_cap"] and b <= regime["nn_cap"]
        n = nn_delta(a, b)
        p = proof_delta(
            rate(r, "candidate", "proof"),
            rate(r, "baseline", "proof"),
            regime["proof_cap"],
        )
        cpu = nn_delta(rate(r, "candidate", "cpu"), rate(r, "baseline", "cpu"))
        z = (r["score"] - 0.5) + 0.05 * n + 0.02 * p
        groups[c].append(
            dict(
                family=r["family"],
                score_delta=r["score"] - 0.5,
                nn=n,
                proof=p,
                cpu=cpu,
                z=z,
                raw=r,
            )
        )
    ledger["credited"].update(pending)
    updates = {}
    for c, rs in groups.items():
        z = sum(x["z"] for x in rs) / len(rs)
        n = len(rs)
        exponent = max(-1.0, min(1.0, z / 0.1 * n / (n + 8)))
        masses[c] *= math.exp(exponent)
        updates[c] = dict(families=n, mean_signal=z, log_multiplier=exponent, vector=rs)
    ledger["events"].append(
        dict(
            role=role,
            regime=regime,
            source=source,
            semantic_id=key,
            prior=prior,
            posterior_proposal=masses.copy(),
            updates=updates,
            diagnostic=diagnostic,
        )
    )
    return True


def next_mutations(w, arena, shadow, timing):
    m = w["seq133_proposal"]["masses"]
    out = []

    def add(name, parent, priority, reason, recipe, control):
        out.append(
            dict(
                name=name,
                parent=parent,
                priority=priority,
                reason=reason,
                recipe=recipe,
                comparator=control,
                status="PROPOSED_NOT_EXECUTED",
            )
        )

    c, b, l = (shadow["totals"][k] for k in ("C", "W", "L"))
    # Repair priority is distinct from an empirical mass update. The fixed
    # multiplier is a design choice, not an estimated speedup or probability.
    if arena["P__M"]["physical_ratio"] == 1.0:
        add(
            "P134",
            "P",
            m["P"],
            "exact memory pruning preserved sampled search",
            "amortize pruning using an inverted cell index; capacity stress separately",
            "M131/P133",
        )
    if shadow["seed_hits"] > 0:
        overhead = b["probe_ns"] > c["probe_ns"] and b["paid"] < c["paid"]
        add(
            "W134",
            "W",
            m["W"] * (1.15 if overhead else 1.0),
            "graph reuse reduced fresh calls; eager seed increased probe wall cost"
            if overhead
            else "graph-known observations reused",
            "lazy lookup by ordered masks, exact/miss/unknown separation, count all build and query work",
            "C133/W133",
        )
    if sum(x["planner_ns"] for x in (c, b, l)) > sum(x["probe_ns"] for x in (c, b, l)):
        add(
            "H134",
            "W",
            m["W"] * 1.10,
            "planning wall cost exceeds probe cost in the paired shadow panel",
            "incremental min/sum obligation table updated along reverse parent cone, preserve exact same selection and compare wall/CPU",
            "W133",
        )
    better = l["regret_gain"] > b["regret_gain"] and l["paid"] <= b["paid"]
    add(
        "L134",
        "L",
        m["L"] * (1.0 if better else 0.6),
        "leaf descent improves paired robust reduction at no extra fresh calls"
        if better
        else "width potential does not establish useful decision gain; leaf descent did not beat warm root on joint regret/debit",
        "select descent only after actual incremental gain evidence; consider two-frontier shared obligation union; no-buy control",
        "W133/L133",
    )
    if shadow.get("cost_model", {}).get("skill", False):
        add(
            "K134",
            "W",
            m["W"] * 0.9,
            "post-work heldout wall fit beats constant mean, not yet a pre-purchase model",
            "profile thread CPU clock; predict joint observation/debit from pre-query features, compare constant and no-buy",
            "no-buy/W133",
        )
    else:
        add(
            "K134",
            "G",
            m["G"] * 0.8,
            "cost model insufficient or unsupported",
            "predict query classes and proof outcomes jointly; more independent common prefixes and mean/null controls",
            "G132",
        )
    add(
        "N134",
        "G",
        m["G"] * 0.6,
        "Origin132 second probe had no incremental gain",
        "retain complementary conditional policy only for measured multileaf decision benefit; no forced pair promotion",
        "G132/L133",
    )
    return sorted(out, key=lambda x: (-x["priority"], x["name"]))
