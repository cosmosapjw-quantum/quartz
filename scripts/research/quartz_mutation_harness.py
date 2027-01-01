"""QUARTZ research-local evidence-aware mutation/weight ledger v2.

Historical masses are proposal priors, not calibrated probabilities. New
performance credit is one per candidate/regime/opening family, with paired
score and resource vectors. Diagnostics, fits and exact checks never masquerade
as independent arena evidence. No automatic production promotion.
"""

import hashlib, json, math
from collections import defaultdict


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def generate(w):
    p = w["seq131_proposal"]["masses"]
    # Inherit mechanisms rather than discarding failed full policies.
    return {
        "M": dict(
            mode=6,
            parents=["131:M", "130:Q"],
            mechanisms=["exact_memory", "decision_certificate"],
            prior=p["M"],
            role="anchor",
        ),
        "S": dict(
            mode=11,
            parents=["131:M", "127:typed_identity"],
            mechanisms=["exact_memory", "D4_rule_orbit", "decision_certificate"],
            prior=p["M"],
            role="memory",
        ),
        "G": dict(
            mode=12,
            parents=["131:R", "121:calibration", "120:obligation", "124:incremental"],
            mechanisms=[
                "D4_rule_orbit",
                "joint_success_cost",
                "one_step_STOP",
                "partial_meet",
            ],
            prior=(p["M"] + p["R"]) / 2,
            role="acquisition",
        ),
        "T": dict(
            mode=13,
            parents=["132:G", "110:KG2", "123:conditional_second", "109:paid"],
            mechanisms=[
                "D4_rule_orbit",
                "joint_success_cost",
                "conditional_second",
                "partial_meet",
            ],
            prior=(p["M"] + p["R"]) / 2,
            role="acquisition",
        ),
        "F": dict(
            mode=14,
            parents=["131:V", "131:R"],
            mechanisms=["D4_rule_orbit", "forced_two_rank", "partial_meet"],
            prior=(p["V"] + p["R"]) / 2,
            role="mechanism_control",
        ),
    }


def delta(a, b):
    assert a >= 0 and b >= 0 and math.isfinite(a) and math.isfinite(b)
    return (b - a) / max(a, b, 1e-12)


def record(w, stage, role, regime, source, rows=(), diagnostic=None):
    assert role in (
        "contract",
        "derived",
        "verification",
        "train",
        "calibration",
        "arena",
        "timing",
        "review",
        "closeout",
    )
    assert len(source) == 64 and all(c in "0123456789abcdef" for c in source)
    rows = sorted([dict(r) for r in rows], key=lambda r: (r["candidate"], r["family"]))
    core = dict(role=role, regime=regime, rows=rows, diagnostic=diagnostic)
    key = digest(core)
    ledger = w.setdefault(
        "mutation_harness_v2",
        dict(version=2, events=[], credited={}, candidates=generate(w)),
    )
    if any(e["semantic_id"] == key for e in ledger["events"]):
        return False
    masses = w["seq132_proposal"]["masses"]
    prior = masses.copy()
    groups = defaultdict(list)
    pending = {}
    if role != "arena":
        assert not rows
    for r in rows:
        c = r["candidate"]
        assert c in masses and r["baseline"] in masses and c != r["baseline"]
        assert (
            0 <= r["score"] <= 1
            and r["candidate_moves"] > 0
            and r["baseline_moves"] > 0
        )
        tag = digest([regime, c, r["family"]])
        sig = digest(r)
        assert tag not in pending, "duplicate candidate/family in receipt"
        if tag in ledger["credited"]:
            assert ledger["credited"][tag] == sig, (
                "conflicting or alternative comparison of credited family"
            )
            continue
        pending[tag] = sig
        nn = delta(
            r["candidate_nn"] / r["candidate_moves"],
            r["baseline_nn"] / r["baseline_moves"],
        )
        cpu = delta(
            r["candidate_cpu"] / r["candidate_moves"],
            r["baseline_cpu"] / r["baseline_moves"],
        )
        pr = delta(
            r["candidate_proof"] / r["candidate_moves"],
            r["baseline_proof"] / r["baseline_moves"],
        )
        # CPU is measured but order-sensitive on shared host; diagnostic only in this regime.
        z = (r["score"] - 0.5) + 0.05 * nn + 0.02 * pr
        groups[c].append(
            dict(
                family=r["family"],
                score_delta=r["score"] - 0.5,
                nn=nn,
                cpu=cpu,
                proof=pr,
                z=z,
            )
        )
    ledger["credited"].update(pending)
    updates = {}
    for c, rs in groups.items():
        n = len(rs)
        z = sum(r["z"] for r in rs) / n
        exponent = max(-1.0, min(1.0, z / 0.1 * n / (n + 8)))
        masses[c] *= math.exp(exponent)
        updates[c] = dict(families=n, mean_signal=z, log_multiplier=exponent, vector=rs)
    ledger["events"].append(
        dict(
            stage=stage,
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


def stage_event(w, proposal_key, stage, note, evidence, prior_sha, masses=None):
    """Neutral checkpoint event. Never creates independent performance credit."""
    ledger = w.setdefault(
        "mutation_harness_v2",
        dict(version=2, events=[], credited={}, candidates=generate(w)),
    )
    stages = ledger.setdefault("stage_events", [])
    key = digest([proposal_key, stage])
    row = dict(
        id=key,
        proposal_key=proposal_key,
        stage=stage,
        note=note,
        evidence=evidence,
        prior_sha=prior_sha,
        masses=dict(masses if masses is not None else w[proposal_key]["masses"]),
    )
    for old in stages:
        if old["id"] == key:
            assert old == row
            return False
    stages.append(row)
    return True


def next_mutations(w, arena, calibration, null, timing, transport):
    """Generate concrete repair mutations from observed failures and mechanisms.

    The factors prioritize future tests, never change scientific claim status or
    re-credit the same arena. The input is frozen evidence, not a model oracle.
    """
    m = w["seq132_proposal"]["masses"]
    g = arena["G__S"]
    t = arena["T__G"]
    s = arena["S__M"]
    f = arena["F__S"]
    pred = calibration["family_balanced"]["model_brier"]
    nullb = min(null["family_balanced"].values())
    out = []

    def add(name, parent, priority, reason, recipe, control):
        out.append(
            dict(
                name=name,
                parent=parent,
                proposal_priority=priority,
                observed_reason=reason,
                recipe=recipe,
                comparator=control,
                status="PROPOSED_NOT_EXECUTED",
            )
        )

    add(
        "P133",
        "M",
        m["M"],
        "safe exact memory plus actual 12 controlled cross-history imports",
        "drop only certificates whose rule masks cannot contain the current root along any allowed orbit; TTL/alias overhead ablation",
        "M131",
    )
    if pred >= nullb:
        add(
            "K133",
            "G",
            m["G"],
            "feature model loses to constant prevalence despite beating WDL proxy",
            "predict full returned interval/debit with tactical and graph obligation features; compare prevalence and exact supported prefix interventions",
            "G132 and no-buy",
        )
    if g["physical_ratio"] < 1:
        add(
            "L133",
            "G",
            m["G"] * 1.05,
            "one exact opposite-goal result saved 10 actual NN rows in arena",
            "choose reusable unresolved proof leaf already in graph; use actual incremental obligations instead of cold root proof; priced partial meet",
            "M131 and G132",
        )
    if (
        t["physical_ratio"] >= 1
        and t["totals"]["T"]["extra_queries"] > t["totals"]["G"]["extra_queries"]
    ):
        add(
            "N133",
            "T",
            m["T"] * 0.5,
            "second purchase paid more with equal physical rows and score",
            "retain coherent two-step optimizer only where supported conditional gains beat one-step on separate calibration; no automatic forced purchase",
            "G132",
        )
    if s["physical_ratio"] >= 1 and transport["counts"].get("rotated", 0) == 0:
        add(
            "D133",
            "S",
            m["S"] * 0.5,
            "no D4-only import in natural or constructed history panel",
            "separate symmetric-opening stress and orbit-memory footprint; proof scalar only",
            "M131",
        )
    v = timing["totals"]["32"]
    if v["F"]["first"]["physical"] < v["M"]["first"]["physical"]:
        add(
            "F133",
            "F",
            m["F"] * 0.8,
            "forced pairs save rows on common roots but cost many proof queries",
            "select a cheaper 4/8-query tranche at graph-pivotal roots; paired full game accounting",
            "M131 and F132",
        )
    return sorted(out, key=lambda x: (-x["proposal_priority"], x["name"]))
