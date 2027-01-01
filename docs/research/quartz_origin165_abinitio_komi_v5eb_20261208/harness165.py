"""Origin165 MathHarness materializer (R09/C10): final-move rule, entry-segment cost, budget tail, student
re-measurement, flat-prior diagnosis, strength and deploy namespaces beside the inherited set; inherited
correlation and no-double-credit rules; per-stage judgments (novelty, significance, deploy level, convergence)
carried as metadata, never scores.

Derived from harness164.py by make_harness165.py (identifiers 164 -> 165, 163 -> 164, 162 -> 163), then the
Origin165 units and direct consumers were set by hand. Scalar weights are declared research-scheduling heuristics,
not Bayesian posteriors or independent-replication counts.
  * event identity = sha256 of the canonical tuple (origin, namespace, unit, consumer, comparison,
    resource contract, workload contract, sorted unique raw-component SHAs);
  * one score per (candidate, namespace, unit, resource contract): events inside it are averaged;
  * all rules are read from one search per root (R04 I6), so rule events share their raw components;
  * the lazy-bucket and V3 timing ratios share one timing panel; the entry ratio is diagnostic (it is a part of the
    complete CPU that is credited once);
  * exact counts (identity mismatches, certification counts, gate levels, probe medians) are diagnostic;
  * parent = MATHHARNESS164 (+ MUTATIONS164: 1,171 retained contexts, all kept) + 20 final164 candidates.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import resource
import time
from collections import Counter
from pathlib import Path

PARENT_HARNESS_SHA = "a2abeab6f750a64c31a0eb2c2e9740c67d14337505e0417f46b4aec1077c7a02"
PARENT_MUTATIONS_SHA = (
    "6cac78e1facff7f04bc4877249b19e4b9e507ad3bc9b36fd40992d93ca12edfb"
)
PRIOR_FACTOR, SCORE_LIMIT, EXPLORATION = 0.25, 0.25, 0.2
KL_BOUND = (
    (1 - EXPLORATION) * SCORE_LIMIT**2 / 2
)  # 0.025 nats for increments in [-b, b]
ORDER = [f"{p}{i:02d}" for p in ("R", "C") for i in range(1, 11)]
UNITS = {
    ("cost", "dimensionless_relative_cpu_saving"),  # inherited (head training CPU)
    ("cost", "relative_iteration_cpu_saving"),  # inherited (Origin163 kernel unit)
    ("learning", "nats_per_root"),  # inherited
    ("decision", "typed_regret_difference_vs_width32_student"),  # inherited
    ("decision", "typed_regret_difference_vs_F_target"),  # inherited
    ("strength", "expected_score_difference"),  # inherited
    ("size", "byte_ratio_vs_width32"),  # inherited
    ("stopping", "regime_reach_half_fraction"),  # inherited
    (
        "cost",
        "complete_iteration_cpu_saving",
    ),  # inherited (Origin163: package V, same decisions)
    ("cost", "clock_reads_per_search"),  # inherited (Origin163: diagnostic count)
    (
        "decision",
        "typed_regret_difference_V_on_minus_off",
    ),  # inherited (Origin163: equal CPU)
    ("selection", "heldout_validation_pass_share"),  # inherited (Origin163 R04)
    ("learning", "heldout_loss_difference_w32_minus_w2"),  # inherited (Origin163 R05)
    ("learning", "selector_argmin_agreement"),  # inherited (Origin163 R06)
    ("cost", "paid_gpu_seconds_ratio_vs_full_grid"),  # inherited (Origin163 R06)
    ("decision", "typed_regret_difference_vs_tau1"),  # inherited (Origin163 R07)
    ("regime", "reach_half_share"),  # inherited (Origin163 R08)
    ("regime", "overshoot_ratio_q99"),  # inherited (Origin163 R08)
    ("strength", "score_rate"),  # inherited (equal-CPU games; panel = score - 1/2)
    (
        "regime",
        "overshoot_share_reduction_over_1_5",
    ),  # inherited (Origin164 R02); 165: V2 minus V3, C05
    ("cost", "complete_cpu_saving_V2_vs_V"),  # inherited (Origin164 R03)
    (
        "decision",
        "typed_regret_difference_vs_L_same_width",
    ),  # inherited (Origin164 R05/R06)
    ("decision", "typed_regret_difference_upward_vs_w32"),  # inherited (Origin164 R07)
    (
        "selection",
        "certified_lanes_below_32",
    ),  # inherited (Origin164 R04), diagnostic; 165: under V3h
    ("cost", "gpu_seconds_per_student"),  # inherited (Origin164 R06), diagnostic
    ("deploy", "gate_level"),  # inherited (Origin164 R08), diagnostic metadata
    (
        "decision",
        "tied_decision_lowest_prior_share",
    ),  # inherited (Origin164 C09), diagnostic
    (
        "decision",
        "typed_regret_difference_rule_minus_last",
    ),  # new165: R02 rules on frozen networks, test roots (C06)
    (
        "decision",
        "student_gap_change_rule_minus_last",
    ),  # new165: R05 narrow-student gap under V3h vs V2 (C07)
    (
        "cost",
        "complete_cpu_saving_lazy_vs_V2",
    ),  # new165: R03 lazy buckets, fixed N, same decisions (C05)
    (
        "cost",
        "entry_cpu_ratio_lazy_vs_V2",
    ),  # new165: R03 entry segment, diagnostic (part of the above)
    (
        "cost",
        "entry_median_ratio_under_copies",
    ),  # new165: R03 concurrency probe, diagnostic (C05)
    (
        "decision",
        "identity_mismatches",
    ),  # new165: R04 panels and E4, exact, diagnostic (C02, C07)
    (
        "learning",
        "ridge_headroom_concentrated_side",
    ),  # inherited164: flat-prior diagnosis, diagnostic
    (
        "learning",
        "prior_position_dependence_diag",
    ),  # new165: R01 prior rank/static-logit diagnosis, diagnostic
    (
        "decision",
        "typed_regret_difference_repaired_vs_frozen",
    ),  # new165: R02/C06 GPU repair regret delta on frozen ref
    (
        "learning",
        "fanout_share_repaired_N32",
    ),  # new165: R02/C06 held-out fan-out diagnostic
    (
        "cost",
        "complete_cpu_saving_reuse_vs_V2",
    ),  # new165: R03/C05 O(occupied) bucket reuse complete CPU
    (
        "cost",
        "complete_cpu_saving_lazypref_vs_V2",
    ),  # new165: R03/C05 prefetch-kept lazy complete CPU (diagnostic)
    (
        "cost",
        "entry_cpu_ratio_reuse_vs_V2",
    ),  # new165: R03/C05 entry segment diagnostic (part of complete CPU)
    (
        "decision",
        "q_minus_prior_at_top1_repaired",
    ),  # new165: R05/C06 Item 4 unconditional top-1 contribution
    (
        "selection",
        "bootstrap_seed_width_flip_rate",
    ),  # inherited164: 32-seed B=20,000 Holm stability, diagnostic
    (
        "learning",
        "unrepaired_parity_saturation_diag",
    ),  # new165: R01 15-lane saturation audit, diagnostic
    (
        "cost",
        "complete_cpu_saving_v5_vs_V2",
    ),  # new165: R03/C05 V5 complete CPU ablation, diagnostic
    (
        "cost",
        "server_lifecycle_g5d_audit",
    ),  # new165: R03/C05 4,600-query multi-TypeId G5d audit, diagnostic
    (
        "decision",
        "typed_regret_difference_eb_minus_last",
    ),  # new165: R04/C06 Empirical-Bayes striatal rule eb regret delta
    (
        "learning",
        "cls_small_nn_impact_diag",
    ),  # new165: R05/C07 144-model CLS small-NN held-out diagnostic
    (
        "learning",
        "hetero_external_8engine_diag",
    ),  # inherited164: segregated 8-engine external diagnostic
    (
        "learning",
        "chinese_go_d4_komi_diag",
    ),  # new165: R01/C03 Chinese-Go D4-komi diagnostic
    (
        "learning",
        "pass_barrier_d4_gauge_diag",
    ),  # new165: R02/C06 CN Go D4 + STN pass-barrier diagnostic
    (
        "decision",
        "typed_regret_abinitio_gen3_vs_gen0",
    ),  # new165: R03/C07 zero-teacher ab-initio Gen3-Gen0 regret delta
    (
        "learning",
        "abinitio_selfplay_convergence_diag",
    ),  # new165: R03/C04/C07 zero-teacher I9 + fan-out diagnostic
    (
        "cost",
        "abinitio_roofline_velocity_diag",
    ),  # new165: R04/C05 Amdahl-Roofline width velocity diagnostic
    (
        "cost",
        "complete_cpu_saving_v5eb_vs_V2",
    ),  # new165: R05/C05 unified V5_eb complete CPU diagnostic
}
DIRECT_CONSUMERS = {
    "diag:chinese_go_d4_komi": "N165-R01",
    "repair165:regret_vs_frozen": "N165-R02",
    "repair165:cn2_d4_pass_barrier": "N165-R02",
    "games:V5eb_rep16_165_vs_V2_frozen32_cn2": "N165-R02",
    "games:SmallNN_evb_vs_frozen_w8_go9cn": "N165-R02",
    "games:SmallNN_evb_vs_frozen_w16_go9cn": "N165-R02",
    "abinitio:regret_gen3_vs_gen0": "N165-R03",
    "abinitio:selfplay_and_i9_diag": "N165-R03",
    "games:AbInitio_w8_G3_vs_Gen0_w8": "N165-R03",
    "games:AbInitio_w16_G3_vs_Gen0_w16": "N165-R03",
    "cost:abinitio_roofline_velocity": "N165-R04",
    "games:AbInitio_w8_G3_V5eb_vs_V2_frozen32": "N165-R04",
    "games:AbInitio_w16_G3_V5eb_vs_V2_frozen32": "N165-R04",
    "reuse165:complete_cost": "N165-R05",
    "v5eb:complete_cost": "N165-R05",
    "reuse165:server_g5d": "N165-R05",
    "reuse165:budget_tail": "N165-R05",
    "rule:eb_repaired165": "N165-R05",
    "games:V2eb_rep16_165_vs_V2_rep16_165_23": "N165-R05",
    "external:hetero_8engine_segregated165": "N165-R06",
    "identity:panels_i1_i9_and_c08": "N165-R07",
    "selection:holm_20k_stability165": "N165-R07",
    "games:V5eb_rep16_165_vs_V2_frozen32_23": "N165-R08",
    "gate:deploy_level165": "N165-R08",
}
NON_EMPIRICAL = {
    "derived",
    "numerically_checked",
    "implementation_verified",
    "exact_property",
    "diagnostic",
    "blocked",
}
DERIVED_FIELDS = {"namespace_priorities", "empirical_events"}


class ContractError(ValueError):
    """An input cannot support the requested accounting."""


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    )
    os.replace(temporary, path)


def finite(x, label):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ContractError(f"{label}: expected a finite number")
    return float(x)


def scheduling_distribution(scores):
    if not scores:
        return {}
    top = max(scores.values())
    exps = {k: math.exp(scores[k] - top) for k in sorted(scores)}
    total, n = math.fsum(exps.values()), len(scores)
    return {
        k: EXPLORATION / n + (1 - EXPLORATION) * exps[k] / total for k in sorted(scores)
    }


def event_identity(event):
    components = sorted({c["sha256"] for c in event["raw_components"]})
    return digest(
        {
            "origin": 165,
            **{
                k: event[k]
                for k in (
                    "namespace",
                    "unit",
                    "semantic_consumer",
                    "comparison",
                    "resource_contract",
                    "workload_contract",
                )
            },
            "components": components,
        }
    )


def validate_event(source):
    event = copy.deepcopy(source)
    required = {
        "namespace",
        "unit",
        "semantic_consumer",
        "candidate_id",
        "comparison",
        "estimand",
        "resource_contract",
        "workload_contract",
        "panel",
        "raw_components",
        "diagnostic",
        "evidence_status",
        "correlation_group",
    }
    if required - set(event):
        raise ContractError(f"event missing fields: {sorted(required - set(event))}")
    if (event["namespace"], event["unit"]) not in UNITS:
        raise ContractError(
            "unregistered namespace/unit pair: "
            + event["namespace"]
            + "/"
            + event["unit"]
        )
    if event["evidence_status"] not in NON_EMPIRICAL | {"finite_empirical_panel"}:
        raise ContractError("unknown evidence status")
    if event["evidence_status"] in NON_EMPIRICAL and not event["diagnostic"]:
        raise ContractError("non-empirical evidence must be diagnostic")
    expected = DIRECT_CONSUMERS.get(event["semantic_consumer"])
    if event["candidate_id"] is not None and event["candidate_id"] != expected:
        raise ContractError(
            "candidate is not the declared direct consumer of "
            + event["semantic_consumer"]
        )
    if event["candidate_id"] is None and not event["diagnostic"]:
        raise ContractError("a performance event requires a registered direct consumer")
    if event["namespace"] == "size" and not event["diagnostic"]:
        raise ContractError("size is an exact property: diagnostic only (R09)")
    if event["namespace"] == "deploy" and not event["diagnostic"]:
        raise ContractError(
            "deploy levels are judgments: diagnostic metadata only (R08/R09)"
        )
    for c in event["raw_components"]:
        if len(c.get("sha256", "")) != 64:
            raise ContractError("raw component requires a SHA-256")
    panel = event["panel"]
    if panel is not None:
        for f in ("gain", "lower", "upper"):
            panel[f] = finite(panel[f], "panel." + f)
        if not panel["lower"] <= panel["gain"] <= panel["upper"]:
            raise ContractError("panel interval does not contain its point estimate")
    elif not event["diagnostic"]:
        raise ContractError("performance event requires a panel")
    event["raw_components"] = sorted(
        {canonical(c): c for c in event["raw_components"]}.values(), key=canonical
    )
    event["event_id"] = "empirical165:" + event_identity(event)
    event["independent_replication_claim"] = False
    return event


def event_score(event):
    if event["candidate_id"] is None:
        return 0.0, "no_registered_direct_consumer"
    if event["diagnostic"] or event["evidence_status"] in NON_EMPIRICAL:
        return 0.0, "diagnostic_or_nonempirical_no_performance_credit"
    panel = event["panel"]
    if event["namespace"] == "strength":
        if panel["lower"] <= 0 <= panel["upper"]:
            return 0.0, "score_interval_contains_zero"
        gain = panel["lower"] if panel["lower"] > 0 else panel["upper"]
        return max(-SCORE_LIMIT, min(SCORE_LIMIT, gain)), "interval_bound_nearest_zero"
    return max(
        -SCORE_LIMIT, min(SCORE_LIMIT, panel["gain"])
    ), "finite_panel_exploration_heuristic"


def admit(events, registered):
    ledger = {}
    for source in events:
        e = validate_event(source)
        if e["event_id"] in ledger:
            if digest(ledger[e["event_id"]]["panel"]) != digest(e["panel"]):
                raise ContractError("same event identity with a different panel")
            continue
        cid = e["candidate_id"]
        if cid is not None and cid not in registered:
            e["active_state"], e["score"], e["score_reason"] = (
                "deferred",
                0.0,
                "candidate_not_admitted",
            )
        else:
            e["active_state"] = (
                "diagnostic" if e["diagnostic"] or cid is None else "admitted"
            )
            e["score"], e["score_reason"] = event_score(e)
        ledger[e["event_id"]] = e
    atoms = {}
    for eid, e in sorted(ledger.items()):
        for c in e["raw_components"]:
            a = atoms.setdefault(
                "raw165:" + c["sha256"], dict(sha256=c["sha256"], uses=[], event_ids=[])
            )
            use = {k: c.get(k) for k in ("role", "path")}
            if use not in a["uses"]:
                a["uses"].append(use)
            a["event_ids"].append(eid)
    for a in atoms.values():
        a["event_ids"] = sorted(set(a["event_ids"]))
        a["shared_component"] = len(a["event_ids"]) > 1
        a["independent_replication_count"] = None
    return dict(sorted(ledger.items())), dict(sorted(atoms.items()))


def parent_unit_priority(slot, cid):
    """Log priority of one parent candidate for one (namespace, unit).

    Origin164 stores one record per resource contract under the unit ({contract: record}); a flat
    record ({"log_priority": ...}) is also accepted. The unit value is the mean over the parent's
    contract records; an empty slot gives None. (C10 correction: the first version read a flat
    record only and failed on the Origin164 layout.)"""
    if slot is None:
        return None, []
    if "log_priority" in slot:
        return finite(slot["log_priority"], cid), [None]
    contracts = sorted(
        k for k, v in slot.items() if isinstance(v, dict) and "log_priority" in v
    )
    if not contracts:
        return None, []
    values = [finite(slot[k]["log_priority"], f"{cid}/{k}") for k in contracts]
    return math.fsum(values) / len(values), contracts


def compatible_prior(candidate, parent, namespace, unit):
    used = []
    for cid in sorted(set(candidate.get("lineage", []))):
        slot = (
            parent["candidates"][cid]
            .get("namespace_priorities", {})
            .get(namespace, {})
            .get(unit)
        )
        value, contracts = parent_unit_priority(slot, cid)
        if value is not None:
            used.append(
                dict(candidate_id=cid, log_priority=value, parent_contracts=contracts)
            )
    value = (
        PRIOR_FACTOR * math.fsum(x["log_priority"] for x in used) / len(used)
        if used
        else 0.0
    )
    return dict(
        log_prior=value,
        compatible_parents=used,
        factor=PRIOR_FACTOR,
        fallback=None if used else "no_compatible_parent_namespace_zero",
        rule="0.25 mean over lineage parents of the mean same-namespace-and-unit final164 log priority "
        "over the parent's resource contracts",
        new_empirical_credit=0,
    )


def typed_priorities(candidates, parent, ledger):
    admitted = [e for e in ledger.values() if e["active_state"] == "admitted"]
    weights, drift = {}, {}
    for namespace, unit in sorted(UNITS):
        priors = {
            cid: compatible_prior(c, parent, namespace, unit)
            for cid, c in sorted(candidates.items())
        }
        prior_scores = {cid: p["log_prior"] for cid, p in priors.items()}
        prior_q = scheduling_distribution(prior_scores)
        contexts = sorted(
            {
                e["resource_contract"]
                for e in admitted
                if (e["namespace"], e["unit"]) == (namespace, unit)
            }
        )
        by_context = {}
        for context in contexts:
            records = {}
            for cid in sorted(candidates):
                chosen = sorted(
                    (
                        e
                        for e in admitted
                        if e["candidate_id"] == cid
                        and e["namespace"] == namespace
                        and e["unit"] == unit
                        and e["resource_contract"] == context
                    ),
                    key=lambda e: e["event_id"],
                )
                score = (
                    math.fsum(e["score"] for e in chosen) / len(chosen)
                    if chosen
                    else 0.0
                )
                records[cid] = dict(
                    initial_log_priority=prior_scores[cid],
                    empirical_score=score,
                    log_priority=prior_scores[cid] + score,
                    event_ids=[e["event_id"] for e in chosen],
                    aggregation="one score per (namespace, unit, resource contract): mean of its events",
                )
            q = scheduling_distribution(
                {cid: r["log_priority"] for cid, r in records.items()}
            )
            for cid in records:
                records[cid]["proposal_weight"] = q[cid]
            kl = math.fsum(q[c] * math.log(q[c] / prior_q[c]) for c in q)
            increment = max(abs(r["empirical_score"]) for r in records.values())
            bound = (1 - EXPLORATION) * increment**2 / 2
            if kl > bound + 2e-13 or kl > KL_BOUND + 2e-13:
                raise ContractError("namespace KL exceeds the fixed-roster bound")
            drift[f"{namespace}/{unit}/{context}"] = dict(
                kl_current_to_prior=kl,
                derived_bound_nats=bound,
                global_bound_nats=KL_BOUND,
                max_abs_increment=increment,
                candidate_count=len(records),
                performance_guarantee=False,
            )
            by_context[context] = dict(candidates=records, prior_weights=prior_q)
        weights.setdefault(namespace, {})[unit] = dict(
            contexts=by_context, contexts_not_pooled=True, priors=priors
        )
        for cid, c in candidates.items():
            c.setdefault("namespace_priorities", {}).setdefault(namespace, {})[unit] = {
                ctx: copy.deepcopy(v["candidates"][cid])
                for ctx, v in by_context.items()
            }
    for cid, c in candidates.items():
        c["empirical_events"] = sorted(
            e["event_id"] for e in admitted if e["candidate_id"] == cid
        )
    return weights, drift


def historical_registry(parent_mutations, parent, current, ledger):
    entries = []
    for old in parent_mutations["entries"]:
        entries.append(
            dict(
                context_id="origin165:inherited164:" + old["context_id"],
                candidate_id=old.get("candidate_id"),
                inherited_context=copy.deepcopy(old),
                source=dict(
                    sha256=PARENT_MUTATIONS_SHA,
                    json_pointer=f"/entries/context_id={old['context_id']}",
                ),
                proposed165_mutation=copy.deepcopy(old.get("proposed164_mutation")),
                historical_failure_status_upgraded=False,
                individual_mutation_executed=False,
                new_performance_credit=0,
            )
        )
    for cid, old in sorted(parent["candidates"].items()):
        entries.append(
            dict(
                context_id="origin165:final164:" + cid,
                candidate_id=cid,
                inherited_context={
                    k: v for k, v in old.items() if k not in DERIVED_FIELDS
                },
                source=dict(
                    sha256=PARENT_HARNESS_SHA, json_pointer="/candidates/" + cid
                ),
                proposed165_mutation=dict(
                    kind="retain_named_component",
                    operation="reuse only through compatible namespace priors",
                ),
                historical_failure_status_upgraded=False,
                individual_mutation_executed=False,
                new_performance_credit=0,
            )
        )
    entries.sort(key=lambda z: z["context_id"])
    if len({e["context_id"] for e in entries}) != len(entries):
        raise ContractError("historical context collision")
    current_routes = {
        cid: dict(
            reserves=c.get("reserves", []),
            lineage=c.get("lineage", []),
            implementation_status=c.get("implementation_status"),
            theory_status=c.get("theory_status"),
        )
        for cid, c in sorted(current.items())
    }
    return dict(
        schema="origin165_historical_component_mutations/v1",
        context_accounting=dict(
            inherited164=len(parent_mutations["entries"]),
            final164_candidates_added=len(parent["candidates"]),
            retained165_contexts=len(entries),
        ),
        entries=entries,
        operator_counts=dict(
            Counter(str((e["proposed165_mutation"] or {}).get("kind")) for e in entries)
        ),
        current165_candidates=current_routes,
        consumers=[
            dict(
                event_id=eid,
                candidate_id=e["candidate_id"],
                consumer=e["semantic_consumer"],
                state=e["active_state"],
                score=e["score"],
                reason=e["score_reason"],
            )
            for eid, e in sorted(ledger.items())
        ],
        historical_new_empirical_credit=0,
        historical_failure_status_upgrades=0,
    )


JUDGMENT_CODES = dict(
    novelty=("N0", "N1", "N2", "N3"),
    significance=("S0", "S1", "S2", "S3"),
    deploy=("D0", "D1", "D2", "D3"),
    convergence=("exploring", "narrowing", "converging", "converged"),
)


def judgment_metadata(candidates):
    """Per-stage judgments of the Origin165 request, validated and tabulated; they never enter a score."""
    table = {}
    for cid, c in sorted(candidates.items()):
        j = c.get("judgment")
        if not j:
            raise ContractError(cid + ": stage judgment missing")
        for key, codes in JUDGMENT_CODES.items():
            if str(j.get(key, "")).split(":")[0].strip() not in codes:
                raise ContractError(f"{cid}: judgment {key} not in {codes}")
        table[cid] = {k: str(j[k]).split(":")[0].strip() for k in JUDGMENT_CODES}
    counts = {k: dict(Counter(v[k] for v in table.values())) for k in JUDGMENT_CODES}
    return dict(per_candidate=table, counts=counts, enters_scores=False)


def materialize(registry, parent, parent_mutations, events, stage):
    candidates = copy.deepcopy(registry["candidates"])
    expected = {"N165-" + s for s in ORDER[: ORDER.index(stage) + 1]}
    if set(candidates) != expected:
        raise ContractError("candidate registry is not the admitted stage prefix")
    ledger, atoms = admit(events, set(candidates))
    weights, drift = typed_priorities(candidates, parent, ledger)
    judgments = judgment_metadata(candidates)
    result = copy.deepcopy(registry)
    result.update(
        schema="origin165_identity_qualified_mathharness/v1",
        materialization_stage=stage,
        candidates=dict(sorted(candidates.items())),
        evidence165=ledger,
        components165=atoms,
        namespace_weights165=weights,
        scheduling_drift165=drift,
        proposal_semantics165=dict(
            prior_factor=PRIOR_FACTOR,
            score_clip=[-SCORE_LIMIT, SCORE_LIMIT],
            uniform_exploration_share=EXPLORATION,
            kl_bound_nats=KL_BOUND,
            one_score_per_namespace_unit_resource_contract=True,
            width_family_correlation_group="events of widths, seeds and budgets under one contract are averaged",
            not_bayesian_posteriors=True,
            source_aliases_not_independent_replications=True,
        ),
        inherited_evidence164=dict(
            source_sha256=PARENT_HARNESS_SHA,
            new165_event_credit=0,
            reuse="compatible namespace priors only",
        ),
        namespace_state="materialized current evidence with compatible final164 priors",
        stage_judgments165=judgments,
    )
    mutation = historical_registry(
        parent_mutations, parent, result["candidates"], ledger
    )
    summary = dict(
        schema="origin165_harness_summary/v1",
        stage=stage,
        current_candidates=len(candidates),
        historical_contexts=mutation["context_accounting"],
        admitted_events=sum(e["active_state"] == "admitted" for e in ledger.values()),
        diagnostic_events=sum(
            e["active_state"] == "diagnostic" for e in ledger.values()
        ),
        deferred_events=sum(e["active_state"] == "deferred" for e in ledger.values()),
        admitted_by_score_sign={
            k: sum(
                e["active_state"] == "admitted" and f(e["score"])
                for e in ledger.values()
            )
            for k, f in (
                ("positive", lambda x: x > 0),
                ("zero", lambda x: x == 0),
                ("negative", lambda x: x < 0),
            )
        },
        raw_components=len(atoms),
        shared_components=sum(a["shared_component"] for a in atoms.values()),
        max_kl=max((d["kl_current_to_prior"] for d in drift.values()), default=0.0),
        judgment_counts=judgments["counts"],
        judgments_enter_scores=False,
        independent_replication_count=None,
        original_P2_promoted=False,
    )
    return result, mutation, summary


def run(d, run_dir, p164, events, stage="C10"):
    t0 = (time.perf_counter_ns(), resource.getrusage(resource.RUSAGE_SELF))
    registry = read(Path(d) / "MATHHARNESS165.json")
    parent_path, mutation_path = (
        Path(p164) / "MATHHARNESS164.json",
        Path(p164) / "MUTATIONS164.json",
    )
    if (
        sha(parent_path) != PARENT_HARNESS_SHA
        or sha(mutation_path) != PARENT_MUTATIONS_SHA
    ):
        raise ContractError("final164 authority identity mismatch")
    parent, parent_mutations = read(parent_path), read(mutation_path)
    for e in events:
        for c in e["raw_components"]:
            if sha(c["path"]) != c["sha256"]:
                raise ContractError("raw component changed: " + c["path"])
    result, mutation, summary = materialize(
        registry, parent, parent_mutations, events, stage
    )
    if mutation["context_accounting"] != dict(
        inherited164=1231, final164_candidates_added=20, retained165_contexts=1251
    ):
        raise ContractError("historical registry count changed")
    signature = digest(
        dict(
            stage=stage,
            events=[validate_event(e)["event_id"] for e in events],
            materializer=sha(Path(__file__)),
            parent=PARENT_HARNESS_SHA,
        )
    )
    result["materialization165"] = dict(
        input_signature=signature, stage=stage, materializer_sha256=sha(Path(__file__))
    )
    usage = resource.getrusage(resource.RUSAGE_SELF)
    cost = dict(
        wall_ns=time.perf_counter_ns() - t0[0],
        cpu_s=(usage.ru_utime + usage.ru_stime) - (t0[1].ru_utime + t0[1].ru_stime),
        scope="harness materialization only; not scientific computation",
    )
    folder = Path(run_dir) / "harness165" / stage / signature[:20]
    for name, value in (
        ("MATHHARNESS165.json", result),
        ("MUTATIONS165.json", mutation),
        ("HARNESS_SUMMARY165.json", dict(summary, cost=cost)),
        ("WEIGHT_TRANSITIONS165.json", result["scheduling_drift165"]),
        ("EVENTS165.json", events),
    ):
        write(folder / name, value)
        write(Path(d) / name, value)
    return dict(summary, signature=signature, cost=cost)
