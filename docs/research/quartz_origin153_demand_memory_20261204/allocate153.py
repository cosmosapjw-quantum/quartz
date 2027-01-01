#!/usr/bin/env python3
"""Once-only context-specific empirical allocation; reserve ideas get no trial credit."""

import argparse, collections, hashlib, json, statistics
from common153 import D, RUN, read, write, sha, git
import harness153 as H
import research153 as R

RULES = D / "ALLOCATION_RULES153.json"


def prepare():
    p = {
        "schema": "origin153_allocation_rules/v1",
        "parent_plan_sha256": sha(R.PLAN),
        "driver_sha256": sha(__file__),
        "harness_sha256": sha(H.__file__),
        "cost": "For each L/F and R/P contrast, -0.25 times mean over3timing windows of equal-six-family mean log2 fullCPUratio, clipped[-1,1].",
        "strength": "For the prespecified finite six-family macro completion interval[l,u], credit l if l>0, u if u<0, else0; not a confidence or generalization claim.",
        "proxy": "Common-reference loss is recorded with score0 because reference imitation and actual game utility can disagree.",
        "external": "Score0 for heterogeneous external diagnostics; retain paired outcome completion bounds and all failures.",
        "candidate_attribution": {
            "L/F": "N153-C01 represents the complete implemented demand-memory bundle; component-specific causality not isolated",
            "R/P_and_training": "N153-R08 represents the guarded physical-reinvestment comparison; not a general CTM/SNN benefit",
        },
        "raw_dedup": "canonical semantic trial ID plus exact context; timing replicas have explicit rep1--/rep2-- IDs, never new independent games",
        "prior": "All older candidate/failure/context evidence remains under the frozen parent archive and RESURRECTION153; no transfer of unrelated-context strength.",
        "selection_status": "allocation heuristic declared before extra timing windows; training/game data already observed; no confirmatory post-selection significance claim",
        "reserve_performance_credit": False,
    }
    if RULES.exists():
        assert read(RULES) == p
    else:
        write(RULES, p)
    print("ALLOCATION_RULES153", sha(RULES), flush=True)


def robust(interval):
    lo, hi = interval
    return lo if lo > 0 else hi if hi < 0 else 0.0


def allocate():
    assert not any(
        v["kind"] == "empirical" for v in read(H.PATH)["evidence"].values()
    ), "153 empirical credit already exists; never replay"
    rules = read(RULES)
    assert rules["driver_sha256"] == sha(__file__) and rules["harness_sha256"] == sha(
        H.__file__
    )
    p = R.guard()
    repro = read(D / "REPRO_RESULTS153.json")
    results = read(D / "RESULTS153.json")
    assert repro["status"] == "completed" and repro["raw_cells"] == 3312
    common = {
        "plan_sha256": sha(R.PLAN),
        "binary_sha256": p["binary_sha256"],
        "panel_sha256": p["panel_sha256"],
        "scoring_sha256": sha(RULES),
        "frozen_numerics_sha256": p["scoring_sha256"],
        "models_and_rules_contract": "frozen PLAN153/PANEL153 exact models,typed action maps,lanes and rule settings",
        "parent_context": "origin152 archived; no refit to153 outcomes",
    }
    credits = []
    for comp, arms, candidate in (
        ("L/F", ("F", "L"), "N153-C01"),
        ("R/P", ("P", "R"), "N153-R08"),
    ):
        raw = {
            k: v
            for k, v in repro["raw_id_sha_map"].items()
            if k.rsplit("-", 1)[-1] in arms
        }
        assert len(raw) == 1656
        for ident, digest in raw.items():
            assert sha(RUN / "cost153" / f"{ident}.json") == digest
        metrics = {
            "contrast": comp,
            "three_window": repro["pooled"][comp],
            "unit": "mean log2 fullCPUratio",
            "physical_and_logical_resources_separate": True,
            "attribution": "whole implemented bundle in the specified contrast; no isolated component attribution",
        }
        credits.append(
            {
                "candidate": candidate,
                "context": {
                    **common,
                    "kind": "timing_" + comp.replace("/", "_"),
                    "resource_estimand": "native_wait4_plus_client_CPU_complete_query_lifecycle",
                    "replication_plan_sha256": sha(D / "REPRO_PLAN153.json"),
                    "contrast": comp,
                },
                "raw": raw,
                "artifact": D / "REPRO_RESULTS153.json",
                "score": repro["pooled"][comp]["allocation_cost_score"],
                "metrics": metrics,
            }
        )
    fitraw = {
        f"fit:{lane}:{seed}:{arm}": sha(
            R.model(lane, seed, arm).with_suffix(".fit.json")
        )
        for lane in R.lanes()
        for seed in R.SEEDS
        for arm in R.ARMS
    }
    model_map = {
        f"{lane}:{seed}:{arm}": sha(R.model(lane, seed, arm))
        for lane in R.lanes()
        for seed in R.SEEDS
        for arm in R.ARMS
    }
    model_map_sha = hashlib.sha256(
        json.dumps(model_map, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    frozen_map = {lane: sha(R.frozen_model(lane)) for lane in R.lanes()}
    frozen_map_sha = hashlib.sha256(
        json.dumps(frozen_map, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    write(
        D / "ALLOCATION_MODEL_MAPS153.json",
        {
            "trained_models": model_map,
            "trained_model_map_sha256": model_map_sha,
            "frozen_models": frozen_map,
            "frozen_model_map_sha256": frozen_map_sha,
            "hash_rule": "sha256 of sorted compact JSON mapping",
        },
    )
    credits.append(
        {
            "candidate": "N153-R08",
            "context": {
                **common,
                "kind": "training_reference_proxy",
                "resource_estimand": "actual_SGD48_common_highbudget_reference",
                "model_map_sha256": model_map_sha,
            },
            "raw": fitraw,
            "artifact": D / "RESULTS153.json",
            "score": 0.0,
            "metrics": results["training"],
        }
    )
    for kind in ("weight", "search"):
        rows = []
        raw = {}
        for spec in R.game_specs():
            if spec["kind"] != kind:
                continue
            path = R.OUT / "games" / f"{spec['id']}.json"
            x = read(path)
            assert x["plan_sha256"] == sha(R.PLAN)
            raw[spec["id"]] = sha(path)
            rows.append(x)
        metrics = results["native_games"][kind]
        assert len(rows) == (184 if kind == "weight" else 92)
        credits.append(
            {
                "candidate": "N153-R08",
                "context": {
                    **common,
                    "kind": kind + "_games",
                    "resource_estimand": "both_physicalB16_trained_R_vs_P"
                    if kind == "weight"
                    else "same_frozen_model_physicalB16_reinvest_vs_nocache",
                    "model_map_sha256": model_map_sha
                    if kind == "weight"
                    else frozen_map_sha,
                    "outcome_weighting": "six game families equal, then all eligible games within each",
                },
                "raw": raw,
                "artifact": D / "RESULTS153.json",
                "score": robust(metrics["macro_completion_bounds"]),
                "metrics": {
                    **metrics,
                    "interval_status": "finite missing-outcome completion interval, not a confidence interval",
                },
            }
        )
    ep = read(RUN / "external153/PLAN.json")
    pairs = collections.defaultdict(dict)
    eraw = {}
    for cell in ep["cells"]:
        path = RUN / "external153" / f"{cell['id']}.json"
        x = read(path)
        assert x["cell"] == cell
        assert x["plan_sha256"] == sha(RUN / "external153/PLAN.json")
        eraw[cell["id"]] = sha(path)
        pairs[cell["panel"], cell["lane"], cell["own_first"], cell["engine"]][
            cell["arm"]
        ] = x
    differences = []
    for key, pair in pairs.items():
        assert set(pair) == {"physical153", "reinvest153"}
        pval = pair["physical153"]["native_wdl"]
        rval = pair["reinvest153"]["native_wdl"]
        plo, phi = (-1.0, 1.0) if pval is None else (pval, pval)
        rlo, rhi = (-1.0, 1.0) if rval is None else (rval, rval)
        differences.append(
            {
                "panel": key[0],
                "lane": key[1],
                "own_first": key[2],
                "engine": key[3],
                "delta_bounds": [rlo - phi, rhi - plo],
            }
        )
    extmetrics = {
        "paired_cells": len(differences),
        "paired_game_count_weighted_delta_bounds": [
            statistics.mean(x["delta_bounds"][i] for x in differences) for i in (0, 1)
        ],
        "pairs": differences,
        "scope": "diagnostic unequal external engines/resources; unscored failures remain unknown; no positive allocation",
    }
    assert len(eraw) == 76 and len(differences) == 38
    credits.append(
        {
            "candidate": "N153-R08",
            "context": {
                **common,
                "kind": "external_diagnostic",
                "resource_estimand": "same_R_weights_physical_or_reinvestB16_vs_heterogeneous_opponents",
                "external_plan_sha256": sha(RUN / "external153/PLAN.json"),
                "binding_sha256": sha(RUN / "external153/BINDINGS.json"),
            },
            "raw": eraw,
            "artifact": D / "EXTERNAL_RESULTS153.json",
            "score": 0.0,
            "metrics": extmetrics,
        }
    )
    before = read(H.PATH)
    out = []
    for c in credits:
        eid = H.credit(
            c["candidate"],
            c["context"],
            c["raw"],
            c["artifact"],
            c["score"],
            c["metrics"],
        )
        out.append(
            {
                "evidence": eid,
                "candidate": c["candidate"],
                "score": c["score"],
                "kind": c["context"]["kind"],
                "raw_trials": len(c["raw"]),
                "context": c["context"],
            }
        )
    after = read(H.PATH)
    write(D / "harness_snapshots/EMPIRICAL153.json", after)
    write(
        D / "ALLOCATION153.json",
        {
            "schema": "origin153_empirical_allocation/v1",
            "source_commit_at_credit": git("rev-parse", "HEAD"),
            "rules_sha256": sha(RULES),
            "harness_source_sha256": sha(H.__file__),
            "entries": out,
            "priority_before": {
                k: v["log_priority"] for k, v in before["candidates"].items()
            },
            "priority_after": {
                k: v["log_priority"] for k, v in after["candidates"].items()
            },
            "proposal_weights_after": {
                k: v["proposal_weight"] for k, v in after["candidates"].items()
            },
            "empirical_ledger_sha256_at_credit": sha(H.PATH),
            "external_paired_completion": extmetrics,
            "interpretation": "bounded context-specific exploration allocation; no posterior probabilities, universal strength, or default promotion",
        },
    )
    print("ALLOCATION153", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "allocate"))
    a = p.parse_args()
    prepare() if a.stage == "prepare" else allocate()
