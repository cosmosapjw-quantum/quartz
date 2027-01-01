#!/usr/bin/env python3
"""Diagnostic C09/C10 calculations; no primary score, model or weight changes."""

import math

from common155 import D, RUN, read, sha, write
import analyze155 as A


def sharp_box(terms):
    """Terms use a witnessed common variable identity and common orientation.

    A shared model or seed alone is not an outcome-identity witness. The caller
    must establish the identity; this function only solves its interval box.
    """
    groups = {}
    for identity, coefficient, lower, upper in terms:
        assert lower <= upper
        assert all(math.isfinite(v) for v in (coefficient, lower, upper))
        if identity not in groups:
            groups[identity] = [0, lower, upper]
        group = groups[identity]
        group[0] += coefficient
        group[1] = max(group[1], lower)
        group[2] = min(group[2], upper)
        assert group[1] <= group[2], "incompatible witnessed variable intervals"
    lower = upper = 0
    for coefficient, left, right in groups.values():
        lower += coefficient * (left if coefficient >= 0 else right)
        upper += coefficient * (right if coefficient >= 0 else left)
    return {
        "lower": lower,
        "upper": upper,
        "width": upper - lower,
        "cancelled_variables": sum(
            coefficient == 0 for coefficient, _, _ in groups.values()
        ),
    }


def conditional_payback(observed_setup, mean_cell_saving, horizons):
    assert math.isfinite(observed_setup) and observed_setup >= 0
    assert math.isfinite(mean_cell_saving)
    assert all(type(n) is int and n >= 0 for n in horizons)
    return {
        "necessary_strict_positive_cell_count_using_observed_setup": math.floor(
            observed_setup / mean_cell_saving
        )
        + 1
        if mean_cell_saving > 0
        else None,
        "upper_bound_on_total_benefit_ns": {
            str(n): n * mean_cell_saving - observed_setup for n in horizons
        },
    }


def main():
    results = read(D / "RESULTS155.json")
    assert results["windows"] == 2 and results["analyzer_sha256"] == sha(A.__file__)
    pairs = read(D / "COST_PAIRS155_ALL.json")
    index = {
        (
            row["window"],
            row["lane"],
            row["context"],
            row["cap"],
            row["resource"],
            row["comparison"],
        ): row
        for row in pairs
    }
    cancellations = []
    for key, gf in index.items():
        if key[-1] != "G/F":
            continue
        cf = index[key[:-1] + ("C/F",)]
        gc = index[key[:-1] + ("G/C",)]
        assert gf["base_id"] == cf["base_id"]
        assert gf["raw_sha256"]["base"] == cf["raw_sha256"]["base"]
        identities = {
            "F": gf["base_id"],
            "G": gf["candidate_id"],
            "C": cf["candidate_id"],
        }
        cells = {
            arm: read(RUN / "cost155" / (identity + ".json"))
            for arm, identity in identities.items()
        }
        for arm, digest in (
            ("F", gf["raw_sha256"]["base"]),
            ("G", gf["raw_sha256"]["candidate"]),
            ("C", cf["raw_sha256"]["candidate"]),
        ):
            assert sha(RUN / "cost155" / (identities[arm] + ".json")) == digest
        assert (
            gc["candidate_id"] == identities["G"] and gc["base_id"] == identities["C"]
        )
        assert gc["raw_sha256"]["candidate"] == gf["raw_sha256"]["candidate"]
        assert gc["raw_sha256"]["base"] == cf["raw_sha256"]["candidate"]
        f, g, c = (cells[arm]["allin_cpu_ns"] for arm in ("F", "G", "C"))
        assert f - g - (f - c) == c - g
        # Deliberately forget the observed F value. Exact shared identity still
        # removes it. This is an information-set demonstration, not a new CI.
        bound = 2 * max(f, g, c)
        box = sharp_box(
            [
                (identities["F"], 1, 0, bound),
                (identities["G"], -1, g, g),
                (identities["F"], -1, 0, bound),
                (identities["C"], 1, c, c),
            ]
        )
        assert box["lower"] == box["upper"] == c - g and box["cancelled_variables"] == 1
        cancellations.append(
            {
                "key": list(key[:-1]),
                "shared_baseline_id": identities["F"],
                "shared_baseline_sha256": gf["raw_sha256"]["base"],
                "difference_of_savings_ns": c - g,
                "masked_baseline_box": box,
            }
        )
    assert len(cancellations) == 736

    acquisition = read(RUN / "gate155/ACQUISITIONS155.json")
    native_cpu = client_cpu = 0
    for identity, item in acquisition["pairs"].items():
        path = RUN / item["path"]
        assert sha(path) == item["sha256"]
        pair = read(path)
        assert pair["spec"]["id"] == identity and pair["status"] == "completed"
        assert set(pair["arms"]) == {"F", "M"}
        for arm in pair["arms"].values():
            native_cpu += arm["native_process"]["cpu_ns"]
            client_cpu += arm["client_cpu_ns"]
    coordinator_cpu = acquisition["coordinator_cpu_ns"]
    assert coordinator_cpu >= client_cpu
    setup = {}
    for arm in ("G", "C"):
        fit = read(RUN / "gate155" / (arm + ".fit.json"))
        assert fit["acquisitions_sha256"] == sha(RUN / "gate155/ACQUISITIONS155.json")
        setup[arm] = {
            "observed_setup_cpu_ns": coordinator_cpu + native_cpu + fit["train_cpu_ns"],
            "coordinator_cpu_ns": coordinator_cpu,
            "native_children_cpu_ns": native_cpu,
            "selected_gate_fit_cpu_ns": fit["train_cpu_ns"],
            "client_cpu_already_in_coordinator_ns": client_cpu,
            "not_observed": "driver imports, preparation before acquisition interval, complete deployment engineering/setup",
            "allocation": "standalone gate scenario; the shared acquisition is charged in full once",
        }
    amortization = {}
    for resource in ("fixed_logical", "cpu"):
        amortization[resource] = {}
        for arm in ("G", "C"):
            rows = [
                dict(row)
                for row in pairs
                if row["resource"] == resource and row["comparison"] == arm + "/F"
            ]
            for row in rows:
                base = read(RUN / "cost155" / (row["base_id"] + ".json"))
                candidate = read(RUN / "cost155" / (row["candidate_id"] + ".json"))
                assert (
                    sha(RUN / "cost155" / (row["base_id"] + ".json"))
                    == row["raw_sha256"]["base"]
                )
                assert (
                    sha(RUN / "cost155" / (row["candidate_id"] + ".json"))
                    == row["raw_sha256"]["candidate"]
                )
                row["cell_saving_cpu_ns"] = (
                    base["allin_cpu_ns"] - candidate["allin_cpu_ns"]
                )
            delta = A.macro(rows, "cell_saving_cpu_ns")
            observed = setup[arm]["observed_setup_cpu_ns"]
            value = delta["macro"]
            amortization[resource][arm] = {
                "equal_family_mean_complete_cell_saving_ns": delta,
                "cell_saving_hull_ns": [
                    min(row["cell_saving_cpu_ns"] for row in rows),
                    max(row["cell_saving_cpu_ns"] for row in rows),
                ],
                "observed_setup_cpu_ns": observed,
                **conditional_payback(observed, value, (1000, 10000, 100000, 1000000)),
                "macro_log2_cost_ratio": results["cost"][resource][arm + "/F"]["macro"],
                "claim": "Conditional replay model using this observed finite workload mixture and unchanged complete-cell protocol. An upper benefit bound above zero does not certify full payback; no future distribution or timing guarantee.",
            }
    result = {
        "schema": "origin155_closing_diagnostics/v1",
        "source_sha256": sha(__file__),
        "results_sha256": sha(D / "RESULTS155.json"),
        "pair_table_sha256": sha(D / "COST_PAIRS155_ALL.json"),
        "acquisition_sha256": sha(RUN / "gate155/ACQUISITIONS155.json"),
        "C09": {
            "actual_shared_raw_baseline_checks": len(cancellations),
            "checks": cancellations,
            "game_outcome_merges": 0,
            "scope": "Same raw cost trial identity only; no merge of distinct games from equal model bytes or seeds; primary intervals unchanged",
        },
        "C10": {
            "setup": setup,
            "amortization": amortization,
            "equation": "B_N(p) <= N*(p dot d_observed) - K_observed, conditional on replaying the measured cell-cost model",
        },
        "new_searches": 0,
        "new_fits": 0,
        "new_performance_credits": 0,
    }
    write(D / "CLOSING_DIAGNOSTICS155.json", result)
    print("CLOSING_DIAGNOSTICS155", sha(D / "CLOSING_DIAGNOSTICS155.json"))


if __name__ == "__main__":
    main()
