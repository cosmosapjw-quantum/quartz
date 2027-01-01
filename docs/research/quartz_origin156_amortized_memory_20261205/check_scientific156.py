"""Independent summary arithmetic only; no fits, games, imports or source edits."""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import time


FAMILIES = ("chess", "connect4", "go", "gomoku", "hex", "tictactoe")
EXPECTED_BRIEF = "44cb7cec3081e612457edc781ed114956af51ff369e81e2e87b5ee944be6845c"
EXPECTED_FULL = "e3dddb971e1b8453d10481d0a0e8e46a5b41965e7bbbdc79ea82b7f825b04e86"


def family(lane):
    if lane in ("chess", "chess960"):
        return "chess"
    if lane.startswith("gomoku") or lane == "rapfi15":
        return "gomoku"
    if lane.startswith("go"):
        return "go"
    return {"gravity_connect4": "connect4", "hex5": "hex", "tictactoe": "tictactoe"}[
        lane
    ]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b)


def completion(row):
    n, w, d, l, u = (row[k] for k in ("N", "W", "D", "L", "unknown"))
    assert n == w + d + l + u
    q = (
        [Fraction(w - l - u, n), Fraction(w - l + u, n)]
        if n
        else [Fraction(-1), Fraction(1)]
    )
    for a, b in zip(q, row["completion_interval"]):
        close(float(a), b)
    return q


def main(source, output):
    start = time.perf_counter_ns()
    source = Path(source).resolve()
    before = digest(source)
    assert before == EXPECTED_BRIEF
    j = json.loads(source.read_text())
    assert j["field_selection"]["source_sha256"] == EXPECTED_FULL
    checks = {
        "macro_summaries": 0,
        "cost_ratio_summaries": 0,
        "completion_rows": 0,
        "native_contrasts": 0,
        "external_routes": 0,
    }
    families_count = {}

    def visit(value):
        if not isinstance(value, dict):
            return
        if {"lanes", "families", "macro"} <= value.keys():
            lanes, fams = value["lanes"], value["families"]
            assert len(lanes) == 23 and set(fams) == set(FAMILIES)
            for f in FAMILIES:
                group = [v for lane, v in lanes.items() if family(lane) == f]
                families_count[f] = len(group)
                close(statistics.mean(group), fams[f])
            close(statistics.mean(fams.values()), value["macro"])
            checks["macro_summaries"] += 1
        for child in value.values():
            if isinstance(child, dict):
                visit(child)

    visit(j)
    for kind in ("cost", "binding_cost"):
        for mode, pairs in j[kind].items():
            for label, row in pairs.items():
                close(2 ** row["macro"], row["macro_cpu_geomean_ratio"])
                for f in FAMILIES:
                    close(2 ** row["families"][f], row["family_cpu_geomean_ratio"][f])
                assert len(row["windows"]) == 2
                close(
                    2 ** statistics.mean(math.log2(v) for v in row["windows"].values()),
                    row["macro_cpu_geomean_ratio"],
                )
                checks["cost_ratio_summaries"] += 1
    for row in j["training"]["comparisons"].values():
        close(
            2 ** row["log2_train_cpu_ratio"]["macro"],
            row["macro_train_cpu_geomean_ratio"],
        )

    native = {}
    total_n = total_unknown = total_alias = 0
    for kind, contrasts in j["native_games"].items():
        for label, row in contrasts.items():
            for part in [
                row["all"],
                row["eligible"],
                *row["families"].values(),
                *row["lanes"].values(),
            ]:
                completion(part)
                checks["completion_rows"] += 1
            family_bounds = {}
            for f in FAMILIES:
                relevant = [
                    completion(r)
                    for lane, r in row["lanes"].items()
                    if family(lane) == f
                ]
                b = [sum(v[k] for v in relevant) / len(relevant) for k in (0, 1)]
                family_bounds[f] = b
                for a, reported in zip(b, row["family_macro_completion_intervals"][f]):
                    close(float(a), reported)
            bound = [sum(v[k] for v in family_bounds.values()) / 6 for k in (0, 1)]
            for a, reported in zip(bound, row["macro_completion_interval"]):
                close(float(a), reported)
            native[kind + " " + label] = {
                "equal_family_exact": [str(x) for x in bound],
                "pooled_exact": [str(x) for x in completion(row["all"])],
                "unknown": row["all"]["unknown"],
                "aliases": row["alias_null_controls"],
                "missing_eligible_lanes": row["missing_eligible_lanes"],
            }
            total_n += row["all"]["N"]
            total_unknown += row["all"]["unknown"]
            total_alias += row["alias_null_controls"]
            checks["native_contrasts"] += 1
    assert total_n == j["native_game_total"] == 736
    ext = j["external"]
    completion(ext["all"])
    for row in ext["routes"].values():
        completion(row)
        assert row["L"] == row["N"] and row["unknown"] == 0
        checks["external_routes"] += 1
    assert sum(r["N"] for r in ext["routes"].values()) == ext["all"]["N"] == 76

    tr = j["training"]
    assert tr["fits"] == 23 * 2 * 8 == 368
    assert tr["total_optimizer_updates"] == tr["fits"] * tr["updates_per_fit"] == 17664
    assert (
        tr["extra_head_gradient_calls"]
        == tr["algebraic_head_pulls"]
        == 23 * 2 * 48 * 2
        == 4416
    )
    assert j["cost_cells"] == j["main_cost_cells"] + j["binding_cost_cells"] == 4232
    assert j["main_cost_cells"] == 23 * 6 * 2 * 5 * 2 == 2760
    assert j["binding_cost_cells"] == 23 * 4 * 2 * 4 * 2 == 1472
    assert j["paired_contrasts"] == 23 * 6 * 2 * 6 * 2 + 23 * 4 * 2 * 5 * 2 == 5152
    assert j["fixed_logical_equal_contrasts"] == 2576
    assert not j["fixed_logical_parity_violations"]
    for mode, row in tr["local_guards"].items():
        assert row["attempts"] == 23 * 2 * 48 == sum(row["reasons"].values()) == 2208
        assert row["accepted"] == row["reasons"]["accepted"]
        assert row["local_nonincrease_violations"] == 0
    assert (
        j["gates"]["planned_pairs"]
        == j["gates"]["active_pairs"] + j["gates"]["terminal_pairs"]
        == 1840
    )
    assert (
        j["gates"]["setup_cpu_ns"]
        == j["gates"]["all_pair_lifetimes_cpu_ns"] + j["gates"]["training_cpu_ns_total"]
    )
    assert j["gates"]["updates"] == j["gates"]["fits"] * 512 == 1536

    binding = j["binding_cost"]["fixed_logical"]["model_gate/legacy155"]
    qp = tr["comparisons"]["Q/P"]
    tg = tr["comparisons"]["T/G"]
    tb = tr["comparisons"]["T/B"]
    delta = qp["base_CE_MSE_improvement"]
    without_renju_lanes = {
        k: v for k, v in delta["lanes"].items() if k != "gomoku15_renju"
    }
    without_renju_families = {
        f: statistics.mean(v for k, v in without_renju_lanes.items() if family(k) == f)
        for f in FAMILIES
    }
    sensitivity = {
        "binding_fixed_logical": {
            "ratio": binding["macro_cpu_geomean_ratio"],
            "relative_cost_reduction": 1 - binding["macro_cpu_geomean_ratio"],
            "ratio_without_chess_family_posthoc": 2
            ** statistics.mean(
                v for f, v in binding["families"].items() if f != "chess"
            ),
            "additive_saving_ns_per_query": binding["additive_saving_ns_per_query"][
                "macro"
            ],
            "additive_saving_ns_per_query_without_chess_family_posthoc": statistics.mean(
                v
                for f, v in binding["additive_saving_ns_per_query"]["families"].items()
                if f != "chess"
            ),
        },
        "Q_P": {
            "geometric_fit_ratio": qp["macro_train_cpu_geomean_ratio"],
            "relative_geometric_fit_cost_reduction": 1
            - qp["macro_train_cpu_geomean_ratio"],
            "pooled_total_fit_cpu_ratio": tr["training_cpu_ns_by_arm"]["Q"]
            / tr["training_cpu_ns_by_arm"]["P"],
            "pooled_total_fit_cpu_saved_ns": tr["training_cpu_ns_by_arm"]["P"]
            - tr["training_cpu_ns_by_arm"]["Q"],
            "base_improvement": delta["macro"],
            "base_without_renju_lane_posthoc": statistics.mean(
                without_renju_families.values()
            ),
            "renju_contribution_to_original_macro": delta["lanes"]["gomoku15_renju"]
            / (8 * 6),
            "go9_cn_contribution_to_original_macro": delta["lanes"]["go9_cn"]
            / (10 * 6),
            "hinge_improvement": qp["hinge_improvement"]["macro"],
            "proxy_improvement": qp["proxy_regret_improvement"]["macro"],
            "families_with_lower_fit_cpu": sum(
                v < 0 for v in qp["log2_train_cpu_ratio"]["families"].values()
            ),
            "lanes_with_lower_mean_log_fit_cpu": sum(
                v < 0 for v in qp["log2_train_cpu_ratio"]["lanes"].values()
            ),
        },
        "T_G": {
            "base_improvement": tg["base_CE_MSE_improvement"]["macro"],
            "base_without_tictactoe_family_posthoc": statistics.mean(
                v
                for f, v in tg["base_CE_MSE_improvement"]["families"].items()
                if f != "tictactoe"
            ),
            "tictactoe_contribution_to_original_macro": tg["base_CE_MSE_improvement"][
                "families"
            ]["tictactoe"]
            / 6,
            "fixed_logical_search_cost_ratio": j["cost"]["fixed_logical"]["T/G"][
                "macro_cpu_geomean_ratio"
            ],
            "cpu_threshold_search_cost_ratio": j["cost"]["cpu"]["T/G"][
                "macro_cpu_geomean_ratio"
            ],
            "student_fit_cost_ratio": tg["macro_train_cpu_geomean_ratio"],
        },
        "T_B": {
            "base_improvement": tb["base_CE_MSE_improvement"]["macro"],
            "base_without_tictactoe_family_posthoc": statistics.mean(
                v
                for f, v in tb["base_CE_MSE_improvement"]["families"].items()
                if f != "tictactoe"
            ),
            "fixed_logical_search_cost_ratio": j["cost"]["fixed_logical"]["T/B"][
                "macro_cpu_geomean_ratio"
            ],
        },
        "scope": "posthoc descriptive concentration checks; exclusions do not replace the frozen primary estimand or create new heldout evidence",
    }
    assert digest(source) == before
    result = {
        "schema": "origin156_independent_scientific_summary_check/v1",
        "status": "completed",
        "scope": "recompute copied summary arithmetic and descriptive sensitivity; no raw episode replay, new fit, game, source mutation or publication verification",
        "input": {
            "path": str(source),
            "sha256": before,
            "bytes": source.stat().st_size,
            "full_results_source": j["field_selection"],
        },
        "script_sha256": digest(__file__),
        "python": platform.python_version(),
        "checks": checks,
        "family_lane_counts": families_count,
        "native": native,
        "native_total": total_n,
        "native_unknown_total": total_unknown,
        "native_alias_games_total": total_alias,
        "sensitivity": sensitivity,
        "elapsed_wall_ns": time.perf_counter_ns() - start,
    }
    Path(output).write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {"status": result["status"], "checks": checks, "sensitivity": sensitivity},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    main(args.source, args.output)
