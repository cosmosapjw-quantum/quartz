#!/usr/bin/env python3
"""C07 reserve: finite completion-width acquisition, independent of win/loss."""

from collections import Counter, defaultdict
import json, math
import research157 as r


def run(budget_seconds=600.0):
    assert math.isfinite(budget_seconds) and budget_seconds > 0
    groups = defaultdict(list)
    sources = {}
    for p in sorted((r.OUT / "games").glob("*.json")):
        g = r.read(p)
        assert g["plan_sha256"] == r.sha(r.PLAN)
        if g["alias_null_control"]:
            continue
        # Retain only fields used below; full move histories are several GiB.
        g["last_state_available"] = g.get("last_state") is not None
        compact = {
            key: g[key]
            for key in (
                "id",
                "spec",
                "candidate_outcome",
                "allin_cpu_ns",
                "status",
                "last_state_available",
                "model_identities",
            )
        }
        groups[g["spec"]["comparison"]].append(compact)
        sources[str(p)] = r.sha(p)
    proposals = {}
    for contrast, games in groups.items():
        lane_n = Counter(g["spec"]["lane"] for g in games)
        family_lanes = Counter(r.family(lane) for lane in lane_n)
        items = []
        for g in games:
            if g["candidate_outcome"] is not None:
                continue
            lane = g["spec"]["lane"]
            fam = r.family(lane)
            width = 2 / (6 * family_lanes[fam] * lane_n[lane])
            cost = max(g["allin_cpu_ns"] / 1e9, 1e-6)
            items.append(
                {
                    "game_id": g["id"],
                    "lane": lane,
                    "family": fam,
                    "width_reduction_if_resolved": width,
                    "cpu_proxy_seconds": cost,
                    "density": width / cost,
                    "status": g["status"],
                    "last_state_available": g["last_state_available"],
                    "model_identities": g["model_identities"],
                }
            )
        items.sort(key=lambda x: (-x["density"], x["game_id"]))
        remaining = budget_seconds
        fractional = 0.0
        whole = []
        cost = 0.0
        for x in items:
            f = min(1.0, remaining / x["cpu_proxy_seconds"])
            fractional += f * x["width_reduction_if_resolved"]
            remaining -= f * x["cpu_proxy_seconds"]
            if f == 1:
                whole.append(x["game_id"])
                cost += x["cpu_proxy_seconds"]
            if remaining <= 0:
                break
        proposals[contrast] = {
            "ranked_unknowns": items,
            "integer_prefix": whole,
            "integer_cost_proxy_seconds": cost,
            "fractional_width_reduction_upper_bound_under_cost_proxy": fractional,
            "integer_prefix_width_reduction": sum(
                x["width_reduction_if_resolved"] for x in items if x["game_id"] in whole
            ),
            "missing_families": sorted(set(r.R0.FAMILIES) - set(family_lanes)),
            "interpretation": "resolving one unknown signed score removes exactly2 times its fixed hierarchical panel weight; no assumed win and no promise of completion",
        }
    result = {
        "schema": "origin157_completion_width_queue/v1",
        "candidate": "N157-C07",
        "budget_cpu_seconds": budget_seconds,
        "source_sha256": r.sha(__file__),
        "plan_sha256": r.sha(r.PLAN),
        "game_inputs": sources,
        "proposals": proposals,
        "status": "executed_queue_construction_only",
        "actual_additional_games": 0,
        "cost_limit": "historical entire-game CPU is a proxy; continuation cost/feasibility unknown; integer prefix is not heterogeneous-knapsack optimum",
    }
    r.write(r.RUN / "analysis157/UNKNOWN_QUEUE157.json", result)
    return result


if __name__ == "__main__":
    v = run()
    print(json.dumps({k: len(x["ranked_unknowns"]) for k, x in v["proposals"].items()}))
