#!/usr/bin/env python3
"""Re-analysis of the v1.0.1 (Origin174, attempt 3) C08 arena with the v1.1.0 statistics.

No game is replayed. The per-game file arena_pairs174.jsonl is regrouped into pair records and
every suite is recomputed with tools.quartz174.arena.compute_manski_and_hoeffding as fixed in
v1.1.0 (opening-cluster bootstrap and Hoeffding units, sha256 lane seeds). The published suite
JSON is read next to it so that each published figure sits beside its recomputed value. The
direct Bradley-Terry Elo of quartz_prod against fixed (suites 2 and 3, the cohort that the
published `bt_mle_direct_attempt_only_*` fields use) also gets an opening-cluster bootstrap.

usage: reanalyze_arena174.py <c08_arena_a3 dir> <out.json>
"""

from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.quartz174.arena import ALPHA_K, compute_manski_and_hoeffding  # noqa: E402
from quartz.elo import fit_bradley_terry_elo  # noqa: E402

K_ATTEMPT = 3  # the published raw directory is c08_arena_a3
ALPHA_K3 = 0.05 / (K_ATTEMPT * (K_ATTEMPT + 1))
PRIMARY = (
    "suite2_combo171_prod_vs_fixed",
    "suite3_combo171_prod_vs_alloc",
    "suite4_gen2_174_prod_vs_fixed",
)
SCORE = {"win": 1.0, "draw": 0.5, "loss": 0.0}


def pair_records(rows: list[dict]) -> dict[str, list[dict]]:
    by_pair: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_pair[(r["suite"], r["lane"], int(r["pair"]))].append(r)
    out: dict[str, list[dict]] = collections.defaultdict(list)
    for (suite, lane, pair), games in sorted(by_pair.items()):
        games.sort(key=lambda g: bool(g["swap"]))
        out[suite].append(
            {
                "lane": lane,
                "pair_id": pair,
                "opening_hash": games[0]["opening_hash"],
                "arm_a_eval_sha256": games[0]["evaluator_sha256_a"],
                "arm_b_eval_sha256": games[0]["evaluator_sha256_b"],
                "games": [
                    {"a_player": int(g["a_player"]), "status": g["outcome_category"]}
                    for g in games
                ],
            }
        )
    return out


def direct_bt_cluster_bootstrap(
    recs: dict[str, list[dict]], n_boot: int, seed: int
) -> dict:
    """Elo(quartz_prod) - Elo(fixed) from suites 2 and 3 as in arena.py, resampling openings."""

    def clusters(suite: str) -> list[tuple[float, int]]:
        acc: dict[tuple, list[float]] = collections.defaultdict(lambda: [0.0, 0])
        for pr in recs[suite]:
            for g in pr["games"]:
                pts = SCORE.get(
                    g["status"], 0.5
                )  # censored games count as half, as in arena.py
                a = acc[(pr["lane"], pr["opening_hash"])]
                a[0] += pts
                a[1] += 1
        return [tuple(v) for v in acc.values()]

    c2, c3 = clusters(PRIMARY[0]), clusters(PRIMARY[1])

    def elo(sample2, sample3) -> float:
        pts2, n2 = sum(p for p, _ in sample2), sum(n for _, n in sample2)
        pts3, n3 = sum(p for p, _ in sample3), sum(n for _, n in sample3)
        players = ["quartz_prod", "budget_alloc", "fixed_v5eb"]
        edges = [
            ("quartz_prod", "fixed_v5eb", pts2, n2),
            ("quartz_prod", "budget_alloc", pts3, n3),
        ]
        bt = fit_bradley_terry_elo(players, edges, reference_id=None)
        return float(
            bt["players"]["quartz_prod"]["elo"] - bt["players"]["fixed_v5eb"]["elo"]
        )

    point = elo(c2, c3)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        s2 = [c2[i] for i in rng.integers(0, len(c2), len(c2))]
        s3 = [c3[i] for i in rng.integers(0, len(c3), len(c3))]
        boots.append(elo(s2, s3))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "elo": point,
        "cluster_bootstrap95": [float(lo), float(hi)],
        "resamples": n_boot,
        "opening_clusters": [len(c2), len(c3)],
    }


def main() -> None:
    raw_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [
        json.loads(line)
        for line in (raw_dir / "arena_pairs174.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(rows) == 2560, len(rows)
    recs = pair_records(rows)
    suites = {}
    for suite, prs in sorted(recs.items()):
        pub = json.loads((raw_dir / f"{suite}.json").read_text())
        pst = pub["stats"]
        st = compute_manski_and_hoeffding(
            prs,
            k=K_ATTEMPT,
            alpha_k=ALPHA_K3,
            n_boot=10_000,
            boot_seed=int(pub["base_seed"]) % 100000,
        )
        h_new, h_pub = (
            st["weighted_hoeffding_sequential"],
            pst["weighted_hoeffding_sequential"],
        )
        suites[suite] = {
            "games": st["total_games"],
            "pairs": len(prs),
            "opening_clusters": sum(
                v["opening_clusters"] for v in st["per_lane"].values()
            ),
            "macro_capped_midpoint": {
                "published": pst["macro_capped_midpoint"],
                "v110": st["macro_capped_midpoint"],
            },
            "macro_bound_L": {
                "published": pst["macro_bound_L"],
                "v110": st["macro_bound_L"],
            },
            "capped_midpoint_ci95": {
                "published": pst["cluster_bootstrap_10k"]["capped_midpoint_ci95"],
                "v110": st["cluster_bootstrap_10k"]["capped_midpoint_ci95"],
            },
            "bound_L_ci95": {
                "published": pst["cluster_bootstrap_10k"]["bound_L_ci95"],
                "v110": st["cluster_bootstrap_10k"]["bound_L_ci95"],
            },
            "hoeffding_units": {
                "published": len(prs),
                "v110": h_new["units"],
            },  # v1.0.1: one unit per pair
            "hoeffding_n_eff": {"published": h_pub["n_eff"], "v110": h_new["n_eff"]},
            "hoeffding_lower_bound_L": {
                "published": h_pub["lower_bound_L"],
                "v110": h_new["lower_bound_L"],
            },
            "hoeffding_L_gt_half": {
                "published": h_pub["superiority_certified_L_gt_half"],
                "v110": h_new["superiority_certified_L_gt_half"],
            },
            "per_lane_failures": {
                "published": pst["per_lane_failures"],
                "v110": st["per_lane_failures"],
            },
            "lanes_with_repeated_openings": sorted(
                l for l, v in st["per_lane"].items() if v["max_pairs_per_opening"] > 1
            ),
        }
    g6 = {
        "primary_gpu_suites_macro_score_min": min(
            suites[s]["macro_capped_midpoint"]["v110"] for s in PRIMARY
        ),
        "primary_gpu_suites_lower95_min": min(
            suites[s]["capped_midpoint_ci95"]["v110"][0] for s in PRIMARY
        ),
        "primary_gpu_suites_per_lane_failures": sum(
            len(suites[s]["per_lane_failures"]["v110"]) for s in PRIMARY
        ),
        "rapfi_scores": [
            suites[s]["macro_capped_midpoint"]["v110"]
            for s in (
                "suite5_rapfi_nnue_free_prod_vs_fixed",
                "suite6_rapfi_nnue_fair_prod_vs_fixed",
            )
        ],
    }
    out = {
        "schema": "quartz_v110_reanalysis_of_origin174_arena/1",
        "source": str(raw_dir / "arena_pairs174.jsonl"),
        "alpha_k": ALPHA_K3,
        "note_alpha_k_module_default": ALPHA_K,
        "suites": suites,
        "g_prod_06_inputs_v110": g6,
        "direct_bt_elo_suites2_3": direct_bt_cluster_bootstrap(recs, 2000, 17400),
    }
    out_path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for s, v in suites.items():
        print(
            s,
            "clusters",
            v["opening_clusters"],
            "lo95",
            [round(x, 4) for x in v["capped_midpoint_ci95"]["v110"]],
            "hoeffL",
            round(v["hoeffding_lower_bound_L"]["published"], 4),
            "->",
            round(v["hoeffding_lower_bound_L"]["v110"], 4),
            "lane_fail",
            len(v["per_lane_failures"]["v110"]),
        )
    print("G_PROD_06 inputs", json.dumps(g6))
    print("direct BT", json.dumps(out["direct_bt_elo_suites2_3"]))


if __name__ == "__main__":
    main()
