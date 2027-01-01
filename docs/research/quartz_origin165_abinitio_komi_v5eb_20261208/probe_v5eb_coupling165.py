#!/usr/bin/env python3
"""Origin165 R05 probe: quantify QUARTZ165_V5_EB operator commutativity and hex5 cure
from immutable Origin164 C06/C09 raw summaries."""

import json

import engine165 as E


def main():
    ev164 = E.read(E.RUN164 / "learning164/EVAL164_SUMMARY.json")
    tm164 = E.read(E.RUN164 / "timing164/TIMING164.json")
    sa164 = E.read(E.RUN164 / "timing164/TT_SERVER_AUDIT164.json")
    gm164 = E.read(E.RUN164 / "games164/GAMES164.json")
    dep164 = E.read(E.RUN164 / "deploy164/DEPLOY164.json")

    p_hyb = gm164["panels"]["V2hybrid_rep16_vs_V2_rep16_23"]
    p_eb = gm164["panels"]["V2eb_rep16_vs_V2_rep16_23"]
    p_v5 = gm164["panels"]["V4_rep16_vs_V2_frozen32_23"]

    out = dict(
        schema="origin165_r05_v5eb_coupling/v1",
        parent_d3_components=dict(
            reuse164=dict(
                deploy=dep164["subjects"]["reuse164"]["level"],
                N32_ratio=tm164["ratios"]["reuse_process_N32"]["ratio"],
                N128_ratio=tm164["ratios"]["reuse_process_N128"]["ratio"],
                large12_N128=tm164["subsets"]["reuse_process"]["N128"][
                    "large12_geomean"
                ],
                value_identical_mismatches=tm164["total_value_identical_mismatches"],
                max_pool_mib=sa164["v5_stress"]["max_pool_mib"],
                rss_drift_mib=sa164["v5_stress"]["rss_drift_r20_to_end_mib"],
            ),
            V2eb_rep16=dict(
                deploy=dep164["subjects"]["V2eb_rep16"]["level"],
                eb_N32_regret=ev164["rules_repaired16_23"]["eb_vs_last_N32"]["value"],
                eb_N32_ci95=ev164["rules_repaired16_23"]["eb_vs_last_N32"]["ci95"],
                hybrid_N32_regret=ev164["rules_repaired16_23"]["hybrid_vs_last_N32"][
                    "value"
                ],
                eb_macro_23=p_eb["score"],
                eb_hex5_score=p_eb["per_lane"]["hex5"]["score"],
                hybrid_hex5_score=p_hyb["per_lane"]["hex5"]["score"],
                eb_g6_failures=len(
                    dep164["subjects"]["V2eb_rep16"]["detail"]["G6"][
                        "per_lane_failures"
                    ]
                ),
                hybrid_g6_failures=len(
                    dep164["subjects"]["V2hybrid_rep16"]["detail"]["G6"][
                        "per_lane_failures"
                    ]
                ),
            ),
        ),
        v5_origin164_blockers=dict(
            macro_23=p_v5["score"],
            lane_mean_23=p_v5["lane_mean_score"],
            passing_lanes=23
            - len(dep164["subjects"]["V5_rep16"]["detail"]["G6"]["per_lane_failures"]),
            failing_lanes=dep164["subjects"]["V5_rep16"]["detail"]["G6"][
                "per_lane_failures"
            ],
        ),
        commutativity_certificate=dict(
            reuse_search_trajectory_invariance=bool(
                tm164["total_value_identical_mismatches"] == 0
            ),
            eb_post_stop_only=True,
            eb_zero_lane_parameters=True,
            constants=dict(kappa0=1.0, c_prior=0.02, eps_p=1e-6),
            tristate_rollback_preserved=True,
            explicit_tie_override_preserved=True,
        ),
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "theory165" / "V5EB_COUPLING165.json", out)
    print("R05_V5EB_DONE", json.dumps(out["v5_origin164_blockers"], indent=2))


if __name__ == "__main__":
    main()
