#!/usr/bin/env python3
"""Independent verification of Origin163 C09 (low-load 5-panel equal-CPU games & G6 gate update)."""

import gzip
import json
import sys

import common163 as C
import engine163 as E


def main():
    g = C.read(E.RUN / "games163" / "GAMES163.json")
    dep8 = C.read(E.RUN / "deploy163" / "DEPLOY163_C08.json")
    dep9 = C.read(E.RUN / "deploy163" / "DEPLOY163.json")
    problems = []
    # Independently check every raw lane game archive exists and baseline entry < 0.50
    max_entry_raw = 0.0
    total_games = 0
    for lane in E.lanes():
        with gzip.open(E.RUN / "games163" / f"{lane}.json.gz", "rt") as f:
            d = json.load(f)
        want_n = 480 if lane in E.REPAIR8 else 288
        if len(d["records"]) != want_n:
            problems.append(f"{lane}:game_count({len(d['records'])}!={want_n})")
        total_games += len(d["records"])
        max_entry_raw = max(max_entry_raw, d["max_baseline_entry_ratio"])
    # Check C09 monotonicity: no level raised relative to C08
    order = ("D0", "D1", "D2", "D3")
    for s in dep8["subjects"]:
        l8 = dep8["subjects"][s]["level"]
        l9 = dep9["subjects"][s]["level"]
        if order.index(l9) > order.index(l8):
            problems.append(f"{s}:level_raised({l8}->{l9})")

    p = g["panels"]
    # Audit frozen predictions P1c, P2a, P2b, P2c, P2d
    g13_cn = g["p1c_go13_pass"]["go13_cn"]
    g13_kr = g["p1c_go13_pass"]["go13_kr"]
    p1c = bool(
        abs(g13_cn["pass_share_candidate"] - g13_cn["pass_share_baseline"]) <= 0.05
        and abs(g13_kr["pass_share_candidate"] - g13_kr["pass_share_baseline"]) <= 0.05
    )
    p2a = bool(max_entry_raw < 0.50 and g["low_load_valid_all"])
    v3 = p["V3_vs_V2_frozen32"]
    v2h = p["V2hybrid_vs_V2_frozen32"]
    v4r = p["V4_rep_vs_V2_frozen32_23"]
    p2b = bool(
        0.48 <= v3["score"] <= 0.552
        and any(l in v3["g6_per_lane_failures"] for l in ("go13_cn", "go13_kr"))
    )
    p2c = bool(
        v2h["score"] >= 0.50
        and v2h["ci95"][0] >= 0.45
        and any(l in v2h["g6_per_lane_failures"] for l in ("go13_cn", "go13_kr"))
    )
    p2d = bool(
        v4r["score"] >= 0.50
        and v4r["ci95"][0] >= 0.45
        and len(v4r["g6_per_lane_failures"]) == 0
    )

    out = dict(
        stage="C09",
        total_games=total_games,
        max_baseline_entry_ratio=max_entry_raw,
        low_load_valid_all=p2a,
        panel_scores={
            k: dict(
                score=v["score"],
                ci95=v["ci95"],
                per_lane_failures=v["g6_per_lane_failures"],
            )
            for k, v in p.items()
        },
        go13_pass_repaired=dict(
            go13_cn=dict(
                cand=g13_cn["pass_share_candidate"],
                base=g13_cn["pass_share_baseline"],
                score=g13_cn["score"],
            ),
            go13_kr=dict(
                cand=g13_kr["pass_share_candidate"],
                base=g13_kr["pass_share_baseline"],
                score=g13_kr["score"],
            ),
        ),
        levels_c08={s: v["level"] for s, v in dep8["subjects"].items()},
        levels_c09={
            s: (v["level"], v["blockers"]) for s, v in dep9["subjects"].items()
        },
        predictions=dict(P1c=p1c, P2a=p2a, P2b=p2b, P2c=p2c, P2d=p2d),
        problems=problems,
        **{"pass": not problems},
    )
    C.write(C.RUN / "pending_stage_drafts" / "C09_CHECK.json", out)
    print(
        "C09_CHECK",
        json.dumps(
            dict(
                passed=out["pass"],
                preds=out["predictions"],
                levels_c09=out["levels_c09"],
                problems=problems,
            )
        ),
    )
    if not out["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
