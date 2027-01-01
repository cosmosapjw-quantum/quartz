#!/usr/bin/env python3
"""C10: apply the R09 rule per research line with the Origin162 results -> CONVERGENCE162.json.

R09 (resolution r: typed regret 0.005, CPU 5%, game score 0.025):
  converged  : the round's effect on the line is below r with its 95% bound, no prediction on it refuted, no new
               mechanism, and the previous label was converging or converged;
  converging : the effect is below 2r, or the remaining effects are engineering-only, and the open set did not grow;
  narrowing  : effects above r are measured and explained, and the line's open questions at the end are fewer than at
               the start;
  exploring  : a new mechanism was named on the line, a prediction on it was refuted with an effect above r, or its
               open set grew.
The tests are applied in the order exploring, converged, converging, narrowing; a line whose open set neither grew nor
shrank, with an effect above 2r that is measured and explained, keeps narrowing (the rule leaves this case open; the
minimal reading is used and recorded). A line moves at most one label toward converged per round and can fall back
any number. Open sets are listed here with their sources (stage convergence sections, NEXT162, NEXT163).
Round verdict: "converging" if every line with a deployment consequence is converging or converged and no line is
exploring; otherwise "more focused work needed", naming the exploring lines and the measurement that would move each.
"""

import json

import common162 as C
import engine162 as E

STEP = ("exploring", "narrowing", "converging", "converged")


def label(
    previous,
    effect_bound,
    r,
    refuted_above_r,
    new_mechanism,
    open_start,
    open_end,
    engineering_only,
):
    if new_mechanism or refuted_above_r or len(open_end) > len(open_start):
        proposed, why = (
            "exploring",
            "new mechanism, refutation above r, or open set grew",
        )
    elif (
        effect_bound is not None
        and effect_bound < r
        and previous in ("converging", "converged")
    ):
        proposed, why = (
            "converged",
            "effect bound below r, nothing refuted or new, previous converging or converged",
        )
    elif (effect_bound is not None and effect_bound < 2 * r) or engineering_only:
        proposed, why = (
            "converging",
            "effect below 2r or engineering-only remainder; open set did not grow",
        )
    else:
        proposed, why = (
            "narrowing",
            (
                "open set shrank"
                if len(open_end) < len(open_start)
                else "open set unchanged, effect explained (minimal reading)"
            ),
        )
    if previous is None:
        return proposed, why
    i, j = STEP.index(previous), STEP.index(proposed)
    if j > i + 1:
        return STEP[i + 1], why + "; capped at one step"
    return proposed, why


def main():
    pred = C.read(C.D / "PREDICTIONS162.json")["predictions"]
    fz = C.read(E.RUN / "learning162" / "FROZEN162.json")["effects"]
    tm = C.read(E.RUN / "timing162" / "TIMING162.json")["ratios"]
    rg = C.read(E.RUN / "regime162" / "REGIME162.json")["arms"]
    dep = C.read(E.RUN / "deploy162" / "DEPLOY162.json")
    games = C.read(E.RUN / "games162" / "GAMES162.json")
    prev = {
        k: v["verdict"]
        for k, v in C.read(C.P161 / "CONVERGENCE161.json")["lines"].items()
    }
    refuted = lambda keys: [k for k in keys if pred[k]["verdict"] == "refuted"]
    v3 = dep["subjects"]["V3"]["level"]
    lines = {}

    lines["cost"] = dict(
        previous=prev["cost"],
        effect="not worked on (NEXT162 item 5)",
        effect_bound=0.0,
        r=0.05,
        refuted=[],
        new_mechanism=None,
        open_start=[],
        open_end=[],
        engineering_only=True,
    )
    lines["entry"] = dict(
        previous=None,
        effect=dict(
            complete_cpu_N32=tm["lazy_process_N32"]["ratio"],
            complete_cpu_N128=tm["lazy_process_N128"]["ratio"],
        ),
        effect_bound=None,
        r=0.05,
        refuted=refuted(("P5a", "P5b")),
        new_mechanism="the fill moves into the search; a bucket materialized there costs less than one filled at the entry "
        "(unexplained); 13-19-line boards lose 5-16% at N = 128 (R03 cost model refuted at C02)",
        open_start=[
            "what the entry segment is (R01: model read or table fill)",
            "how it grows under contention (NEXT162 item 2)",
        ],
        open_end=[
            "per-bucket cost difference (profile both arms)",
            "large-board regression: prefetch kept in lazy mode",
            "reuse of the table across searches",
            "per-lane switch or size rule",
        ],
        engineering_only=False,
    )
    lines["budget"] = dict(
        previous=prev["budget"],
        effect=dict(
            V2_over_1_5=rg["V2"]["over_1_5"],
            V3_over_1_5=rg["V3"]["over_1_5"],
            queries=rg["V3"]["queries"],
        ),
        effect_bound=rg["V2"]["over_1_5"] / rg["V2"]["queries"],
        r=0.05,
        refuted=[],
        new_mechanism=None,
        open_start=[],
        open_end=[],
        engineering_only=True,
    )
    g = games.get("V3_vs_V2_frozen32")
    low = C.read(E.RUN / "games162_lowload" / "LOWLOAD_COMPARE162.json")[
        "composite_every_lane"
    ]
    lines["deployment"] = dict(
        previous=prev["deployment"],
        effect=dict(
            V3_level=v3,
            hybrid_alone_level=dep["subjects"]["hybrid"]["level"],
            games_V3_vs_V2=None
            if g is None
            else dict(score=g["score"], ci95=g["ci95"]),
            games_V3_vs_V2_low_load_composite=dict(
                score=low["V3_vs_V2_frozen32"]["score"],
                ci95=low["V3_vs_V2_frozen32"]["ci95"],
            ),
            games_rule_alone=dict(
                score=games["V2hybrid_vs_V2_frozen32"]["score"],
                ci95=games["V2hybrid_vs_V2_frozen32"]["ci95"],
            ),
            games_rule_alone_low_load_composite=dict(
                score=low["V2hybrid_vs_V2_frozen32"]["score"],
                ci95=low["V2hybrid_vs_V2_frozen32"]["ci95"],
            ),
        ),
        effect_bound=None,
        r=0.025,
        refuted=refuted(("P3c",)) if g is not None else [],
        new_mechanism="C09: the baseline's entry under concurrent load carries most of V3's game margin (0.582 under the "
        "protocol, 0.507 with the eight entry-dominated lanes at low load); the hybrid rule loses games "
        "outright where the prior has a fixed favourite (go13_cn, go13_kr: the pass)",
        open_start=[
            "the decision-changing rule needs its own gate cycle (NEXT162 item 1)",
            "the entry under contention in games (NEXT162 item 2)",
        ],
        open_end=[
            "large-board CPU regression of lazy buckets (engineering)",
            "game protocol at low load with a lane-level loss bound (gate revision)",
            "go13_cn and go13_kr collapse under the rule (network repair)",
        ],
        engineering_only=False,
    )
    h32 = fz["hybrid_N32"]
    lines["decision_rule"] = dict(
        previous=prev["decision_rule"],
        effect=dict(
            hybrid_N32=h32["value"],
            ci95=h32["ci95"],
            hybrid_N128=fz["hybrid_N128"]["value"],
        ),
        effect_bound=None,
        r=0.005,
        refuted=refuted(("P1", "P2a", "P2b", "P2c", "P3a", "P3b", "P3c", "P4")),
        refuted_above_r=True,
        new_mechanism="position-independent priors on fan-out roots (go9_jp, go13_kr); gomoku15_free fans out on both sides",
        open_start=[
            "fix the temperature-0 tie rule (NEXT162 item 1)",
            "zero-visit answer (NEXT162 item 1)",
        ],
        open_end=[
            "one-visit fan-outs decide by a degenerate prior in several lanes (network repair)",
            "q at n* <= 1 vs prior per family (go favours q, gomoku prior)",
            "games with the rule alone vs with lazy buckets",
        ],
        engineering_only=False,
    )
    st = C.read(E.RUN / "learning162" / "STUDENTS162.json")["rules"]
    gap_l, gap_h = (
        st["last"]["pooled"]["Lnarrow_2-8_N32"]["value"],
        st["hybrid"]["pooled"]["Lnarrow_2-8_N32"]["value"],
    )
    lines["students"] = dict(
        previous=prev["students"],
        effect=dict(
            narrow_gap_N32_last=gap_l, narrow_gap_N32_hybrid=gap_h, change=gap_h - gap_l
        ),
        effect_bound=abs(gap_h - gap_l) + 0.0005,
        r=0.005,
        refuted=refuted(("P7", "P8")),
        refuted_above_r=False,
        new_mechanism=None,
        open_start=[
            "do P6, P7, the upward gain and the student score survive a sane rule (NEXT162 item 3)"
        ],
        open_end=["student games under V3 (C09)"]
        if "student_V3_vs_L_w32_V3" not in games
        else [],
        engineering_only=False,
    )
    lines["selection"] = dict(
        previous=prev["selection"],
        effect=dict(
            lanes_below_32_last=st["last"]["lanes_below_32"],
            lanes_below_32_hybrid=st["hybrid"]["lanes_below_32"],
        ),
        effect_bound=None,
        r=None,
        refuted=[],
        new_mechanism=None,
        open_start=[
            "delta = 0.010 is wide relative to the measured gaps (NEXT162 fact 5)"
        ],
        open_end=[
            "delta = 0.010 is wide relative to the measured gaps",
            "certification flips with the bootstrap replicate set in 1 of 23 lanes (C07)",
        ],
        engineering_only=False,
    )
    lines["flat_prior"] = dict(
        previous=None,
        effect="value-side asymmetry in seven lanes (C03); retraining not triggered (P9 refuted)",
        effect_bound=None,
        r=0.005,
        refuted=refuted(("P9",)),
        new_mechanism="value-side asymmetry makes both sides' visit targets uninformative (C03)",
        open_start=[
            "side-to-move encoding and training balance in seven lanes (NEXT162 item 4)"
        ],
        open_end=[
            "value-bias repair of the seven lanes",
            "gomoku15_free flat on both sides",
            "position-independent priors in go9_jp and go13_kr",
        ],
        engineering_only=False,
    )
    for name, l in lines.items():
        above = l.get("refuted_above_r", bool(l["refuted"]))
        l["verdict"], l["reason"] = label(
            l["previous"],
            l["effect_bound"],
            l["r"] or 1.0,
            above,
            l["new_mechanism"],
            l["open_start"],
            l["open_end"],
            l["engineering_only"],
        )
    lines["P2"] = dict(
        status="unresolved; not promoted; outside the rule (separate gate)",
        verdict="outside",
    )
    deploy_lines = (
        "decision_rule",
        "entry",
        "budget",
        "deployment",
        "students",
        "selection",
    )
    exploring = [k for k, l in lines.items() if l["verdict"] == "exploring"]
    verdict = (
        "converging"
        if not exploring
        and all(
            lines[k]["verdict"] in ("converging", "converged") for k in deploy_lines
        )
        else "more focused work needed"
    )
    to_move = {
        "entry": "a profile of both arms per family (perf with call graphs) and a lazy variant that keeps the slot prefetch; "
        "the line moves when the 13-19-line boards are no slower at N = 128",
        "decision_rule": "the same test-root panel after the network repair of the flat lanes, and q versus prior at n* <= 1 "
        "by family; the line moves when no lane is worse than the engine rule by more than r",
        "selection": "the step-down with more replicates or an analytic bound at the margin; the line moves when the "
        "certified set does not depend on the replicate seed",
        "flat_prior": "the value-bias repair (side-balanced value targets) trained on the GPU for the seven lanes plus "
        "gomoku15_free, judged by the fan-out share and the test-root regret",
        "deployment": "the large-board CPU regression closed or switched off per lane",
    }
    held = sum(v["verdict"] == "held" for v in pred.values())
    tested = sum(v["verdict"] != "untested" for v in pred.values())
    value = dict(
        schema="origin162_convergence/v1",
        rule="R09",
        lines=lines,
        round_verdict=verdict,
        exploring_lines=exploring,
        measurement_to_move={k: to_move[k] for k in exploring if k in to_move},
        predictions=dict(
            held=held,
            tested=tested,
            untested=len(pred) - tested,
            surprise_rate=(tested - held) / tested if tested else None,
        ),
        games={k: dict(score=v["score"], ci95=v["ci95"]) for k, v in games.items()},
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "CONVERGENCE162.json", value)
    print(
        "CONVERGENCE162",
        verdict,
        json.dumps({k: l["verdict"] for k, l in lines.items()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
