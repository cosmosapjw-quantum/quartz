#!/usr/bin/env python3
"""C10: apply the R09 rule per research line with the Origin162 results -> CONVERGENCE162.json.

R09 (resolution r: typed regret 0.005, CPU 5%, game score 0.025):
  converged  : the round's effect on the line is below r with its 95% bound, no prediction on it refuted, no new
               mechanism, and the previous label was converging or converged;
  converging : the effect is below 2r, or the remaining effects are engineering-only, and the open set did not grow;
  narrowing  : effects above r are measured and explained, and the line's open questions fell;
  exploring  : a new mechanism was named on the line, a prediction on it was refuted with an effect above r, or its open
               set grew.
A line moves at most one label toward converged per round. Round verdict: "converging" if every deployment-relevant
line is converging or converged and none is exploring; otherwise "more focused work needed", naming the lines.
"""
import json

import common162 as C
import engine162 as E

STEP = ("exploring", "narrowing", "converging", "converged")


def capped(previous, proposed):
    """At most one step toward converged per round; any number back."""
    if previous is None:
        return proposed
    i, j = STEP.index(previous), STEP.index(proposed)
    return STEP[min(j, i + 1)]


def main():
    pred = C.read(C.D / "PREDICTIONS162.json")["predictions"]
    fz = C.read(E.RUN / "learning162" / "FROZEN162.json")["effects"]
    st = C.read(E.RUN / "learning162" / "STUDENTS162.json")["rules"]
    tm = C.read(E.RUN / "timing162" / "TIMING162.json")["ratios"]
    rg = C.read(E.RUN / "regime162" / "REGIME162.json")
    deploy = C.read(E.RUN / "deploy162" / "DEPLOY162.json")
    games = C.read(E.RUN / "games162" / "GAMES162.json")
    prev = C.read(C.P161 / "CONVERGENCE161.json")["lines"]
    lines = {}
    held = lambda k: pred[k]["verdict"] == "held"
    # decision rule: hybrid effect on frozen networks
    h32 = fz["hybrid_N32"]
    refuted = [k for k in ("P1", "P3a", "P3b", "P4", "P3c") if pred[k]["verdict"] == "refuted"]
    proposed = "narrowing" if h32["upper95_one_sided"] < 0 and not refuted else "exploring"
    lines["decision_rule"] = dict(effect_hybrid_N32=h32["value"], ci95=h32["ci95"], effect_hybrid_N128=fz["hybrid_N128"]["value"],
                                  refuted=refuted, mechanism="R02 two tie regimes; C03-C04 value-side fan-out",
                                  previous=prev["decision_rule"]["verdict"],
                                  verdict=capped(prev["decision_rule"]["verdict"], proposed))
    # entry segment (new line in 162; previously part of cost)
    lines["entry"] = dict(complete_cpu_ratio_N32=tm["lazy_process_N32"]["ratio"], complete_cpu_ratio_N128=tm["lazy_process_N128"]["ratio"],
                          entry_ratio_N32=tm["lazy_entry_N32"]["ratio"], families_N128=tm["lazy_process_N128"]["families"],
                          refuted=[k for k in ("P5a", "P5b") if pred[k]["verdict"] == "refuted"],
                          mechanism="R03 cost model refuted (a node per materialized child); fill moves into the search; "
                                    "large boards lose the prefetch hint",
                          previous=None, verdict="exploring")
    # CPU-budget contract
    lines["budget"] = dict(V2=dict(over_1_5=rg["arms"]["V2"]["over_1_5"]), V3=dict(over_1_5=rg["arms"]["V3"]["over_1_5"]),
                           g4_pass=rg["g4_pass"], previous=prev["budget"]["verdict"],
                           verdict=capped(prev["budget"]["verdict"], "converged" if rg["g4_pass"] else "narrowing"))
    # cost line (value-identical micro-optimization) was stopped by NEXT162 item 5
    lines["cost"] = dict(note="not worked on (NEXT162 item 5); the entry line is reported separately",
                         previous=prev["cost"]["verdict"], verdict=prev["cost"]["verdict"])
    # deployment
    level = deploy["bundle"]["level"]
    lines["deployment"] = dict(level_V3=level, criteria=deploy["bundle"]["criteria"], previous=prev["deployment"]["verdict"],
                               verdict="converging" if level in ("D2", "D3") else "narrowing")
    # students under the rules
    ref = [k for k in ("P7", "P8") if pred[k]["verdict"] == "refuted"]
    lines["students"] = dict(narrow_gap_N32=dict(last=st["last"]["pooled"]["Lnarrow_2-8_N32"]["value"],
                                                 hybrid=st["hybrid"]["pooled"]["Lnarrow_2-8_N32"]["value"]),
                             refuted=ref, previous=prev["students"]["verdict"],
                             verdict=capped(prev["students"]["verdict"], "exploring" if ref else "narrowing"))
    lines["selection"] = dict(lanes_below_32=dict(last=st["last"]["lanes_below_32"], hybrid=st["hybrid"]["lanes_below_32"]),
                              previous=prev["selection"]["verdict"], verdict=prev["selection"]["verdict"])
    lines["flat_prior"] = dict(mechanism="value-side bias -> degenerate teacher targets (C03)", retraining="not triggered (P9 refuted)",
                               previous=None, verdict="exploring")
    lines["P2"] = dict(status="unresolved; not promoted; outside the rule", verdict="outside")
    relevant = ("decision_rule", "entry", "budget", "deployment", "students")
    exploring = [k for k in relevant if lines[k]["verdict"] == "exploring"]
    verdict = "converging" if not exploring and all(lines[k]["verdict"] in ("converging", "converged") for k in relevant) \
        else "more focused work needed"
    held_n = sum(v["verdict"] == "held" for v in pred.values())
    tested = sum(v["verdict"] != "untested" for v in pred.values())
    value = dict(schema="origin162_convergence/v1", rule="R09", lines=lines, round_verdict=verdict, exploring_lines=exploring,
                 predictions=dict(held=held_n, tested=tested, untested=len(pred) - tested,
                                  surprise_rate=(tested - held_n) / tested if tested else None),
                 games={k: dict(score=v["score"], ci95=v["ci95"]) for k, v in games.items()},
                 producer_sha256=C.sha(__file__))
    C.write(C.D / "CONVERGENCE162.json", value)
    print("CONVERGENCE162", verdict, json.dumps({k: v["verdict"] for k, v in lines.items()}), flush=True)


if __name__ == "__main__":
    main()
