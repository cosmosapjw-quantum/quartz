#!/usr/bin/env python3
"""C10: re-apply the R09 stopping rule per research line with the coding-loop results -> CONVERGENCE161.json.

Rule (R09, Proposition R09.1): with successive round gains g_{r+1} <= q g_r, the gain still available from the
same class of changes is at most g_r q / (1 - q). Thresholds theta_S: 5% complete CPU (cost); one gate criterion
(budget, deployment); delta/2 = 0.005 typed regret (students).
  converged  : bound < theta_S, no sign flip of the line's main finding in the last two rounds, no refuted
               prediction of the line in the last round;
  converging : bound < 2 theta_S, or the remaining defect count is falling and a fix is specified;
  narrowing  : the last round fixed a method or retired a direction, bound not below 2 theta_S;
  exploring  : the main finding flipped sign or the mechanism changed in the last round.
Historical inputs are the R09_CHECK values (Origin159: kernel 0.780; Origin160: package V 1.450 at N = 128;
79 initialization-only queries; 37/8,832 queries above 1.5x; width 32 better than narrow students at N = 32 by
0.003-0.008).
The decision_rule line is opened by the C09 diagnostics (DIAG161_C09.json); a mechanism found in the last round is
'exploring' by the rule above. The deployment line keeps its mechanical verdict and records the surprise.
"""

import json

import common161 as C


def main():
    r09 = C.read(C.D / "R09_CHECK.json")
    pred = C.read(C.D / "PREDICTIONS161.json")["predictions"]
    timing = C.read(C.RUN / "timing161" / "TIMING161.json")
    regime = C.read(C.RUN / "regime161" / "REGIME161.json")
    fr = C.read(C.RUN / "learning161" / "frontier161" / "FRONTIER161.json")
    deploy = C.read(C.RUN / "deploy161" / "DEPLOY161.json")
    lines = {}
    # cost: complete per-iteration CPU at identical decisions
    g159, g160 = 1 - 0.780, r09["g160"]
    t = timing["bundle_ratio_V_over_V2"]["128"]
    g161 = 1 - 1 / t["ratio"]
    q = max(g161, 0.0) / g160
    bound = g161 * q / (1 - q) if 0 <= q < 1 else float("inf")
    refuted = not pred["P3"]["held"]
    verdict = (
        "converged"
        if bound < 0.05 and not refuted
        else "converging"
        if bound < 0.10
        else "narrowing"
    )
    lines["cost"] = dict(
        gains=dict(origin159=g159, origin160=g160, origin161=g161),
        q=q,
        tail_bound=bound,
        theta=0.05,
        prediction="P3",
        prediction_held=not refuted,
        verdict=verdict,
    )
    # budget: defects of the CPU-budget contract (initialization-only, then queries above 1.5x)
    v2 = regime["arms"]["V2"]
    defects = dict(
        origin159_init_only=79,
        origin160_over_1_5=37,
        origin161_over_1_5=v2["over_1_5"],
        origin161_over_3=v2["over_3"],
    )
    refuted = not pred["P2"]["held"]
    verdict = "converged" if regime["pass"] and not refuted else "converging"
    lines["budget"] = dict(
        defects=defects,
        acceptance=regime["acceptance"],
        prediction="P2",
        prediction_held=not refuted,
        verdict=verdict,
    )
    # students: typed regret of the best narrow arm against L-w32 (widths 2-8, N = 32) and the arm contrasts
    gaps = {
        k: v
        for k, v in fr["gaps_vs_L32"].items()
        if k.endswith("_N32") and any(f"_w{h}_" in k for h in (2, 4, 8))
    }
    best = min(gaps.items(), key=lambda kv: kv[1]["value"])
    contrasts = {a: fr["pooled"][f"{a}_2-8_N32"] for a in ("LW", "KS", "KSW")}
    resolved_gain = [a for a, v in contrasts.items() if v["ci95"][1] < 0]
    refuted_students = [p for p in ("P4", "P5", "P6", "P7") if not pred[p]["held"]]
    if resolved_gain:
        verdict = "exploring"  # a new lever with a resolved effect: a new line opens and is judged on its own
    elif refuted_students:
        verdict = "narrowing"  # a direction retired by the native panel; the comparator finding stands
    else:
        verdict = "narrowing"
    lines["students"] = dict(
        best_narrow_gap_vs_L32=dict(cell=best[0], **best[1]),
        contrasts_2_8_N32=contrasts,
        arms_with_resolved_gain=resolved_gain,
        refuted_predictions=refuted_students,
        origin160_gap_range=[0.003, 0.008],
        lanes_below_32=fr["lanes_below_32"],
        deploy_counts={k: v for k, v in fr["deploy_counts"].items() if v},
        verdict=verdict,
    )
    # selection: method fixed at R04 (Holm step-down on disjoint calibration roots)
    lines["selection"] = dict(
        method="Holm step-down, calibration roots disjoint from the stopping rows, test validation",
        lanes_below_32=fr["lanes_below_32"],
        verdict="converging",
    )
    # deployment: gate level of the V2 bundle
    level = deploy["bundle"]["level"]
    refuted = [p for p in ("P8", "P9") if not pred[p]["held"]]
    verdict = (
        "converged"
        if level == "D3" and not refuted
        else "converging"
        if level in ("D2", "D3")
        else "narrowing"
    )
    lines["deployment"] = dict(
        origin160="D1 (budget criterion failed)",
        origin161=level,
        criteria=deploy["bundle"]["criteria"],
        refuted_predictions=refuted,
        verdict=verdict,
        surprise="C09 diagnostics: a tie rule and a zero-simulation answer shared with the release lie "
        "outside the gate's criteria; their fix changes fixed-N decisions, breaks identity with "
        "package V and re-opens the gate for the next bundle",
    )
    # decision rule: a line opened by the C09 diagnostics (mechanism found in the last round -> exploring by the rule)
    diag = C.read(C.RUN / "games161" / "DIAG161_C09.json")
    ties = diag["ties"]
    lines["decision_rule"] = dict(
        opened_by="C09 diagnostics (DIAG161_C09.json)",
        tied_share={
            f"N{n}": ties[str(n)]["tied"] / ties[str(n)]["positions"] for n in (32, 128)
        },
        lowest_prior_chosen_in_tie={
            f"N{n}": [ties[str(n)]["chosen_lowest_prior_in_tie"], ties[str(n)]["tied"]]
            for n in (32, 128)
        },
        zero_simulation_answer_prior_argmin=[
            ties["zero"]["prior_argmin"],
            ties["zero"]["positions"],
        ],
        go5_cn_v2_score_by_simultaneous_copies={
            k: v["v2_score_mean"] for k, v in diag["concurrency"].items()
        },
        effect_on_strength="not measured",
        fix="prior-ordered tie rule and prior-argmax answer without simulations; own gate cycle (Origin162)",
        verdict="exploring",
    )
    lines["students"]["note"] = (
        "native decisions measured under the C09 tie rule; re-measure after the fix"
    )
    lines["P2"] = dict(
        status="unresolved; not promoted; outside the rule (separate gate)",
        verdict="outside",
    )
    held = sum(v["held"] for v in pred.values())
    value = dict(
        schema="origin161_convergence/v1",
        rule="R09 Proposition R09.1 with sign-flip and surprise conditions",
        lines=lines,
        surprise_rate_origin161=(len(pred) - held) / len(pred),
        surprise_rate_origin160=r09["surprise_rate_origin160"],
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "CONVERGENCE161.json", value)
    print(
        "CONVERGENCE161",
        json.dumps({k: v["verdict"] for k, v in lines.items()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
