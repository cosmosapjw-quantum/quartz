#!/usr/bin/env python3
"""C10: audit of the nine frozen R10 predictions against the coding-loop evidence -> PREDICTIONS161.json.

Each prediction is evaluated by the rule written in R10 (no re-interpretation after the data):
  P1 identity: every b161 switch arm equals b160_V on every fixed-N query (C02).
  P2 budget: V2 has zero initialization-only queries, reach >= 0.95, <= 0.1% above 1.5x, none above 3x (C06).
  P3 timing: V/V2 ratio at N = 128, lower 95% bound >= 1.00; and the small lanes of R03 (tictactoe,
     gravity_connect4, hex5, go5_cn) gain 3-11% (gain = 1 - 1/ratio, rounded to a whole percent) (C05).
  P4 LW: pooled LW - L over widths 2-8 at N = 32: macro < 0 and one-sided upper 95% bound < +0.002 (C07).
  P5 KS: |pooled KS - L over widths 2-8 at N = 32| < 0.005 (point estimate) (C07).
  P6 KSW: (KSW - L) < (LW - L) over widths 4-8 at N = 32, i.e. pooled KSW - LW < 0 (point estimate) (C07).
  P7 widths: L-w64 and L-w128 minus L-w32 at N = 32 within +-0.003 and their 95% intervals contain 0 (C07).
  P8 games: V2 vs V score >= 0.5 with lower 95% bound >= 0.45 (C09).
  P9 gate: the V2 bundle reaches D2 or D3 (C08/C09).
"""

import json

import common161 as C

SMALL = ("tictactoe", "gravity_connect4", "hex5", "go5_cn")


def main():
    c02 = C.read(C.D / "C02_CHECK.json")
    regime = C.read(C.RUN / "regime161" / "REGIME161.json")
    timing = C.read(C.RUN / "timing161" / "TIMING161.json")
    fr = C.read(C.RUN / "learning161" / "frontier161" / "FRONTIER161.json")
    games = C.read(C.RUN / "games161" / "GAMES161.json")
    deploy = C.read(C.RUN / "deploy161" / "DEPLOY161.json")
    out = {}
    ident = c02["identity"]
    out["P1"] = dict(
        held=all(
            ident[a]["equal"] == ident[a]["queries"]
            for a in ("b161_V", "b161_robust", "b161_resident", "b161_V2")
        ),
        evidence={
            a: ident[a] for a in ("b161_V", "b161_robust", "b161_resident", "b161_V2")
        },
    )
    out["P2"] = dict(
        held=bool(regime["pass"]),
        evidence=dict(V2=regime["arms"]["V2"], acceptance=regime["acceptance"]),
    )
    t = timing["bundle_ratio_V_over_V2"]["128"]
    gains = {l: 1 - 1 / timing["per_lane"][l]["ratio_N128"] for l in SMALL}
    # "3-11%" is a rounded statement (R03 measured 3.1-11.3%): each gain, rounded to a whole percent, in [3, 11]
    a, b = t["ci95"][0] >= 1.0, all(3 <= round(100 * g) <= 11 for g in gains.values())
    out["P3"] = dict(
        held=a and b,
        part_a_lower_bound=a,
        part_b_small_lanes=b,
        evidence=dict(ratio=t, small_lane_gain=gains),
    )
    p4 = fr["pooled"]["LW_2-8_N32"]
    out["P4"] = dict(
        held=p4["value"] < 0 and p4["upper95_one_sided"] < 0.002, evidence=p4
    )
    p5 = fr["pooled"]["KS_2-8_N32"]
    out["P5"] = dict(held=abs(p5["value"]) < 0.005, evidence=p5)
    p6 = fr["pooled"]["KSW_minus_LW_4-8_N32"]
    out["P6"] = dict(
        held=p6["value"] < 0,
        evidence=dict(
            KSW_minus_LW=p6,
            KSW_4_8=fr["pooled"]["KSW_4-8_N32"],
            LW_4_8=fr["pooled"]["LW_4-8_N32"],
        ),
    )
    up = {h: fr["upward_vs_L32"][f"w{h}_N32"] for h in (64, 128)}
    out["P7"] = dict(
        held=all(
            abs(v["value"]) <= 0.003 and v["ci95"][0] <= 0 <= v["ci95"][1]
            for v in up.values()
        ),
        evidence=up,
    )
    g = games["V2_vs_V_frozen32"]
    out["P8"] = dict(
        held=g["score"] >= 0.5 and g["ci95"][0] >= 0.45,
        evidence=dict(score=g["score"], ci95=g["ci95"], completed=g["completed"]),
    )
    out["P9"] = dict(
        held=deploy["bundle"]["level"] in ("D2", "D3"),
        evidence=dict(
            level=deploy["bundle"]["level"], criteria=deploy["bundle"]["criteria"]
        ),
    )
    held = sum(v["held"] for v in out.values())
    value = dict(
        schema="origin161_prediction_audit/v1",
        predictions=out,
        held=held,
        refuted=len(out) - held,
        surprise_rate=(len(out) - held) / len(out),
        rules="as written in R10; see module docstring",
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "PREDICTIONS161.json", value)
    print(
        "PREDICTIONS161",
        held,
        "/",
        len(out),
        json.dumps({k: v["held"] for k, v in out.items()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
