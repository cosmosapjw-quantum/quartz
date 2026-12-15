#!/usr/bin/env python3
"""R03 numeric facts cited in assumptions.md (deterministic, standard library only).

Usage: r03_numbers.py OUT.json
Reads the v1.1.0 quiet-window run 1 C04 record and the Origin174 arena pairs (read-only).
"""
import json
import math
import random
import statistics
import sys
from pathlib import Path

HOME = Path.home()
C04 = HOME / "quantum/research/quartz_v110_release_20261215_run/evidence/quiet_rerun_1/c04run/attempt-1/C04/parity.json"
LAT = HOME / "quantum/research/quartz_v110_release_20261215_run/evidence/quiet_rerun_1/latency110.json"
PAIRS = Path("/mnt/extdrive/QuartzResearch/quartz_origin174_prod_run/c08_arena_a3/arena_pairs174.jsonl")
LANES = ["tictactoe", "othello6", "othello8", "gravity_connect4", "hex5", "chess", "gomoku7", "gomoku15_omok", "go9_cn"]
FAMILY = {"othello6": "othello", "othello8": "othello", "gomoku7": "gomoku", "gomoku15_omok": "gomoku",
          "tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex", "chess": "chess", "go9_cn": "go"}


def k_block(alpha, k):
    return 1.0 - (1.0 - alpha) ** k


def omission(p_true, p_timeout):
    # Requests over the timeout never return and are dropped from the denominator.
    return (p_true - p_timeout) / (1.0 - p_timeout)


def n_zero_failure(lanes=9, p=0.05, fw=0.05):
    n = 1
    while lanes * (1 - p) ** n > fw:
        n += 1
    return n, lanes * (1 - p) ** (n - 1), lanes * (1 - p) ** n


def markov_modulated(seed=2026121500, n_req=102, reps=20000, p_loaded=0.25, share_loaded=0.2, mean_run=500):
    """Two-state load process with marginal exceedance rate share_loaded * p_loaded = 0.05.

    Returns the probability that a window of n_req consecutive requests shows zero exceedances,
    to compare with the independence value 0.95**n_req.
    """
    rng = random.Random(seed)
    leave_loaded = 1.0 / mean_run
    # Stationarity: share_loaded = enter / (enter + leave_loaded)
    enter_loaded = share_loaded * leave_loaded / (1.0 - share_loaded)
    zero = 0
    for _ in range(reps):
        loaded = rng.random() < share_loaded
        hit = False
        for _ in range(n_req):
            if loaded and rng.random() < p_loaded:
                hit = True
                break
            if loaded:
                loaded = rng.random() >= leave_loaded
            else:
                loaded = rng.random() < enter_loaded
        zero += not hit
    return {"marginal_rate": share_loaded * p_loaded, "p_zero_in_window": zero / reps,
            "independent_value": 0.95 ** n_req, "reps": reps, "seed": seed,
            "params": {"p_loaded": p_loaded, "share_loaded": share_loaded, "mean_run_requests": mean_run}}


def arena_power():
    rows = [json.loads(line) for line in PAIRS.open()]
    out = {}
    for suite in ("suite4_gen2_174_prod_vs_fixed", "suite2_combo171_prod_vs_fixed"):
        pairs = {}
        for r in rows:
            if r["suite"] != suite:
                continue
            a_score = (float(r["outcome_p1"]) * int(r["a_player"]) + 1.0) / 2.0
            pairs.setdefault((r["lane"], r["pair"]), []).append(a_score)
        lane_var, lane_mean, lane_n = {}, {}, {}
        for lane in LANES:
            ms = [sum(v) / len(v) for (ln, _), v in pairs.items() if ln == lane and len(v) == 2]
            if len(ms) >= 2:
                lane_var[lane] = statistics.pvariance(ms)
                lane_mean[lane] = statistics.fmean(ms)
                lane_n[lane] = len(ms)
        # Project to 96 colour-swapped pairs per lane, family-macro over 7 equal families.
        fams = {}
        for lane, v in lane_var.items():
            fams.setdefault(FAMILY[lane], []).append(v / 96.0)
        var_macro = sum(sum(vs) / len(vs) ** 2 for vs in fams.values()) / len(fams) ** 2
        se = math.sqrt(var_macro)
        z = 1.6448536269514722
        # P(lower bound >= 0.48 | true mean m) with LB = mean_hat - z*se
        def power(m):
            thr = 0.48 + z * se
            return 0.5 * math.erfc((thr - m) / (se * math.sqrt(2)))
        m80 = 0.48 + z * se + 0.8416212335729143 * se
        se192 = se / math.sqrt(2.0)
        thr192 = 0.48 + z * se192
        power192 = 0.5 * math.erfc((thr192 - 0.50) / (se192 * math.sqrt(2)))
        out[suite] = {"pairs_per_lane": lane_n, "pair_mean_variance": lane_var, "lane_score": lane_mean,
                      "families": len(fams), "projected_se_macro_96pairs": se,
                      "lb_margin": z * se, "power_at_true_0.50": power(0.50), "power_at_true_0.51": power(0.51),
                      "true_score_for_80pct_power": m80,
                      "projected_se_macro_192pairs": se192, "lb_margin_192pairs": z * se192,
                      "power_at_true_0.50_192pairs": power192,
                      "elo_of_margin_0.02": -400 * math.log10(1 / 0.48 - 1)}
    return out


def c04_block0():
    d = json.loads(C04.read_text())
    s = d["serial_gpu_8ms_server"]["lanes"]
    res = {}
    for lane in LANES:
        x = s[lane]
        res[lane] = {"queries": x["queries"], "over8": x["over8_count"], "block0_overruns": x["block0_overruns"],
                     "search_p95_ms": x["search_wall_ms"]["p95_ms"], "search_max_ms": x["search_wall_ms"]["max_ms"]}
    a = d["serial_gpu_8ms_arena170"]["lanes"]
    arena = {lane: {"block0_overruns_a": a[lane]["block0_overruns_a"], "block0_overruns_b": a[lane]["block0_overruns_b"]}
             for lane in LANES}
    return {"serial": res, "arena": arena}


def latency_gaps():
    d = json.loads(LAT.read_text())
    out = {}
    for scope in ("search", "request"):
        rows = []
        for lane in LANES:
            raw = d["lanes"][lane][scope]["raw"]
            for s, r, e in zip(raw["search_ms"], raw["request_ms"], raw["e2e_ms"]):
                rows.append((s, r, e))
        gaps_sr = sorted(r - s for s, r, e in rows)
        gaps_re = sorted(e - r for s, r, e in rows)
        q = lambda xs, p: xs[min(len(xs) - 1, int(math.ceil(p * len(xs))) - 1)]
        out[scope] = {"n": len(rows),
                      "request_minus_search_ms": {"p50": q(gaps_sr, 0.5), "p95": q(gaps_sr, 0.95), "max": gaps_sr[-1]},
                      "rtt_minus_request_ms": {"p50": q(gaps_re, 0.5), "p95": q(gaps_re, 0.95), "max": gaps_re[-1]}}
    return out


def main():
    n, at_prev, at_n = n_zero_failure()
    res = {
        "schema": "quartz_v12conv_r03_numbers/1",
        "two_block": {"alpha_per_block": 0.05, "k_blocks": {k: k_block(0.05, k) for k in range(1, 6)}},
        "omission_example": {"p_true": 0.08, "p_timeout_dropped": 0.04, "p_observed": omission(0.08, 0.04)},
        "zero_failure_rule": {"lanes": 9, "n_min": n, "value_at_n_minus_1": at_prev, "value_at_n": at_n},
        "markov_modulated": markov_modulated(),
        "c04_quiet_run_1": c04_block0(),
        "latency_quiet_run_1_gaps": latency_gaps(),
        "arena_power_projection": arena_power(),
    }
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"n_min": n, "p_zero_dep": res["markov_modulated"]["p_zero_in_window"],
                      "power": {k: (v["projected_se_macro_96pairs"], v["power_at_true_0.50"]) for k, v in res["arena_power_projection"].items()},
                      "gaps": res["latency_quiet_run_1_gaps"]}, indent=1))


if __name__ == "__main__":
    main()
