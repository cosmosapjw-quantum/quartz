#!/usr/bin/env python3
"""R07 pilot: static reserve, empirical (online) quantile and load-conditioned bound on the v1.1.0
latency110 raw records, with a future-leak detector. Standard library only.

Usage: r07_pilot.py OUT.json R06_counterexamples.json
Counterfactual used throughout (stated, not tested here): changing the request-scope reserve from
0.6 ms to r shifts the request wall by -(r - 0.6) ms, i.e. only search time changes.
"""
import json
import math
import random
import sys
from pathlib import Path

EV = Path.home() / "quantum/research/quartz_v110_release_20261215_run/evidence"
RUNS = {  # label: (file, binary, load note from the v1.1.0 release evidence names and traces)
    "c5cd_run1": (EV / "latency110_5cd79994_run1.json", "5cd79994", "load ~17 (c04_parity_5cd79994_load17)"),
    "c5cd_run2": (EV / "latency110_5cd79994_run2.json", "5cd79994", "load ~17"),
    "c5cd_run3": (EV / "latency110_5cd79994_run3.json", "5cd79994", "load ~17"),
    "e02c_final": (EV / "latency110_final_e02c7736.json", "e02c7736", "load ~30 (latency110_e02c7736_load30)"),
    "e02c_quiet1": (EV / "quiet_rerun_1/latency110.json", "e02c7736", "load 13.2-21.6 (load_trace)"),
}
LANES = ["tictactoe", "othello6", "othello8", "gravity_connect4", "hex5", "chess", "gomoku7", "gomoku15_omok", "go9_cn"]
B = 8.0
R0 = 0.6


def load():
    data = {}
    for label, (path, binary, note) in RUNS.items():
        d = json.loads(path.read_text())
        data[label] = {"binary": binary, "load_note": note,
                       "lanes": {ln: {sc: d["lanes"][ln][sc]["raw"] for sc in ("search", "request")} for ln in LANES}}
    return data


def worst(rates):
    return max(rates.values())


def exceed_rates(run, scope, key, shift=0.0):
    out = {}
    for ln in LANES:
        xs = run["lanes"][ln][scope][key]
        out[ln] = sum(x - shift > B for x in xs) / len(xs)
    return out


def needed_static(run, scope, key, target=0.05, step=0.01):
    r = 0.0
    while worst(exceed_rates(run, scope, key, shift=r)) > target:
        r += step
    return round(r, 2)


def online_quantile_policy(xs, level=0.97, min_n=20, base=R0):
    """Reserve for request k from requests j < k only (same lane, same run)."""
    res, hist = [], []
    for x in xs:
        need = x - (B - base)
        if len(hist) >= min_n:
            srt = sorted(hist)
            q = srt[min(len(srt) - 1, int(math.ceil(level * len(srt))) - 1)]
            r = max(base, base + q)
        else:
            r = base
        res.append(r)
        hist.append(need)
    return res


def leak_detector(policy, xs, trials=40, seed=2026121540):
    """A policy is causal if its reserve for request k is fixed before request k runs: replacing the
    outcomes of requests k, k+1, ... (request k's own latency included) must not change any decision
    up to and including k."""
    rng = random.Random(seed)
    base = policy(xs)
    for _ in range(trials):
        k = rng.randrange(1, len(xs) - 1)
        alt_tail = [x + rng.uniform(-2.0, 2.0) for x in xs[k:]]
        alt = policy(xs[:k] + alt_tail)
        if any(abs(a - b) > 1e-12 for a, b in zip(base[: k + 1], alt[: k + 1])):
            return "leaks future"
    return "causal"


def oracle_policy(xs):
    return [max(R0, R0 + (x - (B - R0))) for x in xs]  # uses request k's own latency: forbidden


def evaluate_policy(run, policy, key="request_ms"):
    per_lane = {}
    lost = []
    for ln in LANES:
        xs = run["lanes"][ln]["request"][key]
        rs = policy(xs)
        exc = sum((x - (r - R0)) > B for x, r in zip(xs, rs)) / len(xs)
        per_lane[ln] = exc
        lost += [r - R0 for r in rs]
    return {"worst_lane_exceedance": worst(per_lane), "per_lane": per_lane,
            "mean_search_lost_ms": sum(lost) / len(lost)}


def main():
    data = load()
    out = {"schema": "quartz_v12conv_pilot/1", "counterfactual": __doc__.split("Counterfactual used throughout")[1].strip(),
           "runs": {k: {"binary": v["binary"], "load_note": v["load_note"],
                        "requests": {sc: sum(len(v["lanes"][ln][sc]["search_ms"]) for ln in LANES) for sc in ("search", "request")}}
                    for k, v in data.items()},
           "controller_mix_note": "latency110.py alternates quartz_prod (even plies) and fixed (odd plies); the raw arrays do not record which, so every rate below mixes both controllers"}
    # P8: request scope
    p8 = {}
    static_in_sample = {}
    for label, run in data.items():
        base = {"request_wall": worst(exceed_rates(run, "request", "request_ms")),
                "client_rtt": worst(exceed_rates(run, "request", "e2e_ms"))}
        static_in_sample[label] = {"request_wall": needed_static(run, "request", "request_ms"),
                                   "client_rtt": needed_static(run, "request", "e2e_ms")}
        p8[label] = {"v110_static_0.6": base,
                     "in_sample_static_extra_ms_for_worst_lane_0.05": static_in_sample[label],
                     "online_lane_q97": evaluate_policy(run, online_quantile_policy),
                     "online_lane_q97_on_client_rtt": evaluate_policy(run, online_quantile_policy, key="e2e_ms"),
                     "oracle_control": evaluate_policy(run, oracle_policy)}
    # cross-run static: calibrate on one run (in-sample), apply to the others
    cross = {}
    for a in data:
        ra = static_in_sample[a]["client_rtt"]
        cross[a] = {b: {"client_rtt_worst_lane_exceedance": worst(exceed_rates(data[b], "request", "e2e_ms", shift=ra)),
                        "extra_reserve_ms": ra} for b in data if b != a}
    # P_compat: search scope
    pc = {}
    for label, run in data.items():
        pc[label] = {"search_exceedance_worst_lane": worst(exceed_rates(run, "search", "search_ms")),
                     "search_exceedance_per_lane": exceed_rates(run, "search", "search_ms"),
                     "in_sample_extra_pad_ms_for_worst_lane_0.05": needed_static(run, "search", "search_ms"),
                     "request_minus_search_p95_ms": sorted(w - s for ln in LANES for s, w in zip(run["lanes"][ln]["search"]["search_ms"], run["lanes"][ln]["search"]["request_ms"]))[int(0.95 * sum(len(run["lanes"][ln]["search"]["search_ms"]) for ln in LANES)) - 1]}
    leaks = {"online_lane_q97": leak_detector(online_quantile_policy, data["e02c_quiet1"]["lanes"]["go9_cn"]["request"]["request_ms"]),
             "oracle_control": leak_detector(oracle_policy, data["e02c_quiet1"]["lanes"]["go9_cn"]["request"]["request_ms"])}
    assert leaks["oracle_control"] == "leaks future", "the leak detector must flag the oracle control"
    overhead = {}
    for label, run in data.items():
        overhead[label] = {}
        for ln in LANES:
            vals = []
            for sc in ("search", "request"):
                r = run["lanes"][ln][sc]
                diffs = sorted(w - s for s, w in zip(r["search_ms"], r["request_ms"]))
                vals.append(diffs[len(diffs) // 2])
            overhead[label][ln] = {"median_request_minus_search_ms_search_scope": vals[0],
                                   "median_request_minus_search_ms_request_scope": vals[1]}
    out["non_search_overhead_by_run"] = overhead
    r06 = json.loads(Path(sys.argv[2]).read_text())["checks"]["R06-02_pad_vs_ledger"]
    out.update({
        "P8_request_scope": p8,
        "P8_cross_run_static": cross,
        "P_compat_search_scope": pc,
        "leak_detector": leaks,
        "generated_counterexamples_R06_pad_vs_ledger": {"setup": r06["setup"], "result": r06["result"]},
        "identifiability": {
            "per_block_survival": "not identifiable: the records hold one number per request (search, request and client times); block costs, stalls, GPU waits and the controller of each request are absent",
            "first_stage": "not identifiable from latency110 (block0 counts only); C04 parity has per-lane counts only",
            "pre_vs_post_search": "not identifiable: request - search mixes parse/position time and post-search time"},
        "C05_collection_fields": [
            "pair_id, lane, opening, ply, colour, seed, controller_mode, ab_order, scope, reserve",
            "binary, checkpoint, observer and input digests",
            "server offsets ns: line read, parse end, position built, search start, stage-0 GPU sent/received per call, block 0 end, each block start/end with wall and thread CPU time, simulations, block type, predicted cost or survival and the decision taken, search end, response built, write end",
            "client: write start, response line received, parse end (client_rtt and client_e2e separately)",
            "GPU worker timings per call (Q170_TRACE_LATENCY), batch tier, cache hits and misses",
            "load 1/5/15 at request start and end, run block id, warm or cold server",
            "errors, timeouts and deadline flags as rows, never dropped",
            "instrumentation on/off flag and its measured cost"],
    })
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    brief = {k: {"v110": v["v110_static_0.6"], "static_in_sample": v["in_sample_static_extra_ms_for_worst_lane_0.05"],
                 "online_q97": (round(v["online_lane_q97"]["worst_lane_exceedance"], 3), round(v["online_lane_q97"]["mean_search_lost_ms"], 3)),
                 "online_q97_rtt": (round(v["online_lane_q97_on_client_rtt"]["worst_lane_exceedance"], 3), round(v["online_lane_q97_on_client_rtt"]["mean_search_lost_ms"], 3))}
             for k, v in p8.items()}
    print(json.dumps({"P8": brief, "cross": {a: {b: round(x["client_rtt_worst_lane_exceedance"], 3) for b, x in v.items()} for a, v in cross.items()},
                      "P_compat": {k: (round(v["search_exceedance_worst_lane"], 3), v["in_sample_extra_pad_ms_for_worst_lane_0.05"]) for k, v in pc.items()},
                      "leaks": leaks}, indent=1))


if __name__ == "__main__":
    main()
