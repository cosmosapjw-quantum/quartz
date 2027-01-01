#!/usr/bin/env python3
"""Independent checks of the Origin162 theory-stage numbers (recomputed from the raw probe files, not from the
producers' summaries). usage: check_R162.py STAGE  -> RUN/pending_stage_drafts/STAGE_CHECK.json"""

import json
import re
import statistics as st
import sys

import numpy as np

import common162 as C
import engine162 as E

P = C.RUN / "probe162"
FLAT7 = (
    "go13_cn",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "gomoku15_caro",
    "rapfi15",
)


def perf_shares(path):
    shares = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\s+([0-9.]+)%\s+\[\.\]\s+(.*\S)", line)
        if m:
            shares[m.group(2)[:80]] = float(m.group(1))
    return shares


def macro(per_lane):
    fam = {}
    for lane, value in per_lane.items():
        fam.setdefault(E.family(lane), []).append(value)
    return float(np.mean([np.mean(v) for v in fam.values()]))


def boot_macro(diffs, reps=2000, seed=162):
    rng = np.random.default_rng(seed)
    lanes = sorted(diffs)
    point = macro({k: float(np.mean(diffs[k])) for k in lanes})
    draws = []
    for _ in range(reps):
        draws.append(
            macro(
                {
                    k: float(np.mean(rng.choice(diffs[k], size=len(diffs[k]))))
                    for k in lanes
                }
            )
        )
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [point, float(lo), float(hi)]


def r01():
    entry = C.read(P / "ENTRY162.json")
    out, problems = {}, []
    loads = [r["load"] for lane in entry["lanes"].values() for r in lane["records"]]
    shares = {
        lane: st.median(r["init"] / v["budget_ns"] for r in v["records"])
        for lane, v in entry["lanes"].items()
    }
    out["queries"] = len(loads)
    out["model_load_nonzero"] = sum(x != 0 for x in loads)
    out["entry_share_range"] = [min(shares.values()), max(shares.values())]
    out["entry_share_go5_cn"] = shares["go5_cn"]
    for lane, v in entry["lanes"].items():
        if abs(v["init_over_budget_median"] - shares[lane]) > 1e-12:
            problems.append(("entry share", lane))
    perf = {}
    for copies in (1, 8):
        d = C.read(P / "entryperf" / f"c{copies}.json")
        perf[copies] = dict(
            init_median_ns=st.median(r["init_median_ns"] for r in d["results"]),
            copies=len(d["results"]),
            queries=d["queries"],
            shares={
                k: v
                for k, v in perf_shares(P / "entryperf" / f"c{copies}.perf.txt").items()
                if v >= 4.0
            },
        )
        if abs(perf[copies]["init_median_ns"] - d["init_median_over_copies_ns"]) > 1e-9:
            problems.append(("entry median", copies))
    out["perf"] = perf
    out["ratio_8_over_1"] = perf[8]["init_median_ns"] / perf[1]["init_median_ns"]
    ok = out["model_load_nonzero"] == 0 and out["queries"] == 23 * 32 and not problems
    return out, problems, ok


def r02():
    d = C.read(P / "R02_PILOT162.json")
    rules, budgets = d["rules"], d["budgets"]
    out, problems = {"roots_per_lane": d["roots"], "lanes": len(d["lanes"])}, []
    for n in budgets:
        for rule in rules:
            out[f"{rule}_N{n}_macro"] = macro(
                {
                    k: float(np.mean(v["raw"][f"{rule}_N{n}"]))
                    for k, v in d["lanes"].items()
                }
            )
            for k, v in d["lanes"].items():
                if (
                    abs(
                        float(np.mean(v["raw"][f"{rule}_N{n}"]))
                        - v["summary"][f"{rule}_N{n}"]
                    )
                    > 1e-12
                ):
                    problems.append((k, rule, n))
        for rule in rules[1:]:
            diffs = {
                k: np.asarray(v["raw"][f"{rule}_N{n}"])
                - np.asarray(v["raw"][f"last_N{n}"])
                for k, v in d["lanes"].items()
            }
            out[f"{rule}_minus_last_N{n}"] = boot_macro(diffs)
            fam = {}
            for k, x in diffs.items():
                fam.setdefault(E.family(k), []).append(float(np.mean(x)))
            out[f"{rule}_minus_last_N{n}_family"] = {
                f: float(np.mean(x)) for f, x in sorted(fam.items())
            }
        diffs = {
            k: np.asarray(v["raw"][f"hybrid_N{n}"])
            - np.asarray(v["raw"][f"prior_N{n}"])
            for k, v in d["lanes"].items()
        }
        out[f"hybrid_minus_prior_N{n}"] = boot_macro(diffs)
        tied = [
            (t, m)
            for v in d["lanes"].values()
            for t, m in zip(v["raw"][f"tied_N{n}"], v["raw"][f"top_N{n}"])
            if t > 1
        ]
        out[f"tied_N{n}"] = len(tied)
        out[f"tied_at_one_visit_N{n}"] = sum(m <= 1 for _, m in tied)
        out[f"override_N{n}"] = sum(
            int(np.sum(v["raw"][f"override_N{n}"])) for v in d["lanes"].values()
        )
        # where the tie is at n* >= 2, does the lowest-prior tied edge have the larger Q? (mechanism check, via regret)
        multi = {
            k: [
                (a, b)
                for a, b, t, m in zip(
                    v["raw"][f"last_N{n}"],
                    v["raw"][f"prior_N{n}"],
                    v["raw"][f"tied_N{n}"],
                    v["raw"][f"top_N{n}"],
                )
                if t > 1 and m >= 2
            ]
            for k, v in d["lanes"].items()
        }
        pairs = [p for x in multi.values() for p in x]
        out[f"multi_visit_ties_N{n}"] = dict(
            count=len(pairs),
            last_better=sum(a < b for a, b in pairs),
            prior_better=sum(b < a for a, b in pairs),
            mean_last=float(np.mean([a for a, _ in pairs])),
            mean_prior=float(np.mean([b for _, b in pairs])),
        )
        # decomposition by tie type: macro over lanes having such ties (lane mean over those roots)
        for kind, test in (
            ("one_visit", lambda t, m: t > 1 and m <= 1),
            ("multi_visit", lambda t, m: t > 1 and m >= 2),
        ):
            for a, b in (("prior", "last"), ("q", "last"), ("q", "prior")):
                per, pooled = {}, []
                for k, v in d["lanes"].items():
                    x = [
                        ra - rb
                        for ra, rb, t, m in zip(
                            v["raw"][f"{a}_N{n}"],
                            v["raw"][f"{b}_N{n}"],
                            v["raw"][f"tied_N{n}"],
                            v["raw"][f"top_N{n}"],
                        )
                        if test(t, m)
                    ]
                    if x:
                        per[k] = float(np.mean(x))
                        pooled += x
                out[f"{kind}_{a}_minus_{b}_N{n}"] = dict(
                    lanes=len(per),
                    macro=macro(per) if per else None,
                    roots=len(pooled),
                    pooled_mean=float(np.mean(pooled)),
                    a_better=int(sum(x < 0 for x in pooled)),
                    b_better=int(sum(x > 0 for x in pooled)),
                )
            same = [
                ra == rb
                for v in d["lanes"].values()
                for ra, rb, t, m in zip(
                    v["raw"][f"last_N{n}"],
                    v["raw"][f"q_N{n}"],
                    v["raw"][f"tied_N{n}"],
                    v["raw"][f"top_N{n}"],
                )
                if test(t, m)
            ]
            out[f"{kind}_last_equals_q_regret_N{n}"] = [int(sum(same)), len(same)]
    out["positions"] = sum(
        len(v["raw"][f"last_N{budgets[0]}"]) for v in d["lanes"].values()
    )
    out["pmax_median_by_parity_all_lanes"] = {
        k: [
            float(
                np.median(
                    [x for x, q in zip(v["raw"]["pmax"], v["raw"]["parity"]) if q == p]
                )
            )
            for p in (0, 1)
        ]
        for k, v in sorted(d["lanes"].items())
    }
    flat = {}
    for lane in FLAT7:
        raw = d["lanes"][lane]["raw"]
        by = {
            p: [x for x, q in zip(raw["pmax"], raw["parity"]) if q == p] for p in (0, 1)
        }
        flat[lane] = {
            f"parity{p}": dict(
                n=len(v),
                median_pmax=float(np.median(v)),
                max_pmax=float(np.max(v)),
                min_pmax=float(np.min(v)),
            )
            for p, v in by.items()
        }
    out["flat7_pmax_by_parity"] = flat
    return out, problems, not problems


def r03():
    out, problems = {}, []
    buckets = lambda m: 256.0 * (1.0 - (1.0 - 1.0 / 256.0) ** m)
    out["touched_buckets"] = {m: buckets(m) for m in (2, 33, 129, 513, 2049)}
    out["untouched_fraction"] = {
        m: 1.0 - buckets(m) / 256.0 for m in (2, 33, 129, 513, 2049)
    }
    per = {}
    for tag in ("c1", "c8", "c1_dwarf"):
        d = C.read(P / "entryperf" / f"{tag}.json")
        r0 = d["results"][0]
        q = r0["life"]["cpu_ns"] / d["queries"]
        sh = perf_shares(P / "entryperf" / f"{tag}.perf.txt")
        get = lambda key: sum(v for k, v in sh.items() if key in k)
        per[tag] = dict(
            per_query_cpu_ns=q,
            entry_median_ns=st.median(r["init_median_ns"] for r in d["results"]),
            memset_pct=get("memset"),
            malloc_pct=get("_int_malloc"),
            size_pct=get("TranspositionTable"),
            drop_pct=get("drop_glue::<lock_api::rwlock::RwLock"),
            bind_pct=get("BoundModel156"),
            memset_ns=get("memset") / 100 * q,
            size_drop_ns=(
                get("TranspositionTable") + get("drop_glue::<lock_api::rwlock::RwLock")
            )
            / 100
            * q,
        )
    out["profiles"] = per
    ok = (
        abs(out["touched_buckets"][33] - 31.0) < 0.1
        and abs(out["touched_buckets"][129] - 101.5) < 0.2
    )
    return out, problems, ok


CHECKS = {"R01": r01, "R02": r02, "R03": r03}


def main(stage):
    out, problems, ok = CHECKS[stage]()
    value = dict(stage=stage, checks=out, problems=problems, **{"pass": bool(ok)})
    C.write(C.RUN / "pending_stage_drafts" / f"{stage}_CHECK.json", value)
    print(f"{stage}_CHECK", json.dumps(dict(passed=ok, problems=problems))[:400])
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main(sys.argv[1])
