#!/usr/bin/env python3
"""Origin161 analysis (C05-C09): bundle timing and width cost, regime panel, frontier v2, games.

Estimator: per lane, seeds averaged per root; lanes within family; six families equal.
Uncertainty: 2,000 bootstrap replicates resampling game clusters within each lane, seeded by SHA-256 of
("origin161:" + tag + lane), so results do not depend on PYTHONHASHSEED.
usage: analysis161.py timing|regime|frontier|games
"""

import hashlib
import json
import math
import sys

import numpy as np

import engine161 as E

B = 2000
DELTA = 0.010
ALPHA = 0.05
SEEDS = (1595101, 1595103, 1595107)
FAM = E.family


class Boot:
    """Game-cluster bootstrap weights for one lane and one root set."""

    def __init__(self, games, tag):
        games = np.asarray(games)
        ids, cluster = np.unique(games, return_inverse=True)
        rng = np.random.default_rng(
            int.from_bytes(
                hashlib.sha256(("origin161:" + tag).encode()).digest()[:8], "little"
            )
        )
        draws = rng.integers(0, len(ids), size=(B, len(ids)))
        weights = np.zeros((B, len(ids)))
        for b in range(B):
            np.add.at(weights[b], draws[b], 1.0)
        self.w = weights[:, cluster]

    def __call__(self, values):
        values = np.asarray(values, float)
        return float(values.mean()), (self.w * values[None, :]).sum(1) / self.w.sum(1)


def macro(items):
    """items: {lane: (point, boot[B])} -> family-macro value with 95% interval and one-sided upper bound."""
    fam = {}
    for lane, out in items.items():
        fam.setdefault(FAM(lane), []).append(out)
    fp = {f: float(np.mean([o[0] for o in v])) for f, v in fam.items()}
    fb = {f: np.mean([o[1] for o in v], axis=0) for f, v in fam.items()}
    boot = np.mean(list(fb.values()), axis=0)
    return dict(
        value=float(np.mean(list(fp.values()))),
        ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        upper95_one_sided=float(np.percentile(boot, 95)),
        lower95_one_sided=float(np.percentile(boot, 5)),
        families=fp,
        lanes_used=sum(len(v) for v in fam.values()),
    )


def ratio_macro(items):
    """items: {lane: (mean log ratio, boot)} -> exp of the family-macro mean log ratio with interval."""
    m = macro(items)
    return dict(
        ratio=math.exp(m["value"]),
        ci95=[math.exp(m["ci95"][0]), math.exp(m["ci95"][1])],
        families={f: math.exp(v) for f, v in m["families"].items()},
        lanes_used=m["lanes_used"],
    )


# ----------------------------------------------------------------------------- C05 timing
def timing():
    out, ratios, control, init, faults, widths = {}, {}, {}, {}, {}, {}
    for lane in E.lanes():
        meta = E.read(E.RUN / "timing161" / f"{lane}.json")
        a = np.load(E.RUN / "timing161" / f"{lane}.npz")
        boot = Boot(meta["games"], "timing:" + lane)
        cpu = {
            arm: a[f"bundle__cpu__{arm}"].min(axis=2).astype(float)
            for arm in meta["bundle_arms"]
        }
        ini = {
            arm: np.median(a[f"bundle__init__{arm}"], axis=2).astype(float)
            for arm in meta["bundle_arms"]
        }
        flt = {
            arm: np.median(a[f"bundle__faults__{arm}"], axis=2).astype(float)
            for arm in meta["bundle_arms"]
        }
        same = all(
            (a[f"bundle__chosen__{arm}"] == a["bundle__chosen__b160_V"]).all()
            for arm in meta["bundle_arms"]
        )
        for j, n in enumerate((32, 128)):
            ratios.setdefault(n, {})[lane] = boot(
                np.log(cpu["b160_V"][:, j] / cpu["b161_V2"][:, j])
            )
            control.setdefault(n, {})[lane] = boot(
                np.log(cpu["b160_V"][:, j] / cpu["b161_V"][:, j])
            )
            init.setdefault(n, {})[lane] = boot(
                np.log(
                    np.maximum(ini["b160_V"][:, j], 1)
                    / np.maximum(ini["b161_V2"][:, j], 1)
                )
            )
            faults.setdefault(n, {})[lane] = {
                arm: float(np.median(flt[arm][:, j])) for arm in flt
            }
        wc = {
            h: a[f"widths__cpu__w{h}"].min(axis=2).astype(float) for h in (32, 64, 128)
        }
        for h in (64, 128):
            for j, n in enumerate((32, 128)):
                widths.setdefault((h, n), {})[lane] = boot(
                    np.log(wc[h][:, j] / wc[32][:, j])
                )
        out[lane] = dict(
            decisions_identical_across_bundle_arms=bool(same),
            ratio_N128=float(
                np.exp(np.mean(np.log(cpu["b160_V"][:, 1] / cpu["b161_V2"][:, 1])))
            ),
            load_mean=float(a["bundle__load"].mean()),
        )
    value = dict(
        schema="origin161_timing_analysis/v1",
        bundle_ratio_V_over_V2={str(n): ratio_macro(v) for n, v in ratios.items()},
        control_ratio_V160_over_V161={
            str(n): ratio_macro(v) for n, v in control.items()
        },
        entry_ratio_V_over_V2={str(n): ratio_macro(v) for n, v in init.items()},
        faults_median={str(n): v for n, v in faults.items()},
        kappa={f"w{h}_N{n}": ratio_macro(v) for (h, n), v in widths.items()},
        per_lane=out,
    )
    E.write(E.RUN / "timing161" / "TIMING161.json", value)
    return value


# ----------------------------------------------------------------------------- C06 regime
def regime():
    """Budget compliance per arm (V_rm and V2 measured here, paired; O160 = the Origin160 C08 measurement of
    the same budgets, roots and seeds on mcts_demo160, kept as a separate earlier-load reference)."""
    pooled, lanes_out, paired = {}, {}, {}
    for lane in E.lanes():
        d = E.read(E.RUN / "regime161" / f"{lane}.json")
        old = E.read(E.RUN160 / "regime160" / f"{lane}.json")
        lanes_out[lane] = {}
        for name, m in d["models"].items():
            arms = dict(m["records"], O160=old["models"][name]["records"])
            a, b = m["records"]["V_rm"], m["records"]["V2"]
            for ra, rb in zip(a, b):
                assert (ra["root"], ra["target"]) == (rb["root"], rb["target"])
                cell = paired.setdefault(
                    f"{name}|N{ra['target']}",
                    dict(n=0, iters_V2_minus_Vrm=[], log_cpu_ratio=[]),
                )
                cell["n"] += 1
                cell["iters_V2_minus_Vrm"].append(rb["iterations"] - ra["iterations"])
                cell["log_cpu_ratio"].append(
                    math.log(max(rb["cpu_ns"], 1) / max(ra["cpu_ns"], 1))
                )
            for arm, recs in arms.items():
                for r in recs:
                    key = (arm, name, r["target"])
                    p = pooled.setdefault(
                        key,
                        dict(
                            n=0,
                            reach=0,
                            init_only=0,
                            over15=0,
                            over3=0,
                            ratios=[],
                            reads=[],
                        ),
                    )
                    ratio = r["cpu_ns"] / r["budget_ns"]
                    p["n"] += 1
                    p["reach"] += r["iterations"] >= r["target"] / 2
                    p["init_only"] += r["iterations"] == 0
                    p["over15"] += ratio > 1.5
                    p["over3"] += ratio > 3.0
                    p["ratios"].append(ratio)
                    p["reads"].append(r["reads"] or 0)
    cells = {}
    for (arm, name, n), p in pooled.items():
        r = np.asarray(p["ratios"])
        cells[f"{arm}|{name}|N{n}"] = dict(
            queries=p["n"],
            reach=p["reach"] / p["n"],
            init_only=p["init_only"],
            over_1_5=p["over15"],
            over_3=p["over3"],
            ratio_max=float(r.max()),
            ratio_q99=float(np.percentile(r, 99)),
            ratio_median=float(np.median(r)),
            reads_median=float(np.median(p["reads"])),
            reads_p99=float(np.percentile(p["reads"], 99)),
        )
    arm_tot = {}
    for arm in ("V_rm", "V2", "O160"):
        sel = [v for k, v in cells.items() if k.startswith(arm + "|")]
        q = sum(v["queries"] for v in sel)
        arm_tot[arm] = dict(
            queries=q,
            init_only=sum(v["init_only"] for v in sel),
            over_1_5=sum(v["over_1_5"] for v in sel),
            over_3=sum(v["over_3"] for v in sel),
            share_over_1_5=sum(v["over_1_5"] for v in sel) / q,
            share_over_3=sum(v["over_3"] for v in sel) / q,
            min_reach=min(v["reach"] for v in sel),
            max_ratio=max(v["ratio_max"] for v in sel),
        )
    pair = {
        k: dict(
            queries=v["n"],
            iters_median=float(np.median(v["iters_V2_minus_Vrm"])),
            iters_mean=float(np.mean(v["iters_V2_minus_Vrm"])),
            cpu_ratio_geomean=float(np.exp(np.mean(v["log_cpu_ratio"]))),
        )
        for k, v in sorted(paired.items())
    }
    v2 = arm_tot["V2"]
    value = dict(
        schema="origin161_regime_analysis/v1",
        cells=cells,
        arms=arm_tot,
        paired_V2_vs_Vrm=pair,
        acceptance=dict(
            init_only=v2["init_only"] == 0,
            reach=v2["min_reach"] >= 0.95,
            over_1_5=v2["share_over_1_5"] <= 0.001,
            over_3=v2["over_3"] == 0,
        ),
    )
    value["pass"] = all(value["acceptance"].values())
    E.write(E.RUN / "regime161" / "REGIME161.json", value)
    return value


# ----------------------------------------------------------------------------- C07 frontier v2
ARMS = dict(
    L=(2, 4, 8, 16, 32, 64, 128),
    LW=(2, 4, 8, 16, 32),
    KS=(2, 4, 8, 16, 32),
    KSW=(2, 4, 8, 16, 32),
)
PREFERENCE = (
    "KSW",
    "KS",
    "LW",
    "L",
)  # tie-break among arms certifying the same width (frozen at C07)


def holm(pvalues):
    """pvalues: {width: p}; returns the set of rejected nulls (certified widths) by Holm's step-down."""
    ranked = sorted(pvalues, key=lambda h: (pvalues[h], -h))
    rejected = []
    for i, h in enumerate(ranked):
        if pvalues[h] <= ALPHA / (len(ranked) - i):
            rejected.append(h)
        else:
            break
    return rejected


def frontier():
    contrasts, gaps, upward, lanes_out, pooled = {}, {}, {}, {}, {}
    slope_items = {}
    for lane in E.lanes():
        meta = E.read(E.RUN / "learning161" / "frontier161" / f"{lane}.json")
        a = np.load(E.RUN / "learning161" / "frontier161" / f"{lane}.npz")
        names = meta["models"]
        bc = Boot(meta["calibration_games"], "frontier:cal:" + lane)
        bt = Boot(meta["test_games"], "frontier:test:" + lane)

        def per_root(split, arm, h, j):
            idx = [names.index(f"{arm}_w{h}_s{s}") for s in SEEDS]
            return a[f"{split}__regret_typed"][idx, j, :].mean(0)

        for j, n in enumerate((32, 128)):
            for arm in ("LW", "KS", "KSW"):
                for h in ARMS[arm]:
                    contrasts.setdefault((arm, h, n), {})[lane] = bt(
                        per_root("test", arm, h, j) - per_root("test", "L", h, j)
                    )
                pooled.setdefault((arm, "2-8", n), {})[lane] = bt(
                    np.mean(
                        [
                            per_root("test", arm, h, j) - per_root("test", "L", h, j)
                            for h in (2, 4, 8)
                        ],
                        axis=0,
                    )
                )
                pooled.setdefault((arm, "4-8", n), {})[lane] = bt(
                    np.mean(
                        [
                            per_root("test", arm, h, j) - per_root("test", "L", h, j)
                            for h in (4, 8)
                        ],
                        axis=0,
                    )
                )
            for arm, ws in ARMS.items():
                for h in ws:
                    if h != 32 or arm != "L":
                        gaps.setdefault((arm, h, n), {})[lane] = bt(
                            per_root("test", arm, h, j) - per_root("test", "L", 32, j)
                        )
            for h in (64, 128):
                upward.setdefault((h, n), {})[lane] = bt(
                    per_root("test", "L", h, j) - per_root("test", "L", 32, j)
                )
        pooled.setdefault(("KSW_minus_LW", "4-8", 32), {})[lane] = bt(
            np.mean(
                [
                    per_root("test", "KSW", h, 0) - per_root("test", "LW", h, 0)
                    for h in (4, 8)
                ],
                axis=0,
            )
        )
        slope_items[lane] = bt(
            (per_root("test", "L", 32, 0) - per_root("test", "L", 32, 1)) / math.log(4)
        )
        # per-lane certification: Holm step-down on calibration roots against L-w32, both budgets (intersection-union)
        cert = {}
        for arm in ARMS:
            pv, valid = {}, {}
            for h in (16, 8, 4, 2):
                ps, ups = [], []
                for j in range(2):
                    _, boot_c = bc(
                        per_root("cal", arm, h, j) - per_root("cal", "L", 32, j)
                    )
                    ps.append((1 + int((boot_c >= DELTA).sum())) / (B + 1))
                    _, boot_t = bt(
                        per_root("test", arm, h, j) - per_root("test", "L", 32, j)
                    )
                    ups.append(float(np.percentile(boot_t, 95)))
                pv[h] = max(ps)
                valid[h] = max(ups) <= DELTA
            rejected = holm(pv)
            chosen = min(rejected) if rejected else 32
            cert[arm] = dict(
                p=pv,
                rejected=sorted(rejected),
                selected=chosen,
                validated=bool(chosen == 32 or valid[chosen]),
                test_upper_ok=valid,
            )
        best = min(
            (
                cert[arm]["selected"] if cert[arm]["validated"] else 32,
                PREFERENCE.index(arm),
                arm,
            )
            for arm in ARMS
        )
        # no validated width below 32 in any arm: the lane keeps the comparator L-w32 (labelled as such)
        lanes_out[lane] = dict(
            certification=cert,
            deploy=dict(arm=best[2] if best[0] < 32 else "L", width=best[0]),
        )
    value = dict(
        schema="origin161_frontier_analysis/v1",
        delta=DELTA,
        alpha=ALPHA,
        preference=list(PREFERENCE),
        contrasts_vs_L_same_width={
            f"{a}_w{h}_N{n}": macro(v) for (a, h, n), v in sorted(contrasts.items())
        },
        pooled={f"{a}_{w}_N{n}": macro(v) for (a, w, n), v in sorted(pooled.items())},
        gaps_vs_L32={
            f"{a}_w{h}_N{n}": macro(v) for (a, h, n), v in sorted(gaps.items())
        },
        upward_vs_L32={f"w{h}_N{n}": macro(v) for (h, n), v in sorted(upward.items())},
        slope_L32_per_ln_N=macro(slope_items),
        per_lane=lanes_out,
        lanes_below_32={
            arm: sum(
                1
                for l in lanes_out.values()
                if l["certification"][arm]["selected"] < 32
                and l["certification"][arm]["validated"]
            )
            for arm in ARMS
        },
        deploy_counts={
            f"{arm}_w{h}": sum(
                1 for l in lanes_out.values() if l["deploy"] == dict(arm=arm, width=h)
            )
            for arm in ARMS
            for h in (2, 4, 8, 16, 32)
        },
    )
    E.write(E.RUN / "learning161" / "frontier161" / "FRONTIER161.json", value)
    return value


# ----------------------------------------------------------------------------- C09 games
def games():
    """Equal-CPU game score per matchup: completed games only, (1 + outcome)/2 per game, clusters = (seed,
    opening) within lane, lanes within family, six families equal (the Origin160 C09 estimator)."""
    import gzip

    by = {}
    for f in sorted((E.RUN / "games161").glob("*.json.gz")):
        with gzip.open(f, "rt") as s:
            v = json.load(s)
        for r in v["records"]:
            by.setdefault(r["matchup"], {}).setdefault(v["lane"], []).append(r)
    result = {}
    for key, lanes_ in sorted(by.items()):
        items, counts, ratio = {}, dict(games=0, completed=0, censored=0, void=0), []
        for lane, recs in sorted(lanes_.items()):
            counts["games"] += len(recs)
            done = [r for r in recs if r["status"] == "completed"]
            counts["completed"] += len(done)
            counts["censored"] += sum(r["status"] == "censored" for r in recs)
            counts["void"] += sum(r["status"] == "void" for r in recs)
            ratio.append(
                sum(r["iterations"]["candidate"] for r in recs)
                / max(1, sum(r["iterations"]["baseline"] for r in recs))
            )
            if done:
                clusters = [f"{r['seed']}:{r['opening']}" for r in done]
                items[lane] = Boot(clusters, f"games:{key}:{lane}")(
                    [(1 + r["candidate_outcome"]) / 2 for r in done]
                )
        m = macro(items)
        result[key] = dict(
            score=m["value"],
            ci95=m["ci95"],
            families=m["families"],
            lanes=sorted(lanes_),
            **counts,
            strength_margin_met=bool(m["ci95"][0] >= 0.45),
            candidate_over_baseline_iterations_median_lane=float(np.median(ratio)),
        )
    E.write(E.RUN / "games161" / "GAMES161.json", result)
    return result


if __name__ == "__main__":
    result = dict(timing=timing, regime=regime, frontier=frontier, games=games)[
        sys.argv[1]
    ]()
    print("ANALYSIS161", sys.argv[1], json.dumps(result)[:3000])
