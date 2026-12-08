#!/usr/bin/env python3
"""Origin165 analysis (C05 timing/regime, C06 repair & 5-rule evaluation, C09 low-load games).

Estimator: per lane -> averaged within family -> six families equal.
Bootstrap: B = 2,000 game/opening-cluster replicates seeded by SHA-256("origin165:" + tag).
Usage: analysis165.py timing|regime|repair_and_rules|games
"""
import gzip
import hashlib
import json
import math
import sys

import numpy as np

import engine165 as E

B = 2000
FAM = E.family
RULES = ("last", "prior", "q", "hybrid", "eb")
SEEDS = (1595101, 1595103, 1595107)
SMALL11 = tuple(l for l in E.lanes() if l not in E.LARGE12)


class Boot:
    def __init__(self, clusters, tag, replicates=B):
        clusters = np.asarray(clusters)
        ids, cl = np.unique(clusters, return_inverse=True)
        n_cl = len(ids)
        rng = np.random.default_rng(
            int.from_bytes(hashlib.sha256(("origin165:" + tag).encode()).digest()[:8], "little")
        )
        draws = rng.integers(0, n_cl, size=(replicates, n_cl))
        weights = np.zeros((replicates, n_cl), dtype=np.float64)
        for b in range(replicates):
            weights[b] = np.bincount(draws[b], minlength=n_cl)
        self.cl = cl
        self.n_cl = n_cl
        self.w = weights
        self.cl_counts = np.bincount(cl, minlength=n_cl).astype(np.float64)
        self.denom = weights @ self.cl_counts

    def __call__(self, values):
        values = np.asarray(values, dtype=np.float64)
        cl_sums = np.bincount(self.cl, weights=values, minlength=self.n_cl)
        return float(values.mean()), (self.w @ cl_sums) / self.denom


def macro(items):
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
    m = macro(items)
    return dict(
        ratio=math.exp(m["value"]),
        ci95=[math.exp(m["ci95"][0]), math.exp(m["ci95"][1])],
        lower95_one_sided=math.exp(m["lower95_one_sided"]),
        families={f: math.exp(v) for f, v in m["families"].items()},
        lanes_used=m["lanes_used"],
    )


def wilson_95_upper(points, n, z=1.959963984540054):
    if n <= 0:
        return 1.0
    p = max(0.0, min(1.0, points / n))
    den = 1.0 + z * z / n
    return float((p + z * z / (2.0 * n) + z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den)


def timing():
    arms = ("b164_V2", "b165_V2", "b165_reuse", "b165_V5", "b165_V5eb", "b165_V5eb_rb0")
    vi_v2_arms = ("b165_V2", "b165_reuse")
    ratios, out = {}, {}
    total_v2_mism = 0
    total_v5eb_mism = 0
    for lane in E.lanes():
        meta = E.read(E.RUN / "timing165" / f"{lane}.json")
        a = np.load(E.RUN / "timing165" / f"{lane}.npz")
        boot = Boot(meta["games"], "timing:" + lane)
        proc = {arm: a[f"process__{arm}"].min(axis=2).astype(float) for arm in arms}
        stop = {arm: a[f"stop__{arm}"].min(axis=2).astype(float) for arm in arms}
        init = {arm: np.median(a[f"init__{arm}"], axis=2).astype(float) for arm in arms}
        mism_v2 = sum(int((a[f"chosen__{arm}"] != a["chosen__b164_V2"]).sum()) for arm in vi_v2_arms)
        mism_v5eb = int((a["chosen__b165_V5eb_rb0"] != a["chosen__b165_V5eb"]).sum())
        total_v2_mism += mism_v2
        total_v5eb_mism += mism_v5eb
        lane_rec = dict(
            decisions_identical_value_identical=bool(mism_v2 == 0 and mism_v5eb == 0),
            decision_mismatches_v2=mism_v2,
            decision_mismatches_v5eb_rb0=mism_v5eb,
            load_mean=float(a["load"].mean()),
        )
        pairs = (
            ("control_process", "b164_V2", "b165_V2", proc),
            ("reuse_process", "b165_V2", "b165_reuse", proc),
            ("reuse_vs_b164_process", "b164_V2", "b165_reuse", proc),
            ("v5_process", "b164_V2", "b165_V5", proc),
            ("v5eb_process", "b164_V2", "b165_V5eb", proc),
            ("v5eb_vs_b165_process", "b165_V2", "b165_V5eb", proc),
            ("v5eb_rb0_process", "b164_V2", "b165_V5eb_rb0", proc),
            ("reuse_stop", "b165_V2", "b165_reuse", stop),
            ("v5eb_entry", "b164_V2", "b165_V5eb", init),
        )
        for j, n in enumerate((32, 128)):
            for name, num, den, src in pairs:
                lr = np.log(np.maximum(src[num][:, j], 1.0) / np.maximum(src[den][:, j], 1.0))
                ratios.setdefault((name, n), {})[lane] = boot(lr)
                if name in ("reuse_process", "reuse_vs_b164_process", "v5_process", "v5eb_process", "v5eb_vs_b165_process", "v5eb_rb0_process"):
                    lane_rec[f"ratio_{name}_N{n}"] = float(math.exp(float(lr.mean())))
        out[lane] = lane_rec

    def subset_geomean(lane_subset, key):
        return float(math.exp(float(np.mean([math.log(out[l][key]) for l in lane_subset]))))

    subsets = {}
    for arm_key in ("reuse_process", "reuse_vs_b164_process", "v5_process", "v5eb_process", "v5eb_vs_b165_process", "v5eb_rb0_process"):
        subsets[arm_key] = {}
        for n in (32, 128):
            k = f"ratio_{arm_key}_N{n}"
            min_lane = min(E.lanes(), key=lambda l: out[l][k])
            subsets[arm_key][f"N{n}"] = dict(
                large12_geomean=subset_geomean(E.LARGE12, k),
                small11_geomean=subset_geomean(SMALL11, k),
                all23_geomean=subset_geomean(E.lanes(), k),
                min_lane=min_lane,
                min_lane_ratio=out[min_lane][k],
                lanes_below_0_95=[l for l in E.lanes() if out[l][k] < 0.95],
                large12_lanes_below_1_00=[l for l in E.LARGE12 if out[l][k] < 1.00],
            )
    total_mismatches = total_v2_mism + total_v5eb_mism
    value = dict(
        schema="origin165_timing_analysis/v1",
        total_value_identical_mismatches=total_mismatches,
        v2_mismatches=total_v2_mism,
        v5eb_rb0_mismatches=total_v5eb_mism,
        ratios={f"{k}_N{n}": ratio_macro(v) for (k, n), v in ratios.items()},
        subsets=subsets,
        per_lane=out,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "timing165" / "TIMING165.json", value)
    print("TIMING165_ANALYSIS", json.dumps(dict(
        mismatches=total_mismatches,
        reuse_N32=round(value["ratios"]["reuse_process_N32"]["ratio"], 4),
        reuse_N128=round(value["ratios"]["reuse_process_N128"]["ratio"], 4),
        v5eb_N32=round(value["ratios"]["v5eb_process_N32"]["ratio"], 4),
        v5eb_N128=round(value["ratios"]["v5eb_process_N128"]["ratio"], 4),
        v5eb_large12_N128=round(subsets["v5eb_process"]["N128"]["large12_geomean"], 4),
        v5eb_min_N128=(subsets["v5eb_process"]["N128"]["min_lane"], round(subsets["v5eb_process"]["N128"]["min_lane_ratio"], 4)),
    )))


def regime():
    q_cnt = {"V2": 0, "V5_eb": 0}
    o15 = {"V2": 0, "V5_eb": 0}
    o30 = {"V2": 0, "V5_eb": 0}
    per_lane = {}
    for lane in E.lanes():
        d = E.read(E.RUN / "regime165" / f"{lane}.json")
        lo15 = {"V2": 0, "V5_eb": 0}
        lo30 = {"V2": 0, "V5_eb": 0}
        for m in d["models"].values():
            for arm in ("V2", "V5_eb"):
                for r in m["records"][arm]:
                    q_cnt[arm] += 1
                    c15 = int(r["cpu_ns"] > 1.5 * r["budget_ns"])
                    c30 = int(r["cpu_ns"] > 3.0 * r["budget_ns"])
                    o15[arm] += c15
                    o30[arm] += c30
                    lo15[arm] += c15
                    lo30[arm] += c30
        per_lane[lane] = dict(over_1_5=lo15, over_3=lo30)
    g4_pass = bool(q_cnt["V2"] == 8832 and q_cnt["V5_eb"] == 8832 and o15["V5_eb"] <= o15["V2"] and o30["V5_eb"] == 0)
    out = dict(
        schema="origin165_regime_analysis/v1",
        queries=q_cnt,
        over_1_5=o15,
        over_3=o30,
        g4_pass=g4_pass,
        per_lane=per_lane,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "regime165" / "REGIME165.json", out)
    print("REGIME165_ANALYSIS", json.dumps(dict(queries=q_cnt, over_1_5=o15, over_3=o30, g4_pass=g4_pass)))


def main():
    cmd = sys.argv[1]
    if cmd == "timing":
        timing()
    elif cmd == "regime":
        regime()
    else:
        raise ValueError(cmd)


if __name__ == "__main__":
    main()
