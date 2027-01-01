#!/usr/bin/env python3
"""Origin163 analysis (C05 timing/regime, C06 repair and post-repair rules, C09 low-load games).

Estimator: per lane -> averaged within family -> six families equal.
Bootstrap: B = 2,000 game/opening-cluster replicates seeded by SHA-256("origin163:" + tag).
Usage: analysis163.py timing|regime|repair_and_rules|games
"""

import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

import engine163 as E

B = 2000
FAM = E.family
RULES = ("last", "prior", "q", "hybrid")
SEEDS = (1595101, 1595103, 1595107)
SMALL11 = tuple(l for l in E.lanes() if l not in E.LARGE12)


class Boot:
    def __init__(self, clusters, tag, replicates=B):
        clusters = np.asarray(clusters)
        ids, cl = np.unique(clusters, return_inverse=True)
        n_cl = len(ids)
        rng = np.random.default_rng(
            int.from_bytes(
                hashlib.sha256(("origin163:" + tag).encode()).digest()[:8], "little"
            )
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
    return float(
        (p + z * z / (2.0 * n) + z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n))
        / den
    )


# ----------------------------------------------------------------------------- C05 timing
def timing():
    arms = (
        "b161_V2",
        "b163_V2",
        "b163_lazy162",
        "b163_lazypref",
        "b163_reuse",
        "b163_V4",
    )
    vi_arms = ("b163_V2", "b163_lazy162", "b163_lazypref", "b163_reuse")
    ratios, out = {}, {}
    total_mismatches = 0
    for lane in E.lanes():
        meta = E.read(E.RUN / "timing163" / f"{lane}.json")
        a = np.load(E.RUN / "timing163" / f"{lane}.npz")
        boot = Boot(meta["games"], "timing:" + lane)
        proc = {arm: a[f"process__{arm}"].min(axis=2).astype(float) for arm in arms}
        stop = {arm: a[f"stop__{arm}"].min(axis=2).astype(float) for arm in arms}
        init = {arm: np.median(a[f"init__{arm}"], axis=2).astype(float) for arm in arms}
        mism = sum(
            int((a[f"chosen__{arm}"] != a["chosen__b161_V2"]).sum()) for arm in vi_arms
        )
        total_mismatches += mism
        lane_rec = dict(
            decisions_identical_value_identical=bool(mism == 0),
            decision_mismatches=mism,
            load_mean=float(a["load"].mean()),
            buckets_median={
                f"{arm}_N{n}": float(np.median(a[f"buckets__{arm}"][:, j]))
                for arm in ("b163_lazy162", "b163_lazypref", "b163_reuse", "b163_V4")
                for j, n in enumerate((32, 128))
            },
            reused_median={
                f"{arm}_N{n}": float(np.median(a[f"reused__{arm}"][1:, j]))
                for arm in ("b163_reuse", "b163_V4")
                for j, n in enumerate((32, 128))
            },
        )
        pairs = (
            ("control_process", "b161_V2", "b163_V2", proc),
            ("lazy162_process", "b163_V2", "b163_lazy162", proc),
            ("lazypref_process", "b163_V2", "b163_lazypref", proc),
            ("reuse_process", "b163_V2", "b163_reuse", proc),
            ("reuse_vs_b161_process", "b161_V2", "b163_reuse", proc),
            ("v4_process", "b161_V2", "b163_V4", proc),
            ("v4_vs_b163_process", "b163_V2", "b163_V4", proc),
            ("reuse_stop", "b163_V2", "b163_reuse", stop),
            ("reuse_entry", "b163_V2", "b163_reuse", init),
            ("lazy162_entry", "b163_V2", "b163_lazy162", init),
        )
        for j, n in enumerate((32, 128)):
            for name, num, den, src in pairs:
                lr = np.log(
                    np.maximum(src[num][:, j], 1.0) / np.maximum(src[den][:, j], 1.0)
                )
                ratios.setdefault((name, n), {})[lane] = boot(lr)
                if name in (
                    "lazy162_process",
                    "lazypref_process",
                    "reuse_process",
                    "v4_process",
                    "v4_vs_b163_process",
                ):
                    lane_rec[f"ratio_{name}_N{n}"] = float(math.exp(float(lr.mean())))
        out[lane] = lane_rec

    def subset_geomean(lane_subset, key):
        return float(
            math.exp(float(np.mean([math.log(out[l][key]) for l in lane_subset])))
        )

    subsets = {}
    for arm_key in (
        "lazy162_process",
        "lazypref_process",
        "reuse_process",
        "v4_process",
        "v4_vs_b163_process",
    ):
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
    value = dict(
        schema="origin163_timing_analysis/v1",
        total_value_identical_mismatches=total_mismatches,
        ratios={f"{k}_N{n}": ratio_macro(v) for (k, n), v in ratios.items()},
        subsets=subsets,
        per_lane=out,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "timing163" / "TIMING163.json", value)
    print(
        "TIMING163_ANALYSIS",
        json.dumps(
            dict(
                mismatches=total_mismatches,
                reuse_N32=value["ratios"]["reuse_process_N32"]["ratio"],
                reuse_N128=value["ratios"]["reuse_process_N128"]["ratio"],
                v4_N32=value["ratios"]["v4_process_N32"]["ratio"],
                v4_N128=value["ratios"]["v4_process_N128"]["ratio"],
                reuse_large12_N128=subsets["reuse_process"]["N128"]["large12_geomean"],
                reuse_min_N128=(
                    subsets["reuse_process"]["N128"]["min_lane"],
                    subsets["reuse_process"]["N128"]["min_lane_ratio"],
                ),
                lazypref_large12_N128=subsets["lazypref_process"]["N128"][
                    "large12_geomean"
                ],
                lazy162_large12_N128=subsets["lazy162_process"]["N128"][
                    "large12_geomean"
                ],
            )
        ),
    )
    return value


# ----------------------------------------------------------------------------- C05 budget contract (G4)
def regime():
    stats = {}
    for f in sorted((E.RUN / "regime163").glob("*.json")):
        if f.name == "REGIME163.json":
            continue
        d = E.read(f)
        for model, m in d["models"].items():
            for arm, recs in m["records"].items():
                for r in recs:
                    s = stats.setdefault(
                        arm,
                        dict(
                            queries=0,
                            over_1_5=0,
                            over_3=0,
                            init_only=0,
                            reach=0,
                            by_target={},
                        ),
                    )
                    ratio = r["cpu_ns"] / r["budget_ns"]
                    s["queries"] += 1
                    s["over_1_5"] += int(ratio > 1.5)
                    s["over_3"] += int(ratio > 3.0)
                    s["init_only"] += int(r["iterations"] == 0)
                    s["reach"] += int(r["iterations"] >= r["target"] / 2)
                    t = s["by_target"].setdefault(
                        str(r["target"]), dict(queries=0, iterations=[])
                    )
                    t["queries"] += 1
                    t["iterations"].append(r["iterations"])
    for arm, s in stats.items():
        s["share_over_1_5"] = s["over_1_5"] / s["queries"]
        s["share_over_3"] = s["over_3"] / s["queries"]
        s["reach_share"] = s["reach"] / s["queries"]
        for t in s["by_target"].values():
            t["median_iterations"] = float(np.median(t.pop("iterations")))
    v2, v4 = stats.get("V2"), stats.get("V4")
    value = dict(
        schema="origin163_regime_analysis/v1",
        arms=stats,
        g4_pass=bool(
            v2
            and v4
            and v4["share_over_1_5"] <= v2["share_over_1_5"]
            and v4["over_3"] == 0
        ),
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "regime163" / "REGIME163.json", value)
    print(
        "REGIME163_ANALYSIS",
        json.dumps(
            dict(
                g4_pass=value["g4_pass"],
                V2=v2["over_1_5"],
                V4=v4["over_1_5"],
                V4_over3=v4["over_3"],
                queries=v4["queries"],
            )
        ),
    )
    return value


# ----------------------------------------------------------------------------- C06 repair & rules
def repair_and_rules():
    edir = E.RUN / "learning163" / "eval163"
    frozen_identity_mismatches = 0
    frozen_identity_total = 0
    repair_diff = {32: {}, 128: {}}
    rules_rep = {}
    rules_fz = {}
    q_vs_prior_all = {32: {}, 128: {}}
    q_vs_prior_top1 = {32: {}, 128: {}}
    top1_counts_by_fam = {
        f: dict(roots=0, top1_N32=0, top1_N128=0, diff_N32=[]) for f in E.FAMILIES
    }
    per_lane = {}
    repair8_detail = {}

    for lane in E.lanes():
        meta = E.read(edir / f"{lane}.json")
        a = np.load(edir / f"{lane}.npz")
        # Identity check against Origin162 frozen decisions
        m162 = E.read(E.RUN162 / "learning162" / "frontier162" / f"{lane}.json")
        a162 = np.load(E.RUN162 / "learning162" / "frontier162" / f"{lane}.npz")
        kf162 = m162["models"].index("frozen")
        kf = meta["models"].index("frozen")
        for sp in ("cal", "test"):
            ov162 = a162[f"{sp}__overridden"][kf162]
            c162 = np.where(
                ov162,
                a162[f"{sp}__chosen_prior"][kf162],
                a162[f"{sp}__chosen_last"][kf162],
            )
            eq = (a[f"{sp}__chosen_last"][kf] == c162) & (
                a[f"{sp}__chosen_hybrid"][kf] == a162[f"{sp}__chosen_hybrid"][kf162]
            )
            frozen_identity_total += int(eq.size)
            frozen_identity_mismatches += int((~eq).sum())

        kr = meta["models"].index("repaired") if "repaired" in meta["models"] else kf
        boot = Boot(meta["test_games"], "eval:" + lane)
        plys = np.asarray(meta["test_plys"])
        fam = FAM(lane)
        top1_counts_by_fam[fam]["roots"] += len(plys)
        lane_rec = dict(repaired_lane=(lane in E.REPAIR8))
        for j, n in enumerate((32, 128)):
            fz_hyb = a["test__regret_hybrid"][kf, j]
            rp_hyb = a["test__regret_hybrid"][kr, j]
            rp_last = a["test__regret_last"][kr, j]
            rp_prior = a["test__regret_prior"][kr, j]
            rp_q = a["test__regret_q"][kr, j]
            fz_last = a["test__regret_last"][kf, j]
            fz_prior = a["test__regret_prior"][kf, j]
            fz_q = a["test__regret_q"][kf, j]

            repair_diff[n][lane] = boot(rp_hyb - fz_hyb)
            for name, arr_r, arr_f in (
                ("hybrid_vs_last", rp_hyb - rp_last, fz_hyb - fz_last),
                ("prior_vs_last", rp_prior - rp_last, fz_prior - fz_last),
                ("q_vs_last", rp_q - rp_last, fz_q - fz_last),
                ("q_vs_hybrid", rp_q - rp_hyb, fz_q - fz_hyb),
                ("repaired_hybrid_vs_frozen_last", rp_hyb - fz_last, fz_hyb - fz_last),
            ):
                rules_rep.setdefault((name, n), {})[lane] = boot(arr_r)
                rules_fz.setdefault((name, n), {})[lane] = boot(arr_f)

            top_rp = a["test__top"][kr, j]
            mask1 = top_rp <= 1
            q_vs_prior_all[n][lane] = boot(rp_q - rp_prior)
            # Item 4: (q - prior) restricted to n* <= 1 roots (unweighted 0 outside n* <= 1 for paired family contribution,
            # plus exact conditional mean on n* <= 1 roots per family below)
            if mask1.any():
                q_vs_prior_top1[n][lane] = boot(np.where(mask1, rp_q - rp_prior, 0.0))
            else:
                q_vs_prior_top1[n][lane] = boot(np.zeros_like(rp_q))
            if n == 32:
                top1_counts_by_fam[fam]["top1_N32"] += int(mask1.sum())
                if mask1.any():
                    top1_counts_by_fam[fam]["diff_N32"].extend(
                        (rp_q[mask1] - rp_prior[mask1]).tolist()
                    )
            else:
                top1_counts_by_fam[fam]["top1_N128"] += int(mask1.sum())

            lane_rec[f"N{n}"] = dict(
                frozen_last=float(fz_last.mean()),
                frozen_hybrid=float(fz_hyb.mean()),
                repaired_last=float(rp_last.mean()),
                repaired_hybrid=float(rp_hyb.mean()),
                repaired_q=float(rp_q.mean()),
                repaired_prior=float(rp_prior.mean()),
                repair_diff_hyb=float((rp_hyb - fz_hyb).mean()),
                frozen_fanout=float((a["test__top"][kf, j] <= 1).mean()),
                repaired_fanout=float(mask1.mean()),
                repaired_top1_count=int(mask1.sum()),
                repaired_q_minus_prior_at_top1=(
                    float((rp_q[mask1] - rp_prior[mask1]).mean())
                    if mask1.any()
                    else None
                ),
            )
        per_lane[lane] = lane_rec

        if lane in E.REPAIR8:
            seed_regs = []
            seed_fans = []
            for sd in SEEDS:
                ks = meta["models"].index(f"R2_w32_s{sd}")
                seed_regs.append(float(a["test__regret_hybrid"][ks, 0].mean()))
                seed_fans.append(float((a["test__top"][ks, 0] <= 1).mean()))
            rv_fz = a["test__raw_value"][kf, 0]
            rv_rp = a["test__raw_value"][kr, 0]
            repair8_detail[lane] = dict(
                frozen_fanout_N32=lane_rec["N32"]["frozen_fanout"],
                repaired_fanout_N32=lane_rec["N32"]["repaired_fanout"],
                repaired_fanout_p0_N32=float(
                    (a["test__top"][kr, 0][plys % 2 == 0] <= 1).mean()
                ),
                repaired_fanout_p1_N32=float(
                    (a["test__top"][kr, 0][plys % 2 == 1] <= 1).mean()
                ),
                frozen_hyb_N32=lane_rec["N32"]["frozen_hybrid"],
                repaired_hyb_N32=lane_rec["N32"]["repaired_hybrid"],
                diff_hyb_N32=lane_rec["N32"]["repair_diff_hyb"],
                seed_hyb_N32_min=min(seed_regs),
                seed_hyb_N32_max=max(seed_regs),
                seed_hyb_N32_mean=float(np.mean(seed_regs)),
                seed_fanout_N32_max=max(seed_fans),
                frozen_raw_v_p0=float(rv_fz[plys % 2 == 0].mean()),
                frozen_raw_v_p1=float(rv_fz[plys % 2 == 1].mean()),
                repaired_raw_v_p0=float(rv_rp[plys % 2 == 0].mean()),
                repaired_raw_v_p1=float(rv_rp[plys % 2 == 1].mean()),
                frozen_pass_top1=float(a["test__pass_top1"][kf, 0].mean())
                if fam == "go"
                else None,
                repaired_pass_top1=float(a["test__pass_top1"][kr, 0].mean())
                if fam == "go"
                else None,
            )

    # Item 4 conditional family means at n* <= 1 (N=32) on repaired23
    item4_by_family = {}
    cond_vals = []
    for fam in E.FAMILIES:
        d32 = top1_counts_by_fam[fam]["diff_N32"]
        mean_cond = float(np.mean(d32)) if d32 else 0.0
        item4_by_family[fam] = dict(
            roots=top1_counts_by_fam[fam]["roots"],
            top1_roots_N32=top1_counts_by_fam[fam]["top1_N32"],
            top1_share_N32=top1_counts_by_fam[fam]["top1_N32"]
            / max(1, top1_counts_by_fam[fam]["roots"]),
            top1_roots_N128=top1_counts_by_fam[fam]["top1_N128"],
            q_minus_prior_conditional_N32=mean_cond if d32 else None,
        )
        if d32:
            cond_vals.append(mean_cond)

    diag_path = E.RUN / "learning163" / "own_ref_diag163" / "OWN_REF_DIAG163.json"
    seg_diag = E.read(diag_path) if diag_path.exists() else None

    out = dict(
        schema="origin163_eval_summary/v1",
        frozen_identity_vs_origin162=dict(
            total=frozen_identity_total, mismatches=frozen_identity_mismatches
        ),
        repair_macro={f"N{n}": macro(repair_diff[n]) for n in (32, 128)},
        rules_repaired23={f"{k}_N{n}": macro(v) for (k, n), v in rules_rep.items()},
        rules_frozen23={f"{k}_N{n}": macro(v) for (k, n), v in rules_fz.items()},
        item4_q_vs_prior_repaired23=dict(
            unconditional_top1_contribution_N32=macro(q_vs_prior_top1[32]),
            unconditional_top1_contribution_N128=macro(q_vs_prior_top1[128]),
            all_roots_q_vs_prior_N32=macro(q_vs_prior_all[32]),
            conditional_by_family_N32=item4_by_family,
            conditional_macro_active_families_N32=float(np.mean(cond_vals))
            if cond_vals
            else 0.0,
        ),
        repair8=repair8_detail,
        p1a_max_fanout_N32=max(
            v["repaired_fanout_N32"] for v in repair8_detail.values()
        ),
        per_lane=per_lane,
        segregated_own_evaluator_diagnostic=seg_diag,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "learning163" / "EVAL163_SUMMARY.json", out)
    print(
        "EVAL163_ANALYSIS",
        json.dumps(
            dict(
                fz_id_mism=frozen_identity_mismatches,
                p1a_max_fanout=out["p1a_max_fanout_N32"],
                p1b_macro_N32=out["repair_macro"]["N32"]["value"],
                p1b_fams_N32=out["repair_macro"]["N32"]["families"],
                p4a_hyb_N32=out["rules_repaired23"]["hybrid_vs_last_N32"]["value"],
                p4b_top1_contrib_N32=out["item4_q_vs_prior_repaired23"][
                    "unconditional_top1_contribution_N32"
                ]["value"],
                p4b_cond_macro_N32=out["item4_q_vs_prior_repaired23"][
                    "conditional_macro_active_families_N32"
                ],
            )
        ),
    )
    return out


# ----------------------------------------------------------------------------- C09 low-load games
def games():
    gdir = E.RUN / "games163"
    raw = {}
    for lane in E.lanes():
        with gzip.open(gdir / f"{lane}.json.gz", "rt") as f:
            raw[lane] = json.load(f)

    def score_lane_matchup(lane, matchup_key, tag_name):
        d = raw[lane]
        recs = [r for r in d["records"] if r["matchup"] == matchup_key]
        comp = [r for r in recs if r["status"] == "completed"]
        budget = d["cpu_budget_ns"]
        base_entries = [r["entry_median_ns"]["baseline"] for r in recs]
        cand_entries = [r["entry_median_ns"]["candidate"] for r in recs]
        base_med_ratio = (
            (sorted(base_entries)[len(base_entries) // 2] / budget)
            if base_entries
            else 0.0
        )
        cand_med_ratio = (
            (sorted(cand_entries)[len(cand_entries) // 2] / budget)
            if cand_entries
            else 0.0
        )
        pass_c = sum(r["pass_moves"]["candidate"] for r in recs)
        tot_c = sum(r["total_moves"]["candidate"] for r in recs)
        pass_b = sum(r["pass_moves"]["baseline"] for r in recs)
        tot_b = sum(r["total_moves"]["baseline"] for r in recs)
        info = dict(
            games=len(recs),
            completed=len(comp),
            censored=len(recs) - len(comp),
            baseline_entry_ratio=base_med_ratio,
            candidate_entry_ratio=cand_med_ratio,
            pass_share_candidate=pass_c / max(1, tot_c),
            pass_share_baseline=pass_b / max(1, tot_b),
        )
        if not comp:
            info.update(
                score=None,
                ci95=None,
                wilson_u95=1.0,
                upper95_safe=1.0,
                g6_lane_fail=False,
            )
            return None, info
        vals = np.array(
            [(1.0 + float(r["candidate_outcome"])) / 2.0 for r in comp],
            dtype=np.float64,
        )
        clusters = [f"{r['seed']}:{r['opening']}" for r in comp]
        pt, bt = Boot(clusters, f"games:{tag_name}:{lane}")(vals)
        ci = [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]
        wu95 = wilson_95_upper(float(vals.sum()), len(comp))
        u95_safe = max(ci[1], wu95)
        lane_fail = bool(pt < 0.40 and u95_safe < 0.50)
        info.update(
            score=pt,
            points=float(vals.sum()),
            ci95=ci,
            wilson_u95=wu95,
            upper95_safe=u95_safe,
            g6_lane_fail=lane_fail,
        )
        return (pt, bt), info

    panels = {}
    specs = [
        ("V3_vs_V2_frozen32", {l: "V3_vs_V2_frozen32" for l in E.lanes()}),
        ("V2hybrid_vs_V2_frozen32", {l: "V2hybrid_vs_V2_frozen32" for l in E.lanes()}),
        (
            "V4_frozen_vs_V2_frozen32",
            {l: "V4_frozen_vs_V2_frozen32" for l in E.lanes()},
        ),
        (
            "V4_rep_vs_V2_frozen32_23",
            {
                l: (
                    "V4_rep_vs_V2_frozen32"
                    if l in E.REPAIR8
                    else "V4_frozen_vs_V2_frozen32"
                )
                for l in E.lanes()
            },
        ),
        (
            "V4_rep_vs_V2_frozen32_repair8",
            {l: "V4_rep_vs_V2_frozen32" for l in E.REPAIR8},
        ),
        (
            "V2hybrid_rep_vs_V2_rep_23",
            {
                l: (
                    "V2hybrid_rep_vs_V2_rep"
                    if l in E.REPAIR8
                    else "V2hybrid_vs_V2_frozen32"
                )
                for l in E.lanes()
            },
        ),
        (
            "V2hybrid_rep_vs_V2_rep_repair8",
            {l: "V2hybrid_rep_vs_V2_rep" for l in E.REPAIR8},
        ),
    ]
    max_entry_all = 0.0
    for pname, lane_map in specs:
        items, per_lane = {}, {}
        for lane, mkey in lane_map.items():
            boot_out, info = score_lane_matchup(lane, mkey, pname)
            per_lane[lane] = info
            max_entry_all = max(max_entry_all, info["baseline_entry_ratio"])
            if boot_out is not None:
                items[lane] = boot_out
        m = macro(items) if items else None
        fails = sorted(l for l, v in per_lane.items() if v["g6_lane_fail"])
        panels[pname] = dict(
            score=m["value"] if m else None,
            ci95=m["ci95"] if m else None,
            families=m["families"] if m else {},
            lanes_used=m["lanes_used"] if m else 0,
            g6_per_lane_failures=fails,
            max_baseline_entry_ratio=max(
                v["baseline_entry_ratio"] for v in per_lane.values()
            ),
            per_lane=per_lane,
        )

    out = dict(
        schema="origin163_games_analysis/v1",
        low_load_valid_all=bool(max_entry_all < 0.50),
        max_baseline_entry_ratio_all=max_entry_all,
        panels=panels,
        p1c_go13_pass=dict(
            go13_cn=panels["V2hybrid_rep_vs_V2_rep_repair8"]["per_lane"]["go13_cn"],
            go13_kr=panels["V2hybrid_rep_vs_V2_rep_repair8"]["per_lane"]["go13_kr"],
        ),
        producer_sha256=E.sha(__file__),
    )
    E.write(gdir / "GAMES163.json", out)
    print(
        "GAMES163_ANALYSIS",
        json.dumps(
            dict(
                low_load_valid=out["low_load_valid_all"],
                max_entry=round(max_entry_all, 3),
                scores={
                    k: (
                        round(v["score"], 4) if v["score"] is not None else None,
                        v["g6_per_lane_failures"],
                    )
                    for k, v in panels.items()
                },
            )
        ),
    )
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "timing":
        timing()
    elif cmd == "regime":
        regime()
    elif cmd == "repair_and_rules":
        repair_and_rules()
    elif cmd == "games":
        games()
    else:
        raise SystemExit(__doc__)
