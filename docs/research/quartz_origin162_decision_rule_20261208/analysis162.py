#!/usr/bin/env python3
"""Origin162 analysis (C05-C09): timing of lazy buckets and V3, frozen-network rule effects (E1), student line and
certification under the rules (E2-E4), games.

Estimator (Origin161): per lane, seeds averaged per root; lanes within family; six families equal. Uncertainty: 2,000
bootstrap replicates resampling game clusters within each lane, seeded by SHA-256 of ("origin162:" + tag + lane).
usage: analysis162.py timing|frozen|students|games
"""

import hashlib
import json
import math
import sys

import numpy as np

import engine162 as E

B = 2000
DELTA = 0.010
ALPHA = 0.05
SEEDS = (1595101, 1595103, 1595107)
FAM = E.family
RULES = ("last", "prior", "q", "hybrid")
TIE_HEAVY = (
    "go13_cn",
    "go13_jp",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "rapfi15",
    "gomoku15_caro",
    "hex5",
    "go5_cn",
    "go9_jp",
)
SEVEN = (
    "go13_cn",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "gomoku15_caro",
    "rapfi15",
)


class Boot:
    """Game-cluster bootstrap weights for one lane and one root set."""

    def __init__(self, games, tag):
        games = np.asarray(games)
        ids, cluster = np.unique(games, return_inverse=True)
        rng = np.random.default_rng(
            int.from_bytes(
                hashlib.sha256(("origin162:" + tag).encode()).digest()[:8], "little"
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
    """items: {lane: (point, boot[B])} -> family-macro value with 95% interval and one-sided bounds."""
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


# ----------------------------------------------------------------------------- C05 timing
def timing():
    arms = ("b161_V2", "b162_V2", "b162_lazy", "b162_V3")
    ratios, out = {}, {}
    for lane in E.lanes():
        meta = E.read(E.RUN / "timing162" / f"{lane}.json")
        a = np.load(E.RUN / "timing162" / f"{lane}.npz")
        boot = Boot(meta["games"], "timing:" + lane)
        proc = {arm: a[f"process__{arm}"].min(axis=2).astype(float) for arm in arms}
        stop = {arm: a[f"stop__{arm}"].min(axis=2).astype(float) for arm in arms}
        init = {arm: np.median(a[f"init__{arm}"], axis=2).astype(float) for arm in arms}
        same = bool(
            all(
                (a[f"chosen__{arm}"] == a["chosen__b161_V2"]).all()
                for arm in ("b162_V2", "b162_lazy")
            )
        )
        buckets = {
            arm: float(np.median(a[f"buckets__{arm}"]))
            for arm in ("b162_lazy", "b162_V3")
        }
        for j, n in enumerate((32, 128)):
            for name, num, den, src in (
                ("lazy_process", "b162_V2", "b162_lazy", proc),
                ("lazy_stop", "b162_V2", "b162_lazy", stop),
                ("lazy_entry", "b162_V2", "b162_lazy", init),
                ("control_process", "b161_V2", "b162_V2", proc),
                ("v3_process", "b161_V2", "b162_V3", proc),
            ):
                ratios.setdefault((name, n), {})[lane] = boot(
                    np.log(
                        np.maximum(src[num][:, j], 1) / np.maximum(src[den][:, j], 1)
                    )
                )
        out[lane] = dict(
            decisions_identical_V2_lazy=same,
            buckets_median=buckets,
            load_mean=float(a["load"].mean()),
            ratio_lazy_process_N32=float(
                np.exp(np.mean(np.log(proc["b162_V2"][:, 0] / proc["b162_lazy"][:, 0])))
            ),
            ratio_lazy_process_N128=float(
                np.exp(np.mean(np.log(proc["b162_V2"][:, 1] / proc["b162_lazy"][:, 1])))
            ),
        )
    value = dict(
        schema="origin162_timing_analysis/v1",
        ratios={f"{k}_N{n}": ratio_macro(v) for (k, n), v in ratios.items()},
        per_lane=out,
    )
    E.write(E.RUN / "timing162" / "TIMING162.json", value)
    return value


# ----------------------------------------------------------------------------- C05 budget contract (G4)
def regime():
    stats = {}
    for f in sorted((E.RUN / "regime162").glob("*.json")):
        if f.name == "REGIME162.json":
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
                    s["over_1_5"] += ratio > 1.5
                    s["over_3"] += ratio > 3.0
                    s["init_only"] += r["iterations"] == 0
                    s["reach"] += r["iterations"] >= r["target"] / 2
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
    v2, v3 = stats.get("V2"), stats.get("V3")
    value = dict(
        schema="origin162_regime_analysis/v1",
        arms=stats,
        g4_pass=bool(
            v2
            and v3
            and v3["share_over_1_5"] <= v2["share_over_1_5"]
            and v3["over_3"] == 0
        ),
    )
    E.write(E.RUN / "regime162" / "REGIME162.json", value)
    return value


# ----------------------------------------------------------------------------- C06 frozen networks (E1)
class Frontier(dict):
    """The frontier arrays with the engine's own move as the `last` baseline (C07 correction).

    The report's `last` field is the visit rule's last maximum; where the engine overrode the visit rule (a forced win
    or a reinvestment at the root) it differs from the engine's move, while `prior`, `q` and `hybrid` all return the
    engine's move there. V2's decision is therefore `last` where not overridden and any other rule's choice where
    overridden. The C06 publication used the raw `last` field (100 of 5,888 frozen-network test queries affected);
    every analysis from C07 on reads the corrected arrays."""

    def __init__(self, a):
        super().__init__({k: a[k] for k in a.files})
        for split in ("cal", "test"):
            ov = self[f"{split}__overridden"]
            self[f"{split}__regret_visitlast"] = self[f"{split}__regret_last"]
            self[f"{split}__chosen_visitlast"] = self[f"{split}__chosen_last"]
            self[f"{split}__regret_last"] = np.where(
                ov, self[f"{split}__regret_prior"], self[f"{split}__regret_last"]
            )
            self[f"{split}__chosen_last"] = np.where(
                ov, self[f"{split}__chosen_prior"], self[f"{split}__chosen_last"]
            )


def load_frontier(lane):
    meta = E.read(E.RUN / "learning162" / "frontier162" / f"{lane}.json")
    a = Frontier(np.load(E.RUN / "learning162" / "frontier162" / f"{lane}.npz"))
    return meta, a


def frozen():
    diffs = {}
    per_lane, ties = {}, {}
    sums = {}
    for lane in E.lanes():
        meta, a = load_frontier(lane)
        k = meta["models"].index("frozen")
        games = np.asarray(meta["test_games"])
        boot_all = Boot(games, "frozen:" + lane)
        boot_late = Boot(games[64:], "frozen-late:" + lane)
        reg = {r: a[f"test__regret_{r}"][k] for r in RULES}  # (budgets, roots)
        per_lane[lane] = {}
        for j, n in enumerate((32, 128)):
            for r in ("prior", "q", "hybrid"):
                d = reg[r][j] - reg["last"][j]
                diffs.setdefault((r, n), {})[lane] = boot_all(d)
                diffs.setdefault((r + "_late", n), {})[lane] = boot_late(d[64:])
                per_lane[lane][f"{r}_minus_last_N{n}"] = float(d.mean())
                sums.setdefault((r, n), {})[lane] = float(-d.sum())
            d = reg["hybrid"][j] - reg["prior"][j]
            diffs.setdefault(("hybrid_vs_prior", n), {})[lane] = boot_all(d)
            for r in RULES:
                per_lane[lane][f"{r}_N{n}"] = float(reg[r][j].mean())
            tied = a["test__tied"][k][j]
            top = a["test__top"][k][j]
            ties.setdefault(n, {})[lane] = dict(
                tied_share=float(np.mean(tied > 1)),
                one_visit_share=float(np.mean((tied > 1) & (top <= 1))),
                overridden=int(a["test__overridden"][k][j].sum()),
            )
    value = dict(
        schema="origin162_frozen_rule_effects/v1",
        effects={f"{r}_N{n}": macro(v) for (r, n), v in diffs.items()},
        per_lane=per_lane,
        ties={str(n): v for n, v in ties.items()},
    )
    for r in ("prior", "hybrid"):
        s = sums[(r, 32)]
        total = sum(s.values())
        heavy = sum(v for l, v in s.items() if l in TIE_HEAVY)
        value[f"tie_heavy_share_{r}_N32"] = dict(
            total_gain=total,
            tie_heavy_gain=heavy,
            share=(heavy / total) if total > 0 else None,
        )
    E.write(E.RUN / "learning162" / "FROZEN162.json", value)
    return value


# ----------------------------------------------------------------------------- C07 students (E2-E4)
ARMS = {
    "L": (2, 4, 8, 16, 32, 64, 128),
    "LW": (2, 4, 8, 16, 32),
    "KS": (2, 4, 8, 16, 32),
    "KSW": (2, 4, 8, 16, 32),
}
PREFERENCE = ("KSW", "KS", "LW", "L")
STUDENT_RULES = ("last", "prior", "hybrid")


def holm(pvalues):
    ranked = sorted(pvalues, key=lambda h: (pvalues[h], -h))
    rejected = []
    for i, h in enumerate(ranked):
        if pvalues[h] <= ALPHA / (len(ranked) - i):
            rejected.append(h)
        else:
            break
    return rejected


def students():
    """The Origin161 C07 frontier analysis repeated for each rule from the one-pass panel, plus E4 identity."""
    res = {
        r: dict(contrasts={}, pooled={}, gaps={}, upward={}, slope={}, cert={})
        for r in STUDENT_RULES
    }
    identity = dict(decisions=0, mismatches=0, lanes=0)
    for lane in E.lanes():
        meta, a = load_frontier(lane)
        names = meta["models"]
        old_meta = E.read(E.OUT161 / "frontier161" / f"{lane}.json")
        old = np.load(E.OUT161 / "frontier161" / f"{lane}.npz")
        for split in ("cal", "test"):
            for i, name in enumerate(old_meta["models"]):
                k = names.index(name)
                eq = a[f"{split}__chosen_last"][k] == old[f"{split}__chosen"][i]
                identity["decisions"] += int(eq.size)
                identity["mismatches"] += int((~eq).sum())
        identity["lanes"] += 1
        bc = Boot(meta["calibration_games"], "students:cal:" + lane)
        bt = Boot(meta["test_games"], "students:test:" + lane)
        for rule in STUDENT_RULES:
            R = res[rule]

            def per_root(split, arm, h, j):
                idx = [names.index(f"{arm}_w{h}_s{s}") for s in SEEDS]
                return a[f"{split}__regret_{rule}"][idx, j, :].mean(0)

            for j, n in enumerate((32, 128)):
                for arm in ("LW", "KS", "KSW"):
                    for h in ARMS[arm]:
                        R["contrasts"].setdefault((arm, h, n), {})[lane] = bt(
                            per_root("test", arm, h, j) - per_root("test", "L", h, j)
                        )
                    R["pooled"].setdefault((arm, "2-8", n), {})[lane] = bt(
                        np.mean(
                            [
                                per_root("test", arm, h, j)
                                - per_root("test", "L", h, j)
                                for h in (2, 4, 8)
                            ],
                            axis=0,
                        )
                    )
                for arm, ws in ARMS.items():
                    for h in ws:
                        if h != 32 or arm != "L":
                            R["gaps"].setdefault((arm, h, n), {})[lane] = bt(
                                per_root("test", arm, h, j)
                                - per_root("test", "L", 32, j)
                            )
                R["pooled"].setdefault(("Lnarrow", "2-8", n), {})[lane] = bt(
                    np.mean(
                        [
                            per_root("test", "L", h, j) - per_root("test", "L", 32, j)
                            for h in (2, 4, 8)
                        ],
                        axis=0,
                    )
                )
                for h in (64, 128):
                    R["upward"].setdefault((h, n), {})[lane] = bt(
                        per_root("test", "L", h, j) - per_root("test", "L", 32, j)
                    )
            R["slope"][lane] = bt(
                (per_root("test", "L", 32, 0) - per_root("test", "L", 32, 1))
                / math.log(4)
            )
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
                )
            best = min(
                (
                    cert[arm]["selected"] if cert[arm]["validated"] else 32,
                    PREFERENCE.index(arm),
                    arm,
                )
                for arm in ARMS
            )
            R["cert"][lane] = dict(
                certification=cert,
                deploy=dict(arm=best[2] if best[0] < 32 else "L", width=best[0]),
            )
    value = dict(
        schema="origin162_student_analysis/v1",
        delta=DELTA,
        alpha=ALPHA,
        identity_E4=identity,
        rules={},
    )
    for rule, R in res.items():
        lanes_out = R["cert"]
        value["rules"][rule] = dict(
            contrasts_vs_L_same_width={
                f"{a}_w{h}_N{n}": macro(v)
                for (a, h, n), v in sorted(R["contrasts"].items())
            },
            pooled={
                f"{a}_{w}_N{n}": macro(v)
                for (a, w, n), v in sorted(R["pooled"].items())
            },
            gaps_vs_L32={
                f"{a}_w{h}_N{n}": macro(v) for (a, h, n), v in sorted(R["gaps"].items())
            },
            upward_vs_L32={
                f"w{h}_N{n}": macro(v) for (h, n), v in sorted(R["upward"].items())
            },
            slope_L32_per_ln_N=macro(R["slope"]),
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
            deploy={lane: v["deploy"] for lane, v in lanes_out.items()},
        )
    E.write(E.RUN / "learning162" / "STUDENTS162.json", value)
    return value


# ----------------------------------------------------------------------------- C09 games
def games(folder="games162"):
    """Equal-CPU game score per matchup: completed games only, (1 + outcome)/2 per game, clusters = (seed, opening)
    within lane, lanes within family, six families equal (Origin160/161 estimator); per-move entry cost by side.
    folder games162_lowload: the C09 low-load replicate (written to GAMES162_LOWLOAD.json; families present only)."""
    import gzip

    by = {}
    for f in sorted((E.RUN / folder).glob("*.json.gz")):
        with gzip.open(f, "rt") as s:
            v = json.load(s)
        for r in v["records"]:
            by.setdefault(r["matchup"], {}).setdefault(v["lane"], []).append(
                (r, v["cpu_budget_ns"])
            )
    result = {}
    for key, lanes_ in sorted(by.items()):
        items, counts, ratio, entry = (
            {},
            dict(games=0, completed=0, censored=0, void=0),
            [],
            {},
        )
        for lane, pairs in sorted(lanes_.items()):
            recs = [p[0] for p in pairs]
            budget = pairs[0][1]
            counts["games"] += len(recs)
            done = [r for r in recs if r["status"] == "completed"]
            counts["completed"] += len(done)
            counts["censored"] += sum(r["status"] == "censored" for r in recs)
            counts["void"] += sum(r["status"] == "void" for r in recs)
            ratio.append(
                sum(r["iterations"]["candidate"] for r in recs)
                / max(1, sum(r["iterations"]["baseline"] for r in recs))
            )
            entry[lane] = dict(
                candidate_median_over_budget=float(
                    np.median([r["entry_median_ns"]["candidate"] for r in recs])
                )
                / budget,
                baseline_median_over_budget=float(
                    np.median([r["entry_median_ns"]["baseline"] for r in recs])
                )
                / budget,
                moves_over_budget=dict(
                    candidate=sum(
                        r["entry_over_budget_moves"]["candidate"] for r in recs
                    ),
                    baseline=sum(
                        r["entry_over_budget_moves"]["baseline"] for r in recs
                    ),
                ),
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
            entry=entry,
        )
    E.write(
        E.RUN
        / folder
        / (
            "GAMES162.json"
            if folder == "games162"
            else "GAMES162_" + folder.split("_")[-1].upper() + ".json"
        ),
        result,
    )
    return result


if __name__ == "__main__":
    result = {
        "timing": timing,
        "regime": regime,
        "frozen": frozen,
        "students": students,
        "games": games,
    }[sys.argv[1]](*sys.argv[2:])
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("per_lane",)}, indent=1
        )[:6000]
    )
