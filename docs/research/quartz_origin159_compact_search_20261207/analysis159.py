#!/usr/bin/env python3
"""Origin159 analysis: M1/M2 miniaturization judgement, target arms, exchange rate, R08 audit, costs, M3 games.

Estimator: per lane, seeds averaged per root; lanes within family; six families equal.
Uncertainty: 2,000 bootstrap replicates resampling games (cluster) within each lane.
"""

import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
RUN = D.parents[3] / "quartz_origin159_compact_search_run_20261207"
OUT = RUN / "learning159"
B = 2000
DELTA = 0.010
FAM = lambda l: (
    "chess"
    if l.startswith("chess")
    else "gomoku"
    if l.startswith("gomoku") or l == "rapfi15"
    else "go"
    if l.startswith("go")
    else {"tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex"}[l]
)
WIDTHS = (2, 4, 8, 16, 32)


def load(lane):
    meta = json.loads((OUT / "evaluation" / (lane + ".json")).read_text())
    arr = dict(np.load(OUT / "evaluation" / (lane + ".npz")))
    with gzip.open(OUT / "reference" / (lane + ".json.gz"), "rt") as f:
        ref = json.load(f)["records"]
    return meta, arr, ref


def model_groups(meta):
    """Map (width, target) -> list of model indices (seeds); frozen32 -> [index]."""
    groups = {}
    for i, m in enumerate(meta["models"]):
        key = (
            ("frozen", "inherited")
            if m["name"] == "frozen32"
            else (m["width"], m["target"])
        )
        groups.setdefault(key, []).append(i)
    return groups


class Lane:
    def __init__(self, lane):
        self.lane, self.family = lane, FAM(lane)
        self.meta, self.arr, self.ref = load(lane)
        self.budgets = self.meta["budgets"]
        self.groups = model_groups(self.meta)
        games = np.asarray(self.meta["games"])
        self.cluster_ids, self.cluster = np.unique(games, return_inverse=True)
        self.k = len(self.cluster_ids)
        # Stable per-lane seed. The first version used abs(hash(lane)), which Python salts per
        # process (PYTHONHASHSEED), so interval endpoints were not reproducible across runs.
        rng = np.random.default_rng(
            int.from_bytes(
                hashlib.sha256(("origin159:" + lane).encode()).digest()[:8], "little"
            )
        )
        draws = rng.integers(0, self.k, size=(B, self.k))
        self.weights = np.zeros((B, self.k))
        for b in range(B):
            np.add.at(self.weights[b], draws[b], 1.0)
        counts = np.bincount(self.cluster, minlength=self.k)
        self.root_weight_full = np.ones(len(games))
        self.root_weights = self.weights[
            :, self.cluster
        ]  # (B, n) cluster multiplicity per root

    def per_root(self, key, field, budget):
        idx = self.groups[key]
        j = self.budgets.index(budget)
        values = self.arr[field][idx, j, :]  # (seeds, n)
        return values.mean(0)

    def mean_and_boot(self, values):
        point = float(values.mean())
        boot = (self.root_weights * values[None, :]).sum(1) / self.root_weights.sum(1)
        return point, boot


def macro(lanes, fn):
    """fn(lane) -> (point, boot[B]) or None; returns family-macro point and bootstrap array."""
    fam = {}
    for lane in lanes:
        out = fn(lane)
        if out is None:
            continue
        fam.setdefault(lane.family, []).append(out)
    fp = {f: np.mean([o[0] for o in v]) for f, v in fam.items()}
    fb = {f: np.mean([o[1] for o in v], axis=0) for f, v in fam.items()}
    point = float(np.mean(list(fp.values())))
    boot = np.mean(list(fb.values()), axis=0)
    return dict(
        value=point,
        ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        families={f: float(v) for f, v in fp.items()},
        lanes_used=sum(len(v) for v in fam.values()),
    )


def diff_fn(cand, base, budget, field="regret_typed"):
    def fn(lane):
        if (
            cand not in lane.groups
            or base not in lane.groups
            or budget not in lane.budgets
        ):
            return None
        a, b = lane.per_root(cand, field, budget), lane.per_root(base, field, budget)
        if np.isnan(a).any() or np.isnan(b).any():
            return None
        return lane.mean_and_boot(a - b)

    return fn


def level_fn(key, budget, field="regret_typed"):
    def fn(lane):
        if key not in lane.groups or budget not in lane.budgets:
            return None
        v = lane.per_root(key, field, budget)
        return None if np.isnan(v).any() else lane.mean_and_boot(v)

    return fn


def direct_fn(cand, base):
    def fn(lane):
        a = lane.arr["direct_regret_typed"][lane.groups[cand]].mean(0)
        b = lane.arr["direct_regret_typed"][lane.groups[base]].mean(0)
        return lane.mean_and_boot(a - b)

    return fn


def curve(lane, key, field="regret_typed"):
    """Budgets with data -> per-root arrays."""
    out = {}
    for n in lane.budgets:
        v = lane.per_root(key, field, n)
        if not np.isnan(v).any():
            out[n] = v
    return out


def interp_logn(xs, ys, x):
    lx = np.log(xs)
    return np.interp(np.log(x), lx, ys)


def steady_budgets(lane, key):
    """Budgets whose searches never follow a model switch: every budget after the model's first one.

    In the evaluation protocol each model is re-bound once per root, at its first budget; that
    search also carries the switch overhead (C07: 0.5-1.3 ms on TicTacToe, beyond the bind
    receipt). Deployment runs one model per process, so equal-CPU curves use steady searches.
    """
    first = lane.meta["models"][lane.groups[key][0]]["budgets"][0]
    return [n for n in lane.budgets if n > first]


def equal_cpu_fn(cand, base, n0):
    """Regret of cand at the steady-state CPU the base spends for n0 iterations, minus base regret at n0."""

    def fn(lane):
        if cand not in lane.groups or base not in lane.groups:
            return None
        rc, rb = curve(lane, cand), curve(lane, base)
        if n0 not in rb or n0 not in steady_budgets(lane, base):
            return None
        cost_ns = [n for n in steady_budgets(lane, cand) if n in rc]
        cpus = np.array([np.median(lane.per_root(cand, "cpu_ns", n)) for n in cost_ns])
        cb = np.median(lane.per_root(base, "cpu_ns", n0))
        if not (cpus.min() <= cb <= cpus.max()):
            return None
        cpus = np.maximum.accumulate(cpus)
        n_eq = float(np.exp(np.interp(cb, cpus, np.log(cost_ns))))
        ns = sorted(rc)
        stack = np.stack([rc[n] for n in ns])  # (budgets, n_roots)
        point_curve = stack.mean(1)
        boot_curves = (lane.root_weights @ stack.T) / lane.root_weights.sum(
            1, keepdims=True
        )  # (B, budgets)
        point = float(interp_logn(ns, point_curve, n_eq) - rb[n0].mean())
        base_boot = (lane.root_weights * rb[n0][None, :]).sum(
            1
        ) / lane.root_weights.sum(1)
        boot = (
            np.array([interp_logn(ns, boot_curves[i], n_eq) for i in range(B)])
            - base_boot
        )
        return point, boot

    return fn


def exchange_rate(lane, cand, base, n0):
    rb, rc = curve(lane, base), curve(lane, cand)
    if n0 not in rc:
        return None
    ns = sorted(rb)
    env = np.minimum.accumulate(np.array([rb[n].mean() for n in ns]))
    target = rc[n0].mean()
    if target < env[-1]:
        return dict(rate=">=" + str(ns[-1] / n0), censored=True)
    if target > env[0]:
        return dict(rate="<=" + str(ns[0] / n0), censored=True)
    for i in range(1, len(ns)):
        if env[i] <= target:
            lo, hi = np.log(ns[i - 1]), np.log(ns[i])
            if env[i - 1] == env[i]:
                return dict(rate=ns[i] / n0, censored=False)
            t = (env[i - 1] - target) / (env[i - 1] - env[i])
            return dict(rate=float(np.exp(lo + t * (hi - lo)) / n0), censored=False)
    return None


def r08_audit(lane):
    """Pointwise regret-transfer certificate against the seed-matched width-32 F student."""
    ref = lane.ref
    qmin = np.array([min(t["qhat"] for t in r["proxy"]["typed"]) for r in ref])
    qstar = np.array([r["proxy"]["qstar"] for r in ref])
    dq = qstar - qmin
    violations = checks = 0
    base = lane.groups.get((32, "F"))
    for key, idx in lane.groups.items():
        if key == (32, "F") or key[0] == "frozen":
            continue
        for s, i in enumerate(idx):
            if s >= len(base):
                continue
            j = base[s]
            for k, n in enumerate(lane.budgets):
                ri, rj = lane.arr["regret_typed"][i, k], lane.arr["regret_typed"][j, k]
                if np.isnan(ri).any() or np.isnan(rj).any():
                    continue
                dis = lane.arr["chosen"][i, k] != lane.arr["chosen"][j, k]
                checks += ri.size
                violations += int(np.sum(ri - rj > dq * dis + 1e-12))
    return checks, violations


def costs(lane):
    """Per-iteration and intercept CPU from the evaluation panel (concurrent workers), bind CPU per model."""
    out = {}
    keys = [(f"w{w}", (w, "F")) for w in WIDTHS] + [
        ("frozen32", ("frozen", "inherited"))
    ]
    for name, key in keys:
        if key not in lane.groups:
            continue
        ns = [n for n in steady_budgets(lane, key) if n in curve(lane, key)]
        med = [np.median(lane.per_root(key, "cpu_ns", n)) for n in ns]
        it = [np.mean(lane.per_root(key, "iterations", n)) for n in ns]
        slope, intercept = np.polyfit(it, med, 1)
        first = lane.meta["models"][lane.groups[key][0]]["budgets"][0]
        first_cpu = float(np.median(lane.per_root(key, "cpu_ns", first)))
        bind = lane.arr["bind_cpu_ns"][lane.groups[key]]
        out[name] = dict(
            c_it_ns=float(slope),
            c0_ns=float(intercept),
            steady_budgets=ns,
            first_search_after_switch_overhead_ns=first_cpu
            - float(intercept + slope * first),
            bind_cpu_ns_median=float(np.median(bind[bind >= 0]))
            if (bind >= 0).any()
            else None,
        )
    return out


def equal_cpu_ratio(lane, cand, base, n0):
    """Iterations the candidate reaches at the base's steady CPU for n0 iterations, divided by n0."""
    if cand not in lane.groups or base not in lane.groups:
        return None
    cost_ns = [n for n in steady_budgets(lane, cand) if n in curve(lane, cand)]
    cpus = np.maximum.accumulate(
        [np.median(lane.per_root(cand, "cpu_ns", n)) for n in cost_ns]
    )
    cb = np.median(lane.per_root(base, "cpu_ns", n0))
    if not (cpus.min() <= cb <= cpus.max()):
        return None
    return float(np.exp(np.interp(cb, cpus, np.log(cost_ns))) / n0)


def games():
    path = OUT / "games"
    if not path.exists():
        return None
    by = {}
    for f in sorted(path.glob("*.json.gz")):
        with gzip.open(f, "rt") as s:
            v = json.load(s)
        for r in v["records"]:
            key = (r["candidate"], r["baseline"])
            by.setdefault(key, {}).setdefault(v["lane"], []).append(r)
    result = {}
    rng = np.random.default_rng(1595999)
    for key, lanes in by.items():
        fam_scores, fam_boot, counts = (
            {},
            {},
            dict(games=0, completed=0, censored=0, void=0),
        )
        for lane, recs in lanes.items():
            counts["games"] += len(recs)
            done = [r for r in recs if r["status"] == "completed"]
            counts["completed"] += len(done)
            counts["censored"] += sum(r["status"] == "censored" for r in recs)
            counts["void"] += sum(r["status"] == "void" for r in recs)
            if not done:
                continue
            clusters = {}
            for r in done:
                clusters.setdefault((r["seed"], r["opening"]), []).append(
                    (1 + r["candidate_outcome"]) / 2
                )
            vals = list(clusters.values())
            point = float(np.mean([x for v in vals for x in v]))
            boot = []
            for _ in range(B):
                pick = rng.integers(0, len(vals), len(vals))
                boot.append(np.mean([x for i in pick for x in vals[i]]))
            fam_scores.setdefault(FAM(lane), []).append(point)
            fam_boot.setdefault(FAM(lane), []).append(np.asarray(boot))
        fp = {f: float(np.mean(v)) for f, v in fam_scores.items()}
        fb = np.mean([np.mean(v, axis=0) for v in fam_boot.values()], axis=0)
        result[f"{key[0]}_vs_{key[1]}"] = dict(
            score=float(np.mean(list(fp.values()))),
            ci95=[float(np.percentile(fb, 2.5)), float(np.percentile(fb, 97.5))],
            families=fp,
            **counts,
            m3_noninferior=bool(np.percentile(fb, 2.5) >= 0.45),
        )
    return result


def main():
    names = sorted(p.stem for p in (OUT / "evaluation").glob("*.json"))
    lanes = [Lane(n) for n in names]
    report = dict(
        schema="origin159_analysis/v1",
        lanes=names,
        bootstrap=B,
        delta=DELTA,
        estimator="seeds averaged per root; lanes within family; six families equal; game-cluster bootstrap within lane",
    )
    m1 = {}
    for w in (2, 4, 8, 16):
        m1[f"w{w}"] = {}
        for n in (8, 22, 32, 90, 128, 358, 512):
            m1[f"w{w}"][str(n)] = macro(lanes, diff_fn((w, "F"), (32, "F"), n))
        m1[f"w{w}"]["pass_M1"] = all(
            m1[f"w{w}"][str(n)]["ci95"][1] <= DELTA for n in (32, 128)
        )
        m1[f"w{w}"]["direct_policy"] = macro(lanes, direct_fn((w, "F"), (32, "F")))
    report["M1_equal_iterations_vs_w32_student"] = m1
    report["levels"] = {
        f"{k}": {
            str(n): macro(
                lanes, level_fn(k if k != "frozen32" else ("frozen", "inherited"), n)
            )
            for n in (8, 22, 32, 90, 128, 358, 512)
        }
        for k in [(w, "F") for w in WIDTHS] + ["frozen32"]
    }
    report["student_w32_vs_frozen32"] = {
        str(n): macro(lanes, diff_fn((32, "F"), ("frozen", "inherited"), n))
        for n in (8, 32, 128, 512)
    }
    m2 = {}
    for w in (2, 4, 8, 16):
        m2[f"w{w}"] = {
            str(n0): macro(lanes, equal_cpu_fn((w, "F"), (32, "F"), n0))
            for n0 in (32, 128)
        }
        m2[f"w{w}"]["pass_M2"] = all(
            m2[f"w{w}"][str(n0)]["ci95"][1] <= DELTA for n0 in (32, 128)
        )
    report["M2_equal_cpu_vs_w32_student"] = m2
    ratios = {}
    for w in (2, 4, 8, 16):
        for n0 in (32, 128):
            per_lane = {
                lane.lane: equal_cpu_ratio(lane, (w, "F"), (32, "F"), n0)
                for lane in lanes
            }
            fam = {}
            for lane in lanes:
                if per_lane[lane.lane] is not None:
                    fam.setdefault(lane.family, []).append(per_lane[lane.lane])
            ratios[f"w{w}_N{n0}"] = dict(
                lanes=per_lane,
                family_macro=float(np.mean([np.mean(v) for v in fam.values()]))
                if fam
                else None,
            )
    report["equal_cpu_iteration_ratio_vs_w32_student"] = ratios
    arms = {}
    for w in (8, 32):
        for t in ("Fmix", "K025", "K050", "K075", "K100", f"Kpilot{w}") + (
            ("PF", "PM", "PJpilot", "PJig") if w == 32 else ()
        ):
            arms[f"w{w}_{t}_minus_F"] = {
                str(n): macro(lanes, diff_fn((w, t), (w, "F"), n)) for n in (32, 128)
            }
    for t in ("PM", "PJpilot", "PJig"):
        arms[f"w32_{t}_minus_PF"] = {
            str(n): macro(lanes, diff_fn((32, t), (32, "PF"), n)) for n in (32, 128)
        }
    # C03 reserve: calibration-selected K-grid coefficient (selection on calibration rows only, C06_CHECK.json)
    check6 = (
        D.parents[3]
        / "quartz_origin159_compact_search_run_20261207/pending_stage_drafts/C06_CHECK.json"
    )
    if not check6.exists():
        check6 = D / "C06_CHECK.json"
    if check6.exists():
        selection = json.loads(check6.read_text())["calibration_grid_selection"]
        for w in (8, 32):

            def sel_fn(lane, w=w, n=None):
                return diff_fn(
                    (w, selection[f"w{w}"][lane.lane]["target"]), (w, "F"), n
                )(lane)

            arms[f"w{w}_calgrid_minus_F"] = {
                str(n): macro(lanes, lambda lane, n=n, f=sel_fn: f(lane, n=n))
                for n in (32, 128)
            }
    report["target_arms"] = arms
    # the inherited production model as the second baseline (data and training differ from the students)
    vs_frozen = {}
    for w in WIDTHS:
        vs_frozen[f"w{w}"] = {
            str(n): macro(lanes, diff_fn((w, "F"), ("frozen", "inherited"), n))
            for n in (8, 32, 128, 512)
        }
        vs_frozen[f"w{w}"]["direct_policy"] = macro(
            lanes, direct_fn((w, "F"), ("frozen", "inherited"))
        )
        vs_frozen[f"w{w}"]["noninferior_delta"] = all(
            vs_frozen[f"w{w}"][str(n)]["ci95"][1] <= DELTA for n in (32, 128)
        )
    report["students_vs_frozen32"] = vs_frozen
    report["exchange_rate_vs_w32_student"] = {
        lane.lane: {
            f"w{w}": {
                str(n): exchange_rate(lane, (w, "F"), (32, "F"), n) for n in (32, 128)
            }
            for w in (2, 4, 8, 16)
        }
        for lane in lanes
    }
    checks = violations = 0
    for lane in lanes:
        c, v = r08_audit(lane)
        checks += c
        violations += v
    report["R08_audit"] = dict(checks=checks, violations=violations)
    report["costs"] = {lane.lane: costs(lane) for lane in lanes}
    report["games"] = games()
    pilots = {}
    for lane in names:
        t = json.loads((OUT / "models" / lane / "TRAIN159.json").read_text())
        pilots[lane] = {
            k: {
                x: v.get(x)
                for x in (
                    "alpha",
                    "fallback",
                    "predicted_gain",
                    "seed_consistent_descent",
                    "hermite_argmin",
                    "finite_difference_at_first_endpoint",
                )
            }
            for k, v in t["pilots"].items()
        }
        pilots[lane]["_fd_vs_jvp"] = {
            k: dict(
                jvp=v["endpoints"][0]["derivative"],
                fd=v["finite_difference_at_first_endpoint"],
            )
            for k, v in t["pilots"].items()
            if "endpoints" in v
        }
        pilots[lane]["_training_cost"] = t["cost"]
    report["pilots"] = pilots
    (OUT / "ANALYSIS159.json").write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n"
    )
    for w in (2, 4, 8, 16):
        row = m1[f"w{w}"]
        print(
            f"M1 w{w:2d}: "
            + "  ".join(
                f"N{n}={row[str(n)]['value']:+.4f}[{row[str(n)]['ci95'][0]:+.4f},{row[str(n)]['ci95'][1]:+.4f}]"
                for n in (8, 32, 128, 512)
            )
            + f"  pass={row['pass_M1']}  direct={row['direct_policy']['value']:+.4f}"
        )
    for w in (2, 4, 8, 16):
        row = m2[f"w{w}"]
        print(
            f"M2 w{w:2d}: "
            + "  ".join(
                f"C(N{n})={row[str(n)]['value']:+.4f}[{row[str(n)]['ci95'][0]:+.4f},{row[str(n)]['ci95'][1]:+.4f}]"
                for n in (32, 128)
            )
            + f"  pass={row['pass_M2']}"
        )
    for k, v in arms.items():
        print(
            f"ARM {k:22s} "
            + "  ".join(
                f"N{n}={v[str(n)]['value']:+.4f}[{v[str(n)]['ci95'][0]:+.4f},{v[str(n)]['ci95'][1]:+.4f}]"
                for n in (32, 128)
            )
        )
    for w, row in vs_frozen.items():
        print(
            f"VSFROZEN {w:4s} "
            + "  ".join(
                f"N{n}={row[str(n)]['value']:+.4f}[{row[str(n)]['ci95'][0]:+.4f},{row[str(n)]['ci95'][1]:+.4f}]"
                for n in (8, 32, 128, 512)
            )
            + f"  direct={row['direct_policy']['value']:+.4f}  nonInf={row['noninferior_delta']}"
        )
    print("R08", report["R08_audit"])
    if report["games"]:
        for k, v in report["games"].items():
            print(
                f"GAMES {k:20s} score={v['score']:.3f} [{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}] n={v['completed']}/{v['games']} censored={v['censored']} M3={v['m3_noninferior']}"
            )


if __name__ == "__main__":
    main()
