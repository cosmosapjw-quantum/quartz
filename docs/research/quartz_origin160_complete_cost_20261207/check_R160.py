#!/usr/bin/env python3
"""Origin160 theory-stage checks (R01-R10). usage: check_R160.py STAGE

Each stage function recomputes the numbers its R document reports from recorded files only
(no new experiment) and writes RUN/pending_stage_drafts/STAGE_CHECK.json.
"""

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

import common160 as C

FAM = lambda l: (
    "chess"
    if l.startswith("chess")
    else "gomoku"
    if l.startswith("gomoku") or l == "rapfi15"
    else "go"
    if l.startswith("go")
    else {"tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex"}[l]
)
CLOCK_PATH = r"posix_cpu_clock_get|process_cpu_clock_get|thread_group_cputime|task_sched_runtime|entry_SYSRETQ|entry_SYSCALL|do_syscall_64|__x64_sys_clock_gettime|update_curr|update_rq_clock|_copy_to_user|syscall_exit|cputime"


def macro(values):
    fam = {}
    for lane, v in values.items():
        fam.setdefault(FAM(lane), []).append(v)
    return float(np.mean([np.mean(v) for v in fam.values()]))


def r01():
    perf = C.read(C.RUN / "perf160/PERF160.json")
    groups = sorted({g for r in perf["lanes"].values() for g in r["groups"]})
    shares = {
        lane: {g: r["groups"].get(g, 0.0) / 100 for g in groups}
        for lane, r in perf["lanes"].items()
    }
    clock = {}
    for lane, r in perf["lanes"].items():
        clock[lane] = (
            sum(
                t["percent"]
                for t in r["top"]
                if t["space"] == "[k]" and re.search(CLOCK_PATH, t["symbol"])
            )
            / 100
        )
    macro_shares = {g: macro({l: s[g] for l, s in shares.items()}) for g in groups}
    evaluator = {
        l: s.get("features", 0) + s.get("forward", 0) for l, s in shares.items()
    }
    # Declared removal fractions of the value-identical package V (R01 section 3; checked in C05).
    removal = {"clock_path": 0.9, "history_identity": 0.5, "features": 0.3}
    kappa_clock, kappa_v = {}, {}
    for lane, s in shares.items():
        kappa_clock[lane] = 1 / (1 - removal["clock_path"] * clock[lane])
        f = (
            removal["clock_path"] * clock[lane]
            + removal["history_identity"] * s.get("history_identity", 0)
            + removal["features"] * s.get("features", 0)
        )
        kappa_v[lane] = 1 / (1 - f)
    fig = C.read(C.P159 / "FIGDATA159.json")["levels"]
    curve = {
        w: {int(n): v[0] for n, v in fig[f"({w}, 'F')"].items()}
        for w in (2, 4, 8, 16, 32)
    }
    slope = {w: (curve[w][128] - curve[w][32]) / math.log(4) for w in curve}
    transfer = {w: slope[w] * math.log(macro(kappa_v)) for w in curve}
    value = dict(
        stage="R01",
        lanes=len(shares),
        groups=groups,
        macro_shares=macro_shares,
        macro_evaluator_share=macro(evaluator),
        evaluator_share_range=[min(evaluator.values()), max(evaluator.values())],
        clock_path_share={l: round(v, 4) for l, v in clock.items()},
        macro_clock_path_share=macro(clock),
        clock_path_range=[min(clock.values()), max(clock.values())],
        removal_fractions=removal,
        kappa_clock_only={l: round(v, 4) for l, v in kappa_clock.items()},
        kappa_package_v={l: round(v, 4) for l, v in kappa_v.items()},
        macro_kappa_clock_only=macro(kappa_clock),
        macro_kappa_package_v=macro(kappa_v),
        regret_slope_per_log_n=slope,
        predicted_equal_cpu_regret_change=transfer,
        c_iter_us_under_profile={
            l: round(r["c_iter_ns"] / 1e3, 2) for l, r in perf["lanes"].items()
        },
        profile_load_at_end=perf["load_at_end"],
        profile_native_cpu_seconds=perf["native_cpu_seconds"],
    )
    value["pass"] = bool(all(abs(sum(s.values()) - 1) < 0.05 for s in shares.values()))
    return value


def r02():
    src = C.ROOT / "src/mcts"
    m152 = (src / "memory152.rs").read_text()
    m153 = (src / "memory153.rs").read_text()
    registry_ops = re.findall(r"self\.children\.(\w+)", m152)
    cpu_readers = {}
    for name in (
        "memory152.rs",
        "memory153.rs",
        "memory154.rs",
        "memory155.rs",
        "memory156.rs",
        "state152.rs",
    ):
        text = (src / name).read_text()
        cpu_readers[name] = [
            i + 1
            for i, line in enumerate(text.splitlines())
            if re.search(r"eval\.cpu\b|evaluation\.cpu\b", line)
        ]
    start = m153.index("impl<G: GameState> Evaluator<History152<G>> for Observer153<G>")
    body = m153[start : m153.index("struct Initialized153", start)]
    wrapper_reads = body.count("cpu_ns()")
    journal_guard = (
        "if self.mode.memory() && q.journal.len() < self.capture_limit" in body
    )
    lookup_guard = "let may_lookup = self.mode.memory()" in body
    poll = (
        "fn should_stop(&self, root_visits: u32, _: u64) -> bool { self.poll_at(root_visits, cpu_ns()) }"
        in (src / "memory154.rs").read_text()
    )
    r1 = (
        C.read(C.RUN / "pending_stage_drafts/R01_CHECK.json")
        if (C.RUN / "pending_stage_drafts/R01_CHECK.json").exists()
        else C.read(C.D / "R01_CHECK.json")
    )
    perf = C.read(C.RUN / "perf160/PERF160.json")
    per_read = {}
    for lane, share in r1["clock_path_share"].items():
        it = perf["lanes"][lane]["c_iter_ns"]
        reads = (
            1 + wrapper_reads * 1.0
        )  # one evaluation per iteration (Origin159 probe: 0.97-1.005; TicTacToe 0.15)
        per_read[lane] = round(share * it / reads, 1)
    value = dict(
        stage="R02",
        registry_map_operations=sorted(set(registry_ops)),
        registry_ops_count=len(registry_ops),
        evaluation_cpu_readers=cpu_readers,
        wrapper_clock_reads_per_evaluation=wrapper_reads,
        stopping_poll_reads_clock_every_iteration=poll,
        fresh_journal_guarded_by_memory_mode=journal_guard,
        fresh_lookup_guarded_by_memory_mode=lookup_guard,
        implied_ns_per_clock_read=per_read,
        implied_ns_per_clock_read_median=float(np.median(list(per_read.values()))),
    )
    value["pass"] = bool(
        set(registry_ops) <= {"get", "insert", "capacity"}
        and journal_guard
        and lookup_guard
        and poll
        and wrapper_reads == 8
    )
    return value


def deadline_sim(rng, n_budget, sigma, theta, c0=3.0, q=1.0, reps=4000):
    """Per-iteration costs lognormal(median q, sigma); budget B = c0 + n_budget*q (CPU units of q)."""
    B = c0 + n_budget * q
    out = dict(polls=[], iters=[], iters_every=[], overshoot=[], overshoot_every=[])
    mean = q * math.exp(sigma**2 / 2)
    for _ in range(reps):
        costs = rng.lognormal(math.log(q), sigma, size=8 * n_budget + 64)
        cum = c0 + np.concatenate(
            [[0.0], np.cumsum(costs)]
        )  # elapsed after i iterations
        # every-iteration polling: stop at first i with cum[i] >= B
        i_every = int(np.argmax(cum >= B))
        # deadline polling: poll at i=0, then after m iterations with m = max(1, floor(theta*(B-e)/qbar))
        i, polls, qbar = 0, 1, mean
        while cum[i] < B:
            m = max(1, int(theta * (B - cum[i]) / qbar))
            j = min(i + m, len(cum) - 1)
            if j > i:
                qbar = max(qbar, (cum[j] - cum[i]) / (j - i))
            i = j
            polls += 1
        out["polls"].append(polls)
        out["iters"].append(i)
        out["iters_every"].append(i_every)
        out["overshoot"].append((cum[i] - B) / q)
        out["overshoot_every"].append((cum[i_every] - B) / q)
    return {
        k: dict(
            mean=float(np.mean(v)),
            p99=float(np.percentile(v, 99)),
            max=float(np.max(v)),
        )
        for k, v in out.items()
    }


def r03():
    rng = np.random.default_rng(160003)
    grid = {}
    for sigma in (0.25, 0.5, 1.0):
        for n in (8, 32, 128, 512):
            grid[f"sigma{sigma}_N{n}"] = deadline_sim(rng, n, sigma, 0.5)
    worst_overshoot_ratio = max(
        g["overshoot"]["p99"] / max(g["overshoot_every"]["p99"], 1e-9)
        for g in grid.values()
    )
    value = dict(
        stage="R03",
        theta=0.5,
        simulation=grid,
        worst_p99_overshoot_ratio_vs_every_iteration=worst_overshoot_ratio,
        fixed_logical_polls=2,
        note="costs in units of the median iteration cost q; initialization c0 = 3q; lognormal per-iteration costs",
    )
    value["pass"] = bool(
        all(
            g["polls"]["mean"] <= max(12, 0.25 * float(k.split("_N")[1]))
            for k, g in grid.items()
        )
    )
    return value


EVAL159 = C.ROOT.parent / "quartz_origin159_compact_search_run_20261207/learning159"
Z95, Z80 = 1.6448536269514722, 0.8416212335729143


def lane_diffs(lane, budgets=(32, 128)):
    meta = json.loads((EVAL159 / "evaluation" / f"{lane}.json").read_text())
    arr = np.load(EVAL159 / "evaluation" / f"{lane}.npz")
    groups = {}
    for i, m in enumerate(meta["models"]):
        if m["target"] == "F":
            groups.setdefault(m["width"], []).append(i)
    games = np.asarray(meta["games"])
    out = {}
    for n in budgets:
        j = meta["budgets"].index(n)
        base = arr["regret_typed"][groups[32], j, :].mean(0)
        for h in (2, 4, 8, 16):
            d = arr["regret_typed"][groups[h], j, :].mean(0) - base
            clusters = np.array([d[games == g].mean() for g in np.unique(games)])
            out[(h, n)] = dict(
                mean=float(d.mean()),
                sd_root=float(d.std(ddof=1)),
                sd_cluster=float(clusters.std(ddof=1)),
                clusters=int(len(clusters)),
                roots=int(len(d)),
            )
    return out


def r04():
    import engine160 as E

    delta = 0.010
    lanes = E.lanes()
    per, fam = {}, {}
    for lane in lanes:
        for (h, n), s in lane_diffs(lane).items():
            se = s["sd_cluster"] / math.sqrt(s["clusters"])
            upper = s["mean"] + Z95 * se
            need = (
                ((Z95 + Z80) * s["sd_cluster"] / max(delta - s["mean"], 1e-6)) ** 2
                if s["mean"] < delta
                else None
            )
            per[f"{lane}|w{h}|N{n}"] = dict(
                mean=s["mean"],
                upper95=upper,
                certified=bool(upper <= delta),
                clusters_needed_power80=need,
                clusters=s["clusters"],
            )
            fam.setdefault((FAM(lane), h, n), []).append((s["mean"], se))
    family = {}
    for (f, h, n), v in fam.items():
        m = float(np.mean([a for a, _ in v]))
        se = float(math.sqrt(sum(b * b for _, b in v)) / len(v))
        family[f"{f}|w{h}|N{n}"] = dict(
            mean=m,
            upper95=m + Z95 * se,
            certified=bool(m + Z95 * se <= delta),
            lanes=len(v),
        )
    lane_cert = sum(v["certified"] for v in per.values()) / len(per)
    fam_cert = sum(v["certified"] for v in family.values()) / len(family)
    finite_need = [
        v["clusters_needed_power80"]
        for v in per.values()
        if v["clusters_needed_power80"] is not None
    ]
    value = dict(
        stage="R04",
        delta=delta,
        per_lane=per,
        per_family=family,
        lane_certified_share=lane_cert,
        family_certified_share=fam_cert,
        median_clusters_needed_per_lane=float(np.median(finite_need)),
        clusters_per_lane=int(np.median([v["clusters"] for v in per.values()])),
    )
    value["pass"] = True
    return value


def r05():
    import engine160 as E

    gaps = {}
    for lane in E.lanes():
        t = json.loads((EVAL159 / "models" / lane / "TRAIN159.json").read_text())[
            "models"
        ]
        for h in (2, 4, 8, 16, 32):
            rows = [t[f"w{h}_F_s{s}"]["metrics"] for s in (1595101, 1595103, 1595107)]
            gaps.setdefault(h, {})[lane] = dict(
                ce_gap=float(
                    np.mean([r["test"]["ce"] - r["train_F"]["ce"] for r in rows])
                ),
                mse_gap=float(
                    np.mean([r["test"]["mse"] - r["train_F"]["mse"] for r in rows])
                ),
                test_mse=float(np.mean([r["test"]["mse"] for r in rows])),
                cal_loss=float(np.mean([r["calibration"]["loss"] for r in rows])),
            )
    summary = {
        h: {
            k: macro({l: v[k] for l, v in g.items()})
            for k in ("ce_gap", "mse_gap", "test_mse", "cal_loss")
        }
        for h, g in gaps.items()
    }
    value = dict(
        stage="R05",
        macro_generalization=summary,
        rows_train=2048,
        monotone_mse_gap_in_width=bool(
            all(
                summary[a]["mse_gap"] <= summary[b]["mse_gap"] + 1e-9
                for a, b in ((2, 8), (8, 32))
            )
        ),
    )
    value["pass"] = True
    return value


def r06():
    import engine160 as E

    rows = []
    for lane in E.lanes():
        t = json.loads((EVAL159 / "models" / lane / "TRAIN159.json").read_text())
        for h in (8, 32):
            pilot = t["pilots"][f"K_w{h}"]
            short = float(
                np.mean(pilot["endpoints"][1]["loss"])
                - np.mean(pilot["endpoints"][0]["loss"])
            )
            m = t["models"]
            full = {
                a: float(
                    np.mean(
                        [
                            m[f"w{h}_{k}_s{s}"]["metrics"]["calibration"]["loss"]
                            for s in (1595101, 1595103, 1595107)
                        ]
                    )
                )
                for a, k in (
                    (0.0, "F"),
                    (0.25, "K025"),
                    (0.5, "K050"),
                    (0.75, "K075"),
                    (1.0, "K100"),
                )
            }
            rows.append(
                dict(
                    lane=lane,
                    width=h,
                    short_delta_1_vs_0=short,
                    full_delta_1_vs_0=full[1.0] - full[0.0],
                    full_argmin=min(full, key=full.get),
                    full_losses=full,
                )
            )
    sign = sum(
        (r["short_delta_1_vs_0"] > 0) == (r["full_delta_1_vs_0"] > 0) for r in rows
    ) / len(rows)
    rho = float(
        np.corrcoef(
            np.argsort(np.argsort([r["short_delta_1_vs_0"] for r in rows])),
            np.argsort(np.argsort([r["full_delta_1_vs_0"] for r in rows])),
        )[0, 1]
    )
    interior = sum(0 < r["full_argmin"] < 1 for r in rows)
    value = dict(
        stage="R06",
        cases=len(rows),
        endpoint_sign_agreement=sign,
        endpoint_spearman=rho,
        full_argmin_interior_cases=interior,
        full_argmin_counts={
            str(a): sum(r["full_argmin"] == a for r in rows)
            for a in (0.0, 0.25, 0.5, 0.75, 1.0)
        },
        rows=rows,
    )
    value["pass"] = True
    return value


def smallnet_logits(path, x):
    raw = Path(path).read_bytes()
    d, h, n = np.frombuffer(raw[8:20], dtype="<u4")
    w = np.frombuffer(raw[20:], dtype="<f4").astype(np.float64)
    i = 0
    w1 = w[i : i + h * d].reshape(h, d)
    i += h * d
    b1 = w[i : i + h]
    i += h
    wp = w[i : i + n * h].reshape(n, h)
    i += n * h
    bp = w[i : i + n]
    i += n
    z = np.maximum(x.astype(np.float64) @ w1.T + b1, 0)
    return z @ wp.T + bp, int(n)


def r07():
    import engine160 as E

    taus = np.exp(np.linspace(math.log(0.25), math.log(4.0), 61))
    out = {}
    for lane in E.lanes():
        a = np.load(EVAL159 / "data" / lane / "calibration.npz")
        legal = a["legal"]
        for h in (2, 4, 8, 16, 32):
            for s in (1595101, 1595103, 1595107):
                logits, n = smallnet_logits(
                    EVAL159 / "models" / lane / f"w{h}_F_s{s}.bin", a["x"]
                )
                rows = np.repeat(np.arange(len(legal)), legal.shape[1])
                cols = legal.reshape(-1)
                ok = cols >= 0
                P = np.zeros((len(legal), n))
                np.add.at(P, (rows[ok], cols[ok]), a["policy"].reshape(-1)[ok])
                P /= P.sum(1, keepdims=True)
                mask = np.zeros((len(legal), n), bool)
                mask[rows[ok], cols[ok]] = True
                best = None
                for tau in taus:
                    zl = np.where(mask, logits / tau, -np.inf)
                    zl -= zl.max(1, keepdims=True)
                    lp = zl - np.log(np.exp(zl).sum(1, keepdims=True))
                    ce = float(-(P * np.where(mask, lp, 0)).sum(1).mean())
                    if best is None or ce < best[1]:
                        best = (float(tau), ce)
                out.setdefault(h, {}).setdefault(lane, []).append(best[0])
    tau_star = {
        h: {lane: float(np.exp(np.mean(np.log(v)))) for lane, v in d.items()}
        for h, d in out.items()
    }
    value = dict(
        stage="R07",
        tau_grid=[float(taus[0]), float(taus[-1]), len(taus)],
        macro_tau_star={h: macro(v) for h, v in tau_star.items()},
        tau_star=tau_star,
        note="temperature minimizing CE to the 512-iteration search policy on calibration rows; seed geometric mean",
    )
    value["pass"] = True
    return value


def r08():
    reg = C.read(
        C.ROOT.parent
        / "quartz_origin159_compact_search_run_20261207/regime159/REGIME159.json"
    )
    raw = np.load(
        C.ROOT.parent
        / "quartz_origin159_compact_search_run_20261207/timing159/kernel/TIMING159_raw.npz"
    )
    jitter = []
    for k in raw.files:
        if k.endswith("__transposed159"):
            c = raw[k].astype(float)  # (roots, budgets, repeats)
            jitter.extend((c.max(2) / c.min(2)).reshape(-1).tolist())
    jitter = np.asarray(jitter)
    lam = {q: float(np.percentile(jitter, q) - 1) for q in (50, 90, 99, 99.9)}
    init_only = [r for r in reg["records"] if r["iterations"] == 0]
    over = [r["cpu_ns"] / r["budget_ns"] for r in init_only]
    avoided = {
        q: sum(r["cpu_ns"] < r["budget_ns"] * (1 + lam[q]) for r in init_only)
        for q in lam
    }
    all_over = np.asarray([r["cpu_ns"] / r["budget_ns"] for r in reg["records"]])
    value = dict(
        stage="R08",
        jitter_ratio_quantiles={str(q): v + 1 for q, v in lam.items()},
        jitter_samples=int(len(jitter)),
        init_only=len(init_only),
        init_only_cpu_over_budget=dict(
            median=float(np.median(over)), max=float(np.max(over))
        ),
        init_only_avoided_by_inflating_budget=dict(
            (str(q), int(v)) for q, v in avoided.items()
        ),
        all_queries_cpu_over_budget=dict(
            median=float(np.median(all_over)),
            p99=float(np.percentile(all_over, 99)),
            max=float(all_over.max()),
        ),
    )
    value["pass"] = True
    return value


NEW_CONTEXTS160 = {
    # namespace/unit/resource contract -> consumer candidates (materialized in C10)
    "cost/complete_iteration_cpu_saving/same_decisions_fixed_N128": [
        "N160-R01",
        "N160-R02",
        "N160-R03",
    ],
    "cost/clock_reads_per_search/fixed_logical_diagnostic": ["N160-R03"],
    "decision/typed_regret_difference_V_on_minus_off/equal_search_cpu": [
        "N160-R01",
        "N160-R03",
    ],
    "selection/heldout_validation_pass_share/fixed_sequence_calibration_to_test": [
        "N160-R04"
    ],
    "learning/heldout_loss_difference_w32_minus_w2/rows4096_early_stopped": [
        "N160-R05"
    ],
    "learning/selector_argmin_agreement/truncated_T10_T25": ["N160-R06"],
    "cost/paid_gpu_seconds_ratio_vs_full_grid/teacher_selection": ["N160-R06"],
    "decision/typed_regret_difference_vs_tau1/equal_logical_iterations_N8": [
        "N160-R07"
    ],
    "regime/reach_half_share/root_minimum_jitter_q90": ["N160-R08"],
    "regime/overshoot_ratio_q99/root_minimum_jitter_q90": ["N160-R08"],
    "strength/score_rate/equal_search_cpu_games": ["N160-R01", "N160-R04"],
}


def r09():
    import hashlib

    rng = np.random.default_rng(1602209)
    rho, b = 0.2, 0.25
    worst = -1.0
    for _ in range(50000):
        K = rng.integers(2, 40)
        ell = rng.normal(0, 1, K)
        s = rng.uniform(-b, b, K)
        mix = lambda v: (
            rho / K + (1 - rho) * np.exp(v - v.max()) / np.exp(v - v.max()).sum()
        )
        q, qp = mix(ell), mix(ell + s)
        worst = max(worst, float(np.sum(qp * np.log(qp / q))) - (1 - rho) * b * b / 2)

    def event_id(event):
        canonical = dict(event)
        canonical["components"] = sorted(set(canonical["components"]))
        return hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    e1 = dict(
        origin=160,
        namespace="cost",
        unit="complete_iteration_cpu_saving",
        consumer="N160-R02",
        comparison="V_on_vs_V_off",
        resource="same_decisions_fixed_N128",
        workload="test64x23",
        components=["sha:b", "sha:a", "sha:a"],
    )
    e2 = dict(reversed(list(e1.items())))
    e2["components"] = ["sha:a", "sha:b"]
    e3 = dict(e1, unit="relative_iteration_cpu_saving")  # the Origin159 kernel unit
    parent = C.read(C.P159 / "MATHHARNESS159.json")
    keys159 = set()
    for ns, units in parent["namespace_weights159"].items():
        for unit, body in units.items():
            for ctx in body.get("contexts", {}):
                keys159.add(f"{ns}/{unit}/{ctx}")
    collisions = sorted(set(NEW_CONTEXTS160) & keys159)
    registered = C.read(C.D / "MATHHARNESS160.json")["candidates"]
    covered = sorted({c for v in NEW_CONTEXTS160.values() for c in v})
    uncovered = sorted(c for c in registered if c not in covered)
    ok = (
        worst <= 1e-12
        and event_id(e1) == event_id(e2) != event_id(e3)
        and not collisions
        and set(f"N160-R0{i}" for i in range(1, 9)) <= set(covered)
    )
    value = dict(
        stage="R09",
        trials=50000,
        max_kl_excess=worst,
        bound=(1 - rho) * b * b / 2,
        event_id_order_invariant=event_id(e1) == event_id(e2),
        event_id_unit_sensitive=event_id(e1) != event_id(e3),
        contexts159=len(keys159),
        contexts160_new=len(NEW_CONTEXTS160),
        contexts_after=len(keys159) + len(NEW_CONTEXTS160),
        collisions=collisions,
        new_contexts=NEW_CONTEXTS160,
        candidates_without_context=uncovered,
    )
    value["pass"] = bool(ok)
    return value


def r10():
    """Compute forecast for the frozen C-stage design from Origin159 receipts (no new run)."""
    import gzip

    R9 = C.ROOT.parent / "quartz_origin159_compact_search_run_20261207/learning159"
    import engine160 as E

    gen_low = gen_high = ref = 0.0
    per_iter = {}
    for lane in E.lanes():
        g = C.read(R9 / "data" / lane / "GEN159.json")
        teacher = {}
        for split in ("test", "calibration", "train", "train_off"):
            with gzip.open(R9 / "data" / lane / f"{split}.rows.json.gz", "rt") as f:
                teacher[split] = sum(r["cpu_ns"] for r in json.load(f))
        allin = g["allin_cpu_ns"] / 1e9
        gen_low += allin * teacher["train"] / sum(teacher.values())
        on = g["train"]["rows"] / (
            g["test"]["rows"] + g["calibration"]["rows"] + g["train"]["rows"]
        )
        gen_high += allin * on
        with gzip.open(R9 / "reference" / f"{lane}.json.gz", "rt") as f:
            ref += json.load(f)["allin_cpu_ns"] / 1e9 * 128 / 256
        ev = C.read(R9 / "evaluation" / f"{lane}.json")
        its = np.load(R9 / "evaluation" / f"{lane}.npz")["iterations"]
        queries = int(
            np.isfinite(
                np.load(R9 / "evaluation" / f"{lane}.npz")["regret_typed"]
            ).sum()
        )
        per_iter[lane] = dict(
            cpu_s=ev["allin_cpu_ns"] / 1e9, iterations=int(its.sum()), queries=queries
        )
    tot_cpu = sum(v["cpu_s"] for v in per_iter.values())
    tot_it = sum(v["iterations"] for v in per_iter.values())
    tot_q = sum(v["queries"] for v in per_iter.values())
    # two-term model: cpu = a * queries + c * iterations, fitted across lanes (least squares, non-negative check)
    A = np.array([[v["queries"], v["iterations"]] for v in per_iter.values()], float)
    y = np.array([v["cpu_s"] for v in per_iter.values()])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    a, c = (
        (float(coef[0]), float(coef[1])) if coef.min() > 0 else (0.0, tot_cpu / tot_it)
    )

    def cost(queries, iterations):
        return a * queries + c * iterations

    lanes = len(per_iter)
    design = {
        "C02_identity_panel": (lanes * 16 * 2 * 2 * 7, lanes * 16 * (32 + 128) * 2 * 7),
        "C05_paired_timing": (lanes * 64 * 2 * 3 * 3, lanes * 64 * 2 * 3 * 3 * 128),
        "C05_equal_cpu_panel": (
            lanes * 128 * 2 * 2 * 2,
            lanes * 128 * 2 * 2 * (32 + 128),
        ),
        "C06_temperature_selection": (
            lanes * 128 * 5 * 3 * 3,
            lanes * 128 * 5 * 3 * 3 * 8,
        ),
        "C06_temperature_test": (
            lanes * 256 * 2 * 3 * 3 * 3,
            lanes * 256 * 2 * 3 * 3 * (8 + 32 + 128),
        ),
        "C07_frontier_evaluation": (
            lanes * 384 * 30 * 2,
            lanes * 384 * 30 * (32 + 128),
        ),
        "C08_regime_panel": (
            lanes * (64 * 3 * 2 + 64 * 3 * 2),
            lanes * (64 * 3 * 2 * 56 + 64 * 3 * 2 * 56),
        ),
    }
    forecast = {k: cost(*v) for k, v in design.items()}
    forecast["C03_gen2_low"] = gen_low
    forecast["C03_gen2_high"] = gen_high
    forecast["C03_refcal"] = ref
    games = C.read(
        C.ROOT.parent
        / "quartz_origin159_compact_search_run_20261207/cost159/games-20261207T200422.json"
    )
    per_game = games["cost"]["whole_command_cpu_s"] / 13248
    forecast["C09_games"] = per_game * 2 * 96 * lanes
    gpu_per_model = 792.0 / 1449
    gpu = dict(
        C04_F_sweep=2760 * gpu_per_model * (0.25 + 0.5 + 1 + 2) / 4,
        C04_G_truncated=1380 * gpu_per_model * (0.10 + 0.25) / 2,
    )
    total_high = sum(v for k, v in forecast.items() if k != "C03_gen2_low")
    total_low = sum(v for k, v in forecast.items() if k != "C03_gen2_high")
    cap = 40000.0
    value = dict(
        stage="R10",
        per_query_cpu_s=a,
        per_iteration_cpu_s=c,
        eval159_cpu_s=tot_cpu,
        eval159_iterations=tot_it,
        eval159_queries=tot_q,
        design_queries_iterations=design,
        cpu_forecast_s=forecast,
        cpu_total_low_s=total_low,
        cpu_total_high_s=total_high,
        gpu_forecast_s=gpu,
        cpu_cap_s=cap,
        note="no credit for the value-identical package V; Origin159 receipts under similar load",
    )
    value["pass"] = bool(total_high <= cap)
    return value


STAGES = {
    "R01": r01,
    "R02": r02,
    "R03": r03,
    "R04": r04,
    "R05": r05,
    "R06": r06,
    "R07": r07,
    "R08": r08,
    "R09": r09,
    "R10": r10,
}

if __name__ == "__main__":
    stage = sys.argv[1]
    out = STAGES[stage]()
    C.write(C.RUN / f"pending_stage_drafts/{stage}_CHECK.json", out)
    print(stage + "_CHECK", json.dumps(out)[:2500], flush=True)
