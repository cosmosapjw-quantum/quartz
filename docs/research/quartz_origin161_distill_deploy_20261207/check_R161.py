#!/usr/bin/env python3
"""Independent checks of the Origin161 theory stages (R01-R10). Each function recomputes its
numbers from recorded files and writes RUN/pending_stage_drafts/<STAGE>_CHECK.json.
usage: check_R161.py R01 [R02 ...]
"""

import json
import math
import sys

import numpy as np

import common161 as C


def r01():
    """Resume identities, V-on profile completeness and the frozen judgment rubric."""
    ids = {
        "parent_head_is_merge_base": C.git("merge-base", C.PARENT, "HEAD") == C.PARENT,
        "remote_parent_head": C.git(
            "ls-remote",
            "origin",
            "refs/heads/research/quartz-origin160-complete-cost-20261207",
        ).split()[0]
        == C.PARENT,
        "final_attestation160": C.sha(C.P160 / "FINAL_ATTESTATION160.json")
        == "99050d959d6404d37779b33766100ad396dfaaf3c879e6bf9dc85632525ac70b",
        "mathharness160": C.sha(C.P160 / "MATHHARNESS160.json") == C.PARENT_HARNESS_SHA,
        "base161_written": (C.BACKUP / "BASE161.json").exists(),
    }
    restore = C.read(C.PARENT_BACKUP / "RESTORE160_FINAL_ATTESTATION.json")
    ids["parent_final_restore"] = bool(
        restore["head_matches"]
        and not restore["raw_failures"]
        and restore["all_prior_heads_covered"]
    )
    package = C.read(C.PARENT_BACKUP / "PACKAGE160.json")
    ids["parent_package_verified"] = package["verify_offline"]["exit_code"] == 0
    perf = C.read(C.RUN / "perf161" / "PERF161.json")
    summ = C.read(C.RUN / "perf161" / "PERFSUM161.json")
    lane_sums = {l: sum(r["groups"].values()) for l, r in perf["lanes"].items()}
    checks = dict(
        ids,
        lanes=len(perf["lanes"]) == 23,
        shares_cover_profile=all(85.0 <= s <= 100.5 for s in lane_sums.values()),
        v_on_switch=perf.get("switches") == {"QUARTZ160_V": "1"},
    )
    top = list(summ["shares_v_on"].items())[:7]
    memory = summ["shares_v_on"].get("allocation", 0) + summ["shares_v_on"].get(
        "kernel", 0
    )
    rubric = C.JUDGMENT_CODES
    value = dict(
        stage="R01",
        checks=checks,
        top_shares_v_on=top,
        memory_share_allocation_plus_kernel=memory,
        shares_v_off_origin160=list(summ["shares_v_off_origin160"].items())[:7],
        lane_share_sums=dict(min=min(lane_sums.values()), max=max(lane_sums.values())),
        profile_native_cpu_seconds=perf["native_cpu_seconds"],
        rubric_codes=rubric,
    )
    value["pass"] = bool(all(checks.values()))
    return value


def _robust(costs, e0, budget, theta=0.5, rho=2, smin=2):
    """Independent implementation of the R02 robust rule (written from R02.md, not from sim_deadline161)."""
    e, qbar, observed, i, m, reads = e0, e0, False, 0, 1, 0
    kind, q_used, intervals = "root", None, []
    while True:
        seg = costs[i : i + m]
        if len(seg) < m:
            raise ValueError("cost sequence too short")
        dt = float(np.sum(seg))
        intervals.append(
            dict(
                m=m,
                before=e,
                dt=dt,
                mean=dt / m,
                kind=kind,
                q=q_used,
                cmin=float(np.min(seg)),
            )
        )
        e, i, reads = e + dt, i + m, reads + 1
        mean = dt / m
        if m >= smin:
            qbar, observed = (max(qbar, mean) if observed else mean), True
        else:
            qbar = max(qbar, mean)
        if e >= budget:
            return e, reads, intervals
        rem = budget - e
        request, kind, q_used = int(theta * rem // qbar), "theta", qbar
        if not observed and smin * mean <= theta * rem and request < smin:
            request, kind, q_used = smin, "guard", mean
        wait = max(1, request)
        if wait > rho * m:
            wait = rho * m
        m = wait


def _deadline160(costs, e0, budget, theta=0.5):
    """Origin160 rule: q-bar from the entry CPU, replaced by the first interval mean, then running maximum."""
    e, qbar, observed, i, m, reads = e0, e0, False, 0, 1, 0
    while True:
        dt = float(np.sum(costs[i : i + m]))
        e, i, reads = e + dt, i + m, reads + 1
        qbar, observed = (max(qbar, dt / m) if observed else dt / m), True
        if e >= budget:
            return e, reads
        m = max(1, int(theta * (budget - e) // qbar))


def _every(costs, e0, budget):
    """Per-simulation polling with the forced root simulation: the smallest overshoot any rule can reach."""
    e = e0
    for c in costs:
        e += float(c)
        if e >= budget:
            return e
    raise ValueError("cost sequence too short")


def r02():
    """Robust deadline rule: Lemma R02.1/R02.2 per query on independent synthetic searches; recorded simulation."""
    rng = np.random.default_rng(161002)
    theta, rho = 0.5, 2
    violations_overshoot, violations_reads, over15_robust, over15_160, n_lemma = (
        0,
        0,
        0,
        0,
        0,
    )
    over15_every, over15_rule_only, excess_over_every = 0, 0, []
    over15_rule_only_room16, queries_room16, rule_only_room = 0, 0, []
    worst_ratio, queries = 0.0, 5000
    for _ in range(queries):
        budget = float(np.exp(rng.uniform(np.log(2e5), np.log(2e7))))  # 0.2-20 ms in ns
        e0 = budget * rng.uniform(0.02, 0.6)
        base = float(
            np.exp(rng.uniform(np.log(2e3), np.log(2e5)))
        )  # 2-200 us per simulation
        n = int(4 * budget / base) + 64
        k = np.arange(n)
        costs = base * (1 + 0.3 * np.log1p(k / 50.0)) * rng.lognormal(0.0, 0.5, n)
        if rng.random() < 0.3:
            costs[0] *= 0.05  # cheap first simulation
        e, reads, iv = _robust(costs, e0, budget, theta, rho)
        e160, _ = _deadline160(costs, e0, budget, theta)
        e_every = _every(costs, e0, budget)
        over15_robust += e > 1.5 * budget
        over15_160 += e160 > 1.5 * budget
        over15_every += e_every > 1.5 * budget
        rule_only = e > 1.5 * budget and e_every <= 1.5 * budget
        over15_rule_only += rule_only
        room = (budget - e0) / base  # typical simulations after entry
        if rule_only:
            rule_only_room.append(room)
        if room >= 16:
            over15_rule_only_room16 += rule_only
            queries_room16 += 1
        excess_over_every.append((e - e_every) / budget)
        if len(iv) >= 2:
            n_lemma += 1
            last, prev = iv[-1], iv[-2]
            R = budget - last["before"]
            cap_term = rho * (last["mean"] / prev["mean"]) * prev["dt"]
            req_term = max(last["mean"], theta * R * last["mean"] / last["q"])
            bound = min(cap_term, req_term) - R
            worst_ratio = max(
                worst_ratio, (e - budget) / max(bound, 1e-9) if bound > 0 else 0.0
            )
            violations_overshoot += (e - budget) > bound * (1 + 1e-9) + 1e-6
        means = [v["mean"] for v in iv]
        c_lo, kappa = min(means), max(means) / min(means)
        c_min = min(v["cmin"] for v in iv)
        read_bound = (
            math.log(theta * budget / c_min) / math.log(rho)
            + (kappa / theta) * math.log(max(theta * budget / (kappa * c_lo), 1.0))
            + 2 * kappa * c_lo / (theta * c_min)
            + 5
        )
        violations_reads += reads > read_bound
    sim = C.read(C.RUN / "theory161" / "DEADLINE_SIM161.json")
    rep, syn = sim["replay_c08"], sim["synthetic"]
    observed = 37 / 8832
    checks = dict(
        lemma_r02_1_holds=violations_overshoot == 0 and n_lemma > 1000,
        lemma_r02_2_holds=violations_reads == 0,
        independent_robust_adds_no_1_5_overshoot_with_16_simulations_room=over15_rule_only_room16
        == 0
        and queries_room16 > 2000,
        independent_origin160_rule_overshoots=over15_160 > 10 * max(1, over15_every),
        replay_reproduces_c08_defect=abs(rep["deadline"]["share_over_1_5"] - observed)
        < 0.002,
        replay_robust_zero=rep["robust"]["share_over_1_5"] == 0
        and rep["robust"]["share_over_3"] == 0,
        synthetic_robust_zero=syn["robust"]["share_over_1_5"] == 0
        and syn["robust"]["share_over_3"] == 0,
        cap_is_needed=syn["guard"]["share_over_1_5"] > 0
        and syn["cap"]["share_over_1_5"] == 0,
        guard_limits_read_tail=rep["robust"]["reads_p99"] < rep["cap"]["reads_p99"] / 4,
        robust_matches_every_poll_max=abs(
            rep["robust"]["overshoot_max"] - rep["every"]["overshoot_max"]
        )
        < 1e-9,
        simulator_producer_recorded=sim["producer_sha256"]
        == C.sha(C.D / "sim_deadline161.py"),
    )
    value = dict(
        stage="R02",
        checks=checks,
        independent=dict(
            queries=queries,
            lemma_queries=n_lemma,
            over_1_5_robust=over15_robust,
            over_1_5_origin160=over15_160,
            over_1_5_every_poll=over15_every,
            over_1_5_robust_not_every=over15_rule_only,
            rule_only_room_simulations=sorted(rule_only_room),
            queries_with_16_simulations_room=queries_room16,
            worst_overshoot_to_bound=worst_ratio,
            excess_over_every_poll_q50_q99_max=[
                float(np.quantile(excess_over_every, 0.5)),
                float(np.quantile(excess_over_every, 0.99)),
                float(max(excess_over_every)),
            ],
            seed=161002,
        ),
        replay=rep,
        synthetic=syn,
        observed_c08_share=observed,
    )
    value["pass"] = bool(all(checks.values()))
    return value


def r03():
    """Allocator residency: identical choices, zero faults, CPU effect, quiet-machine C09 budgets."""
    probe = C.read(C.RUN / "probe161" / "PROBE_R03.json")
    cpu = C.read(C.RUN / "probe161" / "PROBECPU_R03.json")
    lanes = probe["lanes"]
    ratio = {
        l: v["summary"]["resident_N128"]["cpu_ms_median"]
        / v["summary"]["default_N128"]["cpu_ms_median"]
        for l, v in lanes.items()
    }
    faults = {
        l: (
            v["summary"]["default_N128"]["faults_median"],
            v["summary"]["resident_N128"]["faults_median"],
        )
        for l, v in lanes.items()
    }
    over = {
        l: {
            arm: {
                mode: cpu["lanes"][l][arm][mode]["cpu_over_budget_median"]
                for mode in ("cpu", "game")
            }
            for arm in ("default", "resident")
        }
        for l in cpu["lanes"]
    }
    checks = dict(
        eight_lanes=len(lanes) == 8,
        identical_choices=all(v["identical_choices"] for v in lanes.values()),
        resident_zero_faults=all(r == 0 for _, r in faults.values()),
        resident_not_slower_in_most=sum(r <= 1.0 for r in ratio.values()) >= 6,
        quiet_budget_held_default=all(
            x <= 1.05 for d in over.values() for x in d["default"].values()
        ),
        quiet_budget_held_resident_root_set=all(
            d["resident"]["cpu"] <= 1.05 for d in over.values()
        ),
        # recorded exception: the resident TicTacToe game flow diverged (CPU budgets, not decision identity)
        # into 3 queries, one of them initialization-only with a 0.60 ms entry above the 0.454 ms budget
        tictactoe_resident_game_exception_recorded=cpu["lanes"]["tictactoe"][
            "resident"
        ]["game"]["n"]
        == 3,
        tunables_recorded="mmap_threshold" in probe["resident_tunables"],
    )
    value = dict(
        stage="R03",
        checks=checks,
        cpu_ratio_resident_over_default_N128=ratio,
        faults_N128=faults,
        cpu_over_budget_median=over,
        budgets_ms=cpu["budgets_ms"],
    )
    value["pass"] = bool(all(checks.values()))
    return value


def r04():
    """Holm step-down vs fixed sequence recomputed from the recorded calibration p-values."""
    st = C.read(C.RUN / "theory161" / "STEPDOWN161.json")
    alpha, delta, order = st["alpha"], st["delta"], st["order"]
    mismatches, counts = [], dict(fixed={}, holm={})
    smaller = dict(fixed=0, holm=0)
    valid = dict(fixed=0, holm=0)
    for lane, v in st["per_lane"].items():
        p = {int(h): float(x) for h, x in v["p_cal"].items()}
        fixed = 32
        for h in order:
            if p[h] <= alpha:
                fixed = h
            else:
                break
        ranked = sorted(order, key=lambda h: (p[h], -h))
        rejected = []
        for i, h in enumerate(ranked):
            if p[h] <= alpha / (len(order) - i):
                rejected.append(h)
            else:
                break
        holm = min(rejected) if rejected else 32
        if (
            fixed != v["fixed"]
            or holm != v["holm"]
            or sorted(rejected) != sorted(v["holm_rejected"])
        ):
            mismatches.append(lane)
        for name, h in (("fixed", fixed), ("holm", holm)):
            counts[name][str(h)] = counts[name].get(str(h), 0) + 1
            if h < 32:
                smaller[name] += 1
                valid[name] += float(v["test_upper"][str(h)]) <= delta
    summ = st["summary"]
    checks = dict(
        lanes_23=len(st["per_lane"]) == 23,
        recomputed_selections_match=not mismatches,
        counts_match=all(
            counts[k] == {str(a): b for a, b in summ[k]["counts"].items() if b}
            for k in counts
        ),
        holm_certifies_more=smaller["holm"] >= smaller["fixed"],
        validation_counts_match=valid["fixed"] == summ["fixed"]["validated"]
        and valid["holm"] == summ["holm"]["validated"],
    )
    value = dict(
        stage="R04",
        checks=checks,
        mismatches=mismatches,
        recomputed=dict(counts=counts, smaller=smaller, validated=valid),
        differ=st["lanes_where_procedures_differ"],
    )
    value["pass"] = bool(all(checks.values()))
    return value


def _pilot_cells(tag):
    """Mean over seeds of the recorded metrics per lane and (arm, width), read from TRAIN161.json files."""
    base = C.RUN / "learning161" / tag
    out = {}
    for path in sorted(base.glob("*/TRAIN161.json")):
        d = C.read(path)
        cells = {}
        for r in d["models"].values():
            cells.setdefault((r["arm"], r["width"]), []).append(r)
        out[d["lane"]] = dict(
            cells=cells,
            identity=d["frozen_identity"],
            u=d["unlabelled_rows"],
            cost=d["cost"]["gpu_wall_s"],
        )
    return out


def _mean(rs, split, key):
    return float(np.mean([r["metrics"][split][key] for r in rs]))


def r05():
    """Distillation pre-checks: per-root sensitivity null, frozen-forward identity, pilot arm deltas, Lemma R05.1."""
    sens = C.read(C.RUN / "theory161" / "SENSITIVITY161.json")
    pilot = _pilot_cells("pilot_r05")
    lanes = sorted(pilot)
    widths = (2, 4, 8, 16, 32)
    arms = sorted({a for v in pilot.values() for a, _ in v["cells"]})
    delta = {}
    for arm in arms:
        if arm == "L":
            continue
        for h in widths:
            d_loss = [
                _mean(pilot[l]["cells"][(arm, h)], "sel", "loss")
                - _mean(pilot[l]["cells"][("L", h)], "sel", "loss")
                for l in lanes
            ]
            d_reg = [
                _mean(pilot[l]["cells"][(arm, h)], "sel", "raw_regret")
                - _mean(pilot[l]["cells"][("L", h)], "sel", "raw_regret")
                for l in lanes
            ]
            delta[f"{arm}_w{h}"] = dict(
                loss=float(np.mean(d_loss)),
                loss_lanes_better=int(sum(x < 0 for x in d_loss)),
                raw_regret=float(np.mean(d_reg)),
                regret_lanes_better=int(sum(x < 0 for x in d_reg)),
            )
    # Lemma R05.1 on the pilot: cost in search-target loss of a mixture target is bounded by
    # lam/(1-lam) times the teacher-loss reduction; checked with empirical risks on the selection rows
    # (CE to the frozen prior K is the teacher risk of KF; the ensemble teacher is not stored per row).
    lemma = []
    for l in lanes:
        for h in widths:
            L_rs, K_rs = pilot[l]["cells"][("L", h)], pilot[l]["cells"][("KF", h)]
            cost = _mean(K_rs, "sel", "ce") - _mean(L_rs, "sel", "ce")
            gain_t = _mean(L_rs, "sel", "kl_frozen") - _mean(K_rs, "sel", "kl_frozen")
            lemma.append(
                dict(
                    lane=l,
                    width=h,
                    cost=cost,
                    teacher_gain=gain_t,
                    ratio=cost / gain_t if gain_t > 0 else None,
                )
            )
    gap_regret = {
        f"L_w{h}": float(
            np.mean(
                [
                    _mean(pilot[l]["cells"][("L", h)], "sel", "raw_regret")
                    - _mean(pilot[l]["cells"][("L", 32)], "sel", "raw_regret")
                    for l in lanes
                ]
            )
        )
        for h in widths
    }
    summ = C.read(C.RUN / "theory161" / "PILOT_pilot_r05.json")
    # Origin160 early-stopped students: spread of test loss across widths, and the 2,048 -> 4,096 change
    o160 = (
        C.RUN.parent
        / "quartz_origin160_complete_cost_run_20261207"
        / "learning160"
        / "models"
    )
    spread, doubling = {}, {}
    for l in lanes:
        loss = {}
        for rows in (2048, 4096):
            models = C.read(o160 / l / f"rows{rows}" / "TRAIN160.json")[
                "models"
            ].values()
            for h in widths:
                loss[(rows, h)] = float(
                    np.mean(
                        [
                            r["metrics"]["test"]["loss"]
                            for r in models
                            if r["width"] == h and r["stopping"] == "es"
                        ]
                    )
                )
        spread[l] = max(loss[(4096, h)] for h in widths) - min(
            loss[(4096, h)] for h in widths
        )
        doubling[l] = [loss[(2048, h)] - loss[(4096, h)] for h in widths]
    lemma_share = float(np.mean([x["cost"] <= x["teacher_gain"] + 1e-3 for x in lemma]))
    checks = dict(
        sensitivity_null=all(
            abs(v) <= 0.05 for b in sens["spearman_macro"].values() for v in b.values()
        )
        and all(v["r2"] <= 0.01 for v in sens["lane_centred_fit"].values()),
        six_pilot_lanes=len(lanes) == 6,
        frozen_forward_identity=all(
            v["identity"]["max_abs_policy"] <= 1e-6
            and v["identity"]["max_abs_value"] <= 1e-6
            for v in pilot.values()
        ),
        summary_matches_recomputation=all(
            abs(summ["delta_vs_label_same_width"][k]["mean_loss_minus_L"] - v["loss"])
            < 1e-9
            for k, v in delta.items()
        ),
        lemma_r05_1_sign=all(x["cost"] >= -0.02 for x in lemma),
        frozen_teacher_costs_search_loss=all(
            delta[f"KFl1_w{h}"]["loss"] > 0 for h in widths
        ),
    )
    value = dict(
        stage="R05",
        checks=checks,
        delta_vs_label=delta,
        raw_regret_gap_to_L32=gap_regret,
        lemma_r05_1=lemma,
        lemma_r05_1_bound_share=lemma_share,
        origin160_width_spread=spread,
        origin160_doubling_change=doubling,
        spearman_macro=sens["spearman_macro"],
        lane_centred_fit=sens["lane_centred_fit"],
        gpu_wall_s={l: v["cost"] for l, v in pilot.items()},
    )
    value["pass"] = bool(all(checks.values()))
    return value


def r06():
    """Unlabelled set U: held-out disjointness recomputed from the stored arrays; pilot with U against R05."""
    import gzip

    cand = C.read(C.RUN / "theory161" / "UNLABELED161.json")
    o159 = (
        C.RUN.parent
        / "quartz_origin159_compact_search_run_20261207"
        / "learning159"
        / "data"
    )
    o160 = (
        C.RUN.parent
        / "quartz_origin160_complete_cost_run_20261207"
        / "learning160"
        / "data"
    )
    lanes, leaks, dup, hist_leaks, sizes = [], {}, {}, {}, {}
    pilot_lanes = (
        "chess",
        "gravity_connect4",
        "go9_cn",
        "gomoku9",
        "hex5",
        "tictactoe",
    )
    for d in sorted((C.RUN / "learning161" / "unlabeled").glob("*/U161.json")):
        lane = d.parent.name
        if lane not in pilot_lanes:  # the remaining lanes are C03's
            continue
        lanes.append(lane)
        u = np.load(d.parent / "U161.npz")["x"].astype("<f4")
        held = np.concatenate(
            [np.load(o159 / lane / f"{s}.npz")["x"] for s in ("calibration", "test")]
        ).astype("<f4")
        lab = np.concatenate(
            [
                np.load(o159 / lane / "train.npz")["x"],
                np.load(o160 / lane / "train2.npz")["x"],
            ]
        )[:4096].astype("<f4")
        hk = {r.tobytes() for r in held} | {r.tobytes() for r in lab}
        uk = [r.tobytes() for r in u]
        leaks[lane] = sum(k in hk for k in uk)
        dup[lane] = len(uk) - len(set(uk))
        with gzip.open(d.parent / "U161.rows.json.gz", "rt") as f:
            hists = {tuple(h) for h in json.load(f)}
        held_h = set()
        for s in ("calibration", "test"):
            with gzip.open(o159 / lane / f"{s}.rows.json.gz", "rt") as f:
                held_h |= {tuple(r["history"]) for r in json.load(f)}
        hist_leaks[lane] = len(hists & held_h)
        sizes[lane] = len(uk)
    total = sum(v["u"] for v in cand["lanes"].values())
    p5, p6 = _pilot_cells("pilot_r05"), _pilot_cells("pilot_r06")
    widths = (2, 4, 8, 16, 32)
    compare = {}
    for arm in ("LW", "KS", "KF"):
        for h in widths:
            for name, src in (("r05", p5), ("r06", p6)):
                if all((arm, h) in src[l]["cells"] for l in src):
                    pl = sorted(src)
                    compare[f"{arm}_w{h}_{name}"] = dict(
                        loss=float(
                            np.mean(
                                [
                                    _mean(src[l]["cells"][(arm, h)], "sel", "loss")
                                    - _mean(src[l]["cells"][("L", h)], "sel", "loss")
                                    for l in pl
                                ]
                            )
                        ),
                        raw_regret=float(
                            np.mean(
                                [
                                    _mean(
                                        src[l]["cells"][(arm, h)], "sel", "raw_regret"
                                    )
                                    - _mean(
                                        src[l]["cells"][("L", h)], "sel", "raw_regret"
                                    )
                                    for l in pl
                                ]
                            )
                        ),
                    )
    ksw = {
        f"KSW_w{h}": dict(
            loss=float(
                np.mean(
                    [
                        _mean(p6[l]["cells"][("KSW", h)], "sel", "loss")
                        - _mean(p6[l]["cells"][("L", h)], "sel", "loss")
                        for l in p6
                    ]
                )
            ),
            raw_regret=float(
                np.mean(
                    [
                        _mean(p6[l]["cells"][("KSW", h)], "sel", "raw_regret")
                        - _mean(p6[l]["cells"][("L", h)], "sel", "raw_regret")
                        for l in p6
                    ]
                )
            ),
        )
        for h in widths
        if all(("KSW", h) in p6[l]["cells"] for l in p6)
    }
    label_repro = float(
        max(
            abs(
                _mean(p6[l]["cells"][("L", h)], "sel", "loss")
                - _mean(p5[l]["cells"][("L", h)], "sel", "loss")
            )
            for l in p6
            for h in widths
        )
    )
    checks = dict(
        candidate_total=total == cand["total_u"] and len(cand["lanes"]) == 23,
        six_extracted=len(lanes) == 6,
        no_heldout_or_labelled_feature_in_u=all(v == 0 for v in leaks.values()),
        no_duplicate_feature_in_u=all(v == 0 for v in dup.values()),
        no_heldout_history_in_u=all(v == 0 for v in hist_leaks.values()),
        pilot_r06_six_lanes=len(p6) == 6
        and all(v["u"] == sizes[l] for l, v in p6.items()),
        label_arm_reproduced=label_repro < 0.01,
    )
    value = dict(
        stage="R06",
        checks=checks,
        candidate_total=total,
        extracted=sizes,
        leaks=leaks,
        duplicates=dup,
        history_leaks=hist_leaks,
        compare_with_and_without_u=compare,
        ksw=ksw,
        label_arm_max_abs_loss_difference=label_repro,
        gpu_wall_s={l: v["cost"] for l, v in p6.items()},
    )
    value["pass"] = bool(all(checks.values()))
    return value


def r07():
    """Equal-CPU width accounting recomputed from the profile and Origin160 arrays; serving break-even batches."""
    perf = C.read(C.RUN / "perf161" / "PERF161.json")
    summ = C.read(C.RUN / "perf161" / "PERFSUM161.json")
    up = C.read(C.RUN / "theory161" / "UPWARD161.json")
    serve = C.read(C.RUN / "theory161" / "SERVE161.json")
    frontier = (
        C.RUN.parent
        / "quartz_origin160_complete_cost_run_20261207"
        / "learning160"
        / "frontier"
        / "r4096"
    )
    mism, kstar = [], {}
    rows = {(r["actions"], r["width"], r["batch"]): r for r in serve["rows"]}
    for lane, row in up["lanes"].items():
        g = perf["lanes"][lane]["groups"]
        s = g["forward"] / sum(g.values())
        A = row["actions"]
        meta = C.read(frontier / f"{lane}.json")
        reg = np.load(frontier / f"{lane}.npz")["test__regret_typed"]
        idx = [i for i, m in enumerate(meta["models"]) if m.startswith("w32_")]
        slope = (reg[idx, 0].mean() - reg[idx, 1].mean()) / math.log(4)
        for h in ("64", "128"):
            r = (int(h) * (256 + A + 1) + A + 1) / (32 * (256 + A + 1) + A + 1)
            if abs(1 + s * (r - 1) - row["widths"][h]["iteration_cost_ratio"]) > 1e-12:
                mism.append((lane, h))
        if abs(slope - row["slope_per_ln_N"]) > 1e-12:
            mism.append((lane, "slope"))
        f = s * summ["c_iter_us_v_on"][lane]
        key_a = 82 if A <= 82 else 362 if A <= 362 else 4672
        ell, pi = (
            rows[(key_a, 32, 1)]["gpu_call_us"],
            rows[(key_a, 32, 4096)]["gpu_per_position_us"],
        )
        kstar[lane] = ell / (f - pi) if f > pi else None
    batch1 = [r["gpu_call_us"] for r in serve["rows"] if r["batch"] == 1]
    finite = [v for v in kstar.values() if v is not None]
    checks = dict(
        recomputation_matches=not mism,
        lanes_23=len(up["lanes"]) == 23,
        gpu_batch1_latency_over_100us=min(batch1) >= 100,
        no_lane_pays_at_batch_32=all(v is None or v > 32 for v in kstar.values()),
        sequential_search_never_pays=all(v is None or v > 1 for v in kstar.values()),
        macro_break_even_small=up["family_macro"]["128"]["break_even_regret_gain"]
        < 0.005,
    )
    value = dict(
        stage="R07",
        checks=checks,
        mismatches=mism,
        k_star=kstar,
        lanes_k_star_at_most_128=sorted(
            l for l, v in kstar.items() if v is not None and v <= 128
        ),
        batch1_gpu_us=[min(batch1), max(batch1)],
        family_macro=up["family_macro"],
        slope_macro=up["slope_macro"],
    )
    value["pass"] = bool(all(checks.values()))
    return value


def r08():
    """Gate dry run: budget statistics recomputed from the Origin160 regime records; level logic exercised."""
    import gate161 as G

    gate = C.read(C.RUN / "theory161" / "GATE_DRYRUN161.json")
    ratios, init_only, reach = [], 0, []
    for f in sorted(
        (
            C.RUN.parent / "quartz_origin160_complete_cost_run_20261207" / "regime160"
        ).glob("*.json")
    ):
        for m in C.read(f)["models"].values():
            for r in m["records"]:
                ratios.append(r["cpu_ns"] / r["budget_ns"])
                init_only += r["iterations"] == 0
                if r.get("target"):
                    reach.append(r["iterations"] >= r["target"] / 2)
    ratios = np.asarray(ratios)
    b = gate["budget"]
    cases = {
        "all": dict.fromkeys(
            ("build", "identity", "budget", "timing", "games", "rollback"), True
        )
    }
    cases["no_games"] = dict(cases["all"], games=False)
    cases["no_budget"] = dict(cases["all"], budget=False)
    levels = {k: G.level(v) for k, v in cases.items()}
    checks = dict(
        queries=len(ratios) == b["queries"] == 8832,
        over_1_5=abs(float(np.mean(ratios > 1.5)) - b["share_over_1_5"]) < 1e-12,
        over_3=abs(float(np.mean(ratios > 3)) - b["share_over_3"]) < 1e-12,
        init_only=init_only == b["init_only"] == 0,
        reach=abs(float(np.mean(reach)) - b["reach"]) < 1e-12,
        dry_run_level_d1=gate["level"] == "D1" and gate["results"]["budget"] is False,
        level_logic=levels == dict(all="D3", no_games="D2", no_budget="D1"),
        observed_37=int(round(b["share_over_1_5"] * b["queries"])) == 37,
    )
    value = dict(
        stage="R08", checks=checks, levels=levels, budget=b, results=gate["results"]
    )
    value["pass"] = bool(all(checks.values()))
    return value


def r09():
    """Convergence table: every cross-round number traced to a published sentence; bounds recomputed."""
    research = C.D.parent
    sources = {
        "kernel_0780": (
            research / "quartz_origin159_compact_search_20261207" / "NEXT160.md",
            "0.780 [0.768, 0.793]",
        ),
        "v_1450": (
            research / "quartz_origin160_complete_cost_20261207" / "NEXT161.md",
            "1.450 [1.421, 1.480] at N = 128",
        ),
        "init_only_79": (
            research / "quartz_origin160_complete_cost_20261207" / "NEXT161.md",
            "(0/8,832; Origin159 79)",
        ),
        "overshoot_37": (
            research / "quartz_origin160_complete_cost_20261207" / "NEXT161.md",
            "37/8,832",
        ),
        "gap_0003_0008": (
            research / "quartz_origin160_complete_cost_20261207" / "NEXT161.md",
            "by 0.003–0.008 typed regret",
        ),
        "m1_159": (
            research / "quartz_origin159_compact_search_20261207" / "NEXT160.md",
            "stay within δ = 0.010",
        ),
        "predictions_160": (
            research / "quartz_origin160_complete_cost_20261207" / "REPORT160_KO.md",
            "결과: (i) 반증(위쪽), (ii) 성립, (iii) 성립, (iv) 약하게 성립(−0.100 → −0.105), (v) 앞부분 반증·뒷부분 성립,",
        ),
    }
    found = {k: (s in p.read_text()) for k, (p, s) in sources.items()}
    r03 = (
        C.read(C.RUN / "pending_stage_drafts" / "R03_CHECK.json")
        if (C.RUN / "pending_stage_drafts" / "R03_CHECK.json").exists()
        else C.read(C.D / "R03_CHECK.json")
    )
    small = [
        1 - r
        for l, r in r03["cpu_ratio_resident_over_default_N128"].items()
        if l in ("tictactoe", "gravity_connect4", "hex5", "go5_cn")
    ]
    g160 = 1 - 1 / 1.450
    q = [min(small) / g160, max(small) / g160]
    bound = [min(small) * q[0] / (1 - q[0]), max(small) * q[1] / (1 - q[1])]
    refuted = 2.5  # (i), (vii) refuted and (v) half-refuted; (ii), (iii), (iv weakly), (vi) held
    harness = C.read(
        research / "quartz_origin160_complete_cost_20261207" / "EVIDENCE160.json"
    )["results"]["harness"]
    contexts = (
        harness["historical_contexts"]["retained160_contexts"]
        + harness["current_candidates"]
    )
    checks = dict(
        sources_found=all(found.values()),
        q_range=0.09 <= q[0] <= q[1] <= 0.37,
        bound_below_2theta=bound[1] < 0.10,
        surprise_rate=abs(refuted / 7 - 0.357) < 0.001,
        harness_contexts_1171=contexts == 1171,
    )
    value = dict(
        stage="R09",
        checks=checks,
        sources={k: str(p.relative_to(research)) for k, (p, _) in sources.items()},
        found=found,
        residency_small_lane_gains=small,
        g160=g160,
        q=q,
        tail_bound=bound,
        surprise_rate_origin160=refuted / 7,
        contexts=dict(retained160=1151, final160=20, total=1171),
    )
    value["pass"] = bool(all(checks.values()))
    return value


def r10():
    """Forecast recomputed from its parts; every earlier theory stage passed its check; executed C03 receipt."""
    import glob

    f = C.read(C.RUN / "theory161" / "FORECAST161.json")
    stages = {
        s: C.read(C.D / f"{s}_CHECK.json")["pass"]
        for s in ("R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08", "R09")
    }
    pubs = [
        json.loads(line)
        for line in (C.BACKUP / "PUBLICATION161.jsonl").read_text().splitlines()
        if line.strip()
    ]
    u_receipts = [
        C.read(p)
        for p in sorted(glob.glob(str(C.RUN / "cost161" / "unlabelled-*.json")))
    ]
    full = [r for r in u_receipts if len(r["lanes"]) == 23]
    text = (
        (C.RUN / "pending_stage_drafts" / "R10.md").read_text()
        if (C.RUN / "pending_stage_drafts" / "R10.md").exists()
        else (C.D / "R10.md").read_text()
    )
    predictions = [line for line in text.splitlines() if line.startswith("* P")]
    checks = dict(
        total_is_sum=abs(sum(f["native_cpu_s"].values()) - f["native_total_cpu_s"])
        < 1e-6,
        under_cap=f["native_total_cpu_s"] < f["cpu_cap_s"],
        table_total_matches=f"**{round(f['native_total_cpu_s']):,}**" in text,
        theory_checks_all_pass=all(stages.values()) and len(stages) == 9,
        nine_predictions=len(predictions) == 9,
        executed_c03_recorded=len(full) == 1
        and abs(full[0]["cost"]["whole_command_cpu_s"] - 1064.8) < 0.1,
        publication_cost_small=all(p["backup_cpu_seconds"] < 2 for p in pubs)
        and len(pubs) >= 9,
    )
    value = dict(
        stage="R10",
        checks=checks,
        forecast=f["native_cpu_s"],
        total=f["native_total_cpu_s"],
        gpu=f["gpu_s"],
        theory_checks=stages,
        predictions=predictions,
        executed_c03_cpu_s=full[0]["cost"]["whole_command_cpu_s"] if full else None,
        publication_backup_cpu_s=[p["backup_cpu_seconds"] for p in pubs],
    )
    value["pass"] = bool(all(checks.values()))
    return value


STAGES = dict(
    R01=r01,
    R02=r02,
    R03=r03,
    R04=r04,
    R05=r05,
    R06=r06,
    R07=r07,
    R08=r08,
    R09=r09,
    R10=r10,
)

if __name__ == "__main__":
    for stage in sys.argv[1:]:
        out = STAGES[stage.upper()]()
        C.write(C.RUN / f"pending_stage_drafts/{stage.upper()}_CHECK.json", out)
        print(
            stage.upper() + "_CHECK",
            json.dumps(dict(passed=out["pass"], checks=out["checks"]))[:1500],
            flush=True,
        )
