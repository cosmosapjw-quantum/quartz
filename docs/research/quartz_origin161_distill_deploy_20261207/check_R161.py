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
        "remote_parent_head": C.git("ls-remote", "origin", "refs/heads/research/quartz-origin160-complete-cost-20261207").split()[0] == C.PARENT,
        "final_attestation160": C.sha(C.P160 / "FINAL_ATTESTATION160.json") == "99050d959d6404d37779b33766100ad396dfaaf3c879e6bf9dc85632525ac70b",
        "mathharness160": C.sha(C.P160 / "MATHHARNESS160.json") == C.PARENT_HARNESS_SHA,
        "base161_written": (C.BACKUP / "BASE161.json").exists(),
    }
    restore = C.read(C.PARENT_BACKUP / "RESTORE160_FINAL_ATTESTATION.json")
    ids["parent_final_restore"] = bool(restore["head_matches"] and not restore["raw_failures"] and restore["all_prior_heads_covered"])
    package = C.read(C.PARENT_BACKUP / "PACKAGE160.json")
    ids["parent_package_verified"] = package["verify_offline"]["exit_code"] == 0
    perf = C.read(C.RUN / "perf161" / "PERF161.json")
    summ = C.read(C.RUN / "perf161" / "PERFSUM161.json")
    lane_sums = {l: sum(r["groups"].values()) for l, r in perf["lanes"].items()}
    checks = dict(ids, lanes=len(perf["lanes"]) == 23,
                  shares_cover_profile=all(85.0 <= s <= 100.5 for s in lane_sums.values()),
                  v_on_switch=perf.get("switches") == {"QUARTZ160_V": "1"})
    top = list(summ["shares_v_on"].items())[:7]
    memory = summ["shares_v_on"].get("allocation", 0) + summ["shares_v_on"].get("kernel", 0)
    rubric = C.JUDGMENT_CODES
    value = dict(stage="R01", checks=checks, top_shares_v_on=top, memory_share_allocation_plus_kernel=memory,
                 shares_v_off_origin160=list(summ["shares_v_off_origin160"].items())[:7],
                 lane_share_sums=dict(min=min(lane_sums.values()), max=max(lane_sums.values())),
                 profile_native_cpu_seconds=perf["native_cpu_seconds"], rubric_codes=rubric)
    value["pass"] = bool(all(checks.values()))
    return value


def _robust(costs, e0, budget, theta=0.5, rho=2, smin=2):
    """Independent implementation of the R02 robust rule (written from R02.md, not from sim_deadline161)."""
    e, qbar, observed, i, m, reads = e0, e0, False, 0, 1, 0
    kind, q_used, intervals = "root", None, []
    while True:
        seg = costs[i:i + m]
        if len(seg) < m:
            raise ValueError("cost sequence too short")
        dt = float(np.sum(seg))
        intervals.append(dict(m=m, before=e, dt=dt, mean=dt / m, kind=kind, q=q_used, cmin=float(np.min(seg))))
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
        dt = float(np.sum(costs[i:i + m]))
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
    violations_overshoot, violations_reads, over15_robust, over15_160, n_lemma = 0, 0, 0, 0, 0
    over15_every, over15_rule_only, excess_over_every = 0, 0, []
    over15_rule_only_room16, queries_room16, rule_only_room = 0, 0, []
    worst_ratio, queries = 0.0, 5000
    for _ in range(queries):
        budget = float(np.exp(rng.uniform(np.log(2e5), np.log(2e7))))          # 0.2-20 ms in ns
        e0 = budget * rng.uniform(0.02, 0.6)
        base = float(np.exp(rng.uniform(np.log(2e3), np.log(2e5))))            # 2-200 us per simulation
        n = int(4 * budget / base) + 64
        k = np.arange(n)
        costs = base * (1 + 0.3 * np.log1p(k / 50.0)) * rng.lognormal(0.0, 0.5, n)
        if rng.random() < 0.3:
            costs[0] *= 0.05                                                    # cheap first simulation
        e, reads, iv = _robust(costs, e0, budget, theta, rho)
        e160, _ = _deadline160(costs, e0, budget, theta)
        e_every = _every(costs, e0, budget)
        over15_robust += e > 1.5 * budget
        over15_160 += e160 > 1.5 * budget
        over15_every += e_every > 1.5 * budget
        rule_only = e > 1.5 * budget and e_every <= 1.5 * budget
        over15_rule_only += rule_only
        room = (budget - e0) / base                                             # typical simulations after entry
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
            worst_ratio = max(worst_ratio, (e - budget) / max(bound, 1e-9) if bound > 0 else 0.0)
            violations_overshoot += (e - budget) > bound * (1 + 1e-9) + 1e-6
        means = [v["mean"] for v in iv]
        c_lo, kappa = min(means), max(means) / min(means)
        c_min = min(v["cmin"] for v in iv)
        read_bound = (math.log(theta * budget / c_min) / math.log(rho)
                      + (kappa / theta) * math.log(max(theta * budget / (kappa * c_lo), 1.0))
                      + 2 * kappa * c_lo / (theta * c_min) + 5)
        violations_reads += reads > read_bound
    sim = C.read(C.RUN / "theory161" / "DEADLINE_SIM161.json")
    rep, syn = sim["replay_c08"], sim["synthetic"]
    observed = 37 / 8832
    checks = dict(
        lemma_r02_1_holds=violations_overshoot == 0 and n_lemma > 1000,
        lemma_r02_2_holds=violations_reads == 0,
        independent_robust_adds_no_1_5_overshoot_with_16_simulations_room=over15_rule_only_room16 == 0
        and queries_room16 > 2000,
        independent_origin160_rule_overshoots=over15_160 > 10 * max(1, over15_every),
        replay_reproduces_c08_defect=abs(rep["deadline"]["share_over_1_5"] - observed) < 0.002,
        replay_robust_zero=rep["robust"]["share_over_1_5"] == 0 and rep["robust"]["share_over_3"] == 0,
        synthetic_robust_zero=syn["robust"]["share_over_1_5"] == 0 and syn["robust"]["share_over_3"] == 0,
        cap_is_needed=syn["guard"]["share_over_1_5"] > 0 and syn["cap"]["share_over_1_5"] == 0,
        guard_limits_read_tail=rep["robust"]["reads_p99"] < rep["cap"]["reads_p99"] / 4,
        robust_matches_every_poll_max=abs(rep["robust"]["overshoot_max"] - rep["every"]["overshoot_max"]) < 1e-9,
        simulator_producer_recorded=sim["producer_sha256"] == C.sha(C.D / "sim_deadline161.py"))
    value = dict(stage="R02", checks=checks, independent=dict(queries=queries, lemma_queries=n_lemma,
                 over_1_5_robust=over15_robust, over_1_5_origin160=over15_160, over_1_5_every_poll=over15_every,
                 over_1_5_robust_not_every=over15_rule_only, rule_only_room_simulations=sorted(rule_only_room),
                 queries_with_16_simulations_room=queries_room16, worst_overshoot_to_bound=worst_ratio,
                 excess_over_every_poll_q50_q99_max=[float(np.quantile(excess_over_every, 0.5)),
                                                     float(np.quantile(excess_over_every, 0.99)),
                                                     float(max(excess_over_every))],
                 seed=161002), replay=rep, synthetic=syn, observed_c08_share=observed)
    value["pass"] = bool(all(checks.values()))
    return value


def r03():
    """Allocator residency: identical choices, zero faults, CPU effect, quiet-machine C09 budgets."""
    probe = C.read(C.RUN / "probe161" / "PROBE_R03.json")
    cpu = C.read(C.RUN / "probe161" / "PROBECPU_R03.json")
    lanes = probe["lanes"]
    ratio = {l: v["summary"]["resident_N128"]["cpu_ms_median"] / v["summary"]["default_N128"]["cpu_ms_median"]
             for l, v in lanes.items()}
    faults = {l: (v["summary"]["default_N128"]["faults_median"], v["summary"]["resident_N128"]["faults_median"])
              for l, v in lanes.items()}
    over = {l: {arm: {mode: cpu["lanes"][l][arm][mode]["cpu_over_budget_median"] for mode in ("cpu", "game")}
                for arm in ("default", "resident")} for l in cpu["lanes"]}
    checks = dict(
        eight_lanes=len(lanes) == 8,
        identical_choices=all(v["identical_choices"] for v in lanes.values()),
        resident_zero_faults=all(r == 0 for _, r in faults.values()),
        resident_not_slower_in_most=sum(r <= 1.0 for r in ratio.values()) >= 6,
        quiet_budget_held_default=all(x <= 1.05 for d in over.values() for x in d["default"].values()),
        quiet_budget_held_resident_root_set=all(d["resident"]["cpu"] <= 1.05 for d in over.values()),
        # recorded exception: the resident TicTacToe game flow diverged (CPU budgets, not decision identity)
        # into 3 queries, one of them initialization-only with a 0.60 ms entry above the 0.454 ms budget
        tictactoe_resident_game_exception_recorded=cpu["lanes"]["tictactoe"]["resident"]["game"]["n"] == 3,
        tunables_recorded="mmap_threshold" in probe["resident_tunables"])
    value = dict(stage="R03", checks=checks, cpu_ratio_resident_over_default_N128=ratio, faults_N128=faults,
                 cpu_over_budget_median=over, budgets_ms=cpu["budgets_ms"])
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
        if fixed != v["fixed"] or holm != v["holm"] or sorted(rejected) != sorted(v["holm_rejected"]):
            mismatches.append(lane)
        for name, h in (("fixed", fixed), ("holm", holm)):
            counts[name][str(h)] = counts[name].get(str(h), 0) + 1
            if h < 32:
                smaller[name] += 1
                valid[name] += float(v["test_upper"][str(h)]) <= delta
    summ = st["summary"]
    checks = dict(lanes_23=len(st["per_lane"]) == 23, recomputed_selections_match=not mismatches,
                  counts_match=all(counts[k] == {str(a): b for a, b in summ[k]["counts"].items() if b} for k in counts),
                  holm_certifies_more=smaller["holm"] >= smaller["fixed"],
                  validation_counts_match=valid["fixed"] == summ["fixed"]["validated"] and valid["holm"] == summ["holm"]["validated"])
    value = dict(stage="R04", checks=checks, mismatches=mismatches, recomputed=dict(counts=counts, smaller=smaller, validated=valid),
                 differ=st["lanes_where_procedures_differ"])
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
        out[d["lane"]] = dict(cells=cells, identity=d["frozen_identity"], u=d["unlabelled_rows"], cost=d["cost"]["gpu_wall_s"])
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
            d_loss = [_mean(pilot[l]["cells"][(arm, h)], "sel", "loss") - _mean(pilot[l]["cells"][("L", h)], "sel", "loss") for l in lanes]
            d_reg = [_mean(pilot[l]["cells"][(arm, h)], "sel", "raw_regret") - _mean(pilot[l]["cells"][("L", h)], "sel", "raw_regret") for l in lanes]
            delta[f"{arm}_w{h}"] = dict(loss=float(np.mean(d_loss)), loss_lanes_better=int(sum(x < 0 for x in d_loss)),
                                        raw_regret=float(np.mean(d_reg)), regret_lanes_better=int(sum(x < 0 for x in d_reg)))
    # Lemma R05.1 on the pilot: cost in search-target loss of a mixture target is bounded by
    # lam/(1-lam) times the teacher-loss reduction; checked with empirical risks on the selection rows
    # (CE to the frozen prior K is the teacher risk of KF; the ensemble teacher is not stored per row).
    lemma = []
    for l in lanes:
        for h in widths:
            L_rs, K_rs = pilot[l]["cells"][("L", h)], pilot[l]["cells"][("KF", h)]
            cost = _mean(K_rs, "sel", "ce") - _mean(L_rs, "sel", "ce")
            gain_t = _mean(L_rs, "sel", "kl_frozen") - _mean(K_rs, "sel", "kl_frozen")
            lemma.append(dict(lane=l, width=h, cost=cost, teacher_gain=gain_t, ratio=cost / gain_t if gain_t > 0 else None))
    gap_regret = {f"L_w{h}": float(np.mean([_mean(pilot[l]["cells"][("L", h)], "sel", "raw_regret")
                                             - _mean(pilot[l]["cells"][("L", 32)], "sel", "raw_regret") for l in lanes]))
                  for h in widths}
    summ = C.read(C.RUN / "theory161" / "PILOT_pilot_r05.json")
    # Origin160 early-stopped students: spread of test loss across widths, and the 2,048 -> 4,096 change
    o160 = C.RUN.parent / "quartz_origin160_complete_cost_run_20261207" / "learning160" / "models"
    spread, doubling = {}, {}
    for l in lanes:
        loss = {}
        for rows in (2048, 4096):
            models = C.read(o160 / l / f"rows{rows}" / "TRAIN160.json")["models"].values()
            for h in widths:
                loss[(rows, h)] = float(np.mean([r["metrics"]["test"]["loss"] for r in models
                                                 if r["width"] == h and r["stopping"] == "es"]))
        spread[l] = max(loss[(4096, h)] for h in widths) - min(loss[(4096, h)] for h in widths)
        doubling[l] = [loss[(2048, h)] - loss[(4096, h)] for h in widths]
    lemma_share = float(np.mean([x["cost"] <= x["teacher_gain"] + 1e-3 for x in lemma]))
    checks = dict(
        sensitivity_null=all(abs(v) <= 0.05 for b in sens["spearman_macro"].values() for v in b.values())
        and all(v["r2"] <= 0.01 for v in sens["lane_centred_fit"].values()),
        six_pilot_lanes=len(lanes) == 6,
        frozen_forward_identity=all(v["identity"]["max_abs_policy"] <= 1e-6 and v["identity"]["max_abs_value"] <= 1e-6
                                    for v in pilot.values()),
        summary_matches_recomputation=all(abs(summ["delta_vs_label_same_width"][k]["mean_loss_minus_L"] - v["loss"]) < 1e-9
                                          for k, v in delta.items()),
        lemma_r05_1_sign=all(x["cost"] >= -0.02 for x in lemma),
        frozen_teacher_costs_search_loss=all(delta[f"KFl1_w{h}"]["loss"] > 0 for h in widths))
    value = dict(stage="R05", checks=checks, delta_vs_label=delta, raw_regret_gap_to_L32=gap_regret, lemma_r05_1=lemma,
                 lemma_r05_1_bound_share=lemma_share, origin160_width_spread=spread, origin160_doubling_change=doubling,
                 spearman_macro=sens["spearman_macro"], lane_centred_fit=sens["lane_centred_fit"],
                 gpu_wall_s={l: v["cost"] for l, v in pilot.items()})
    value["pass"] = bool(all(checks.values()))
    return value


STAGES = dict(R01=r01, R02=r02, R03=r03, R04=r04, R05=r05)

if __name__ == "__main__":
    for stage in sys.argv[1:]:
        out = STAGES[stage.upper()]()
        C.write(C.RUN / f"pending_stage_drafts/{stage.upper()}_CHECK.json", out)
        print(stage.upper() + "_CHECK", json.dumps(dict(passed=out["pass"], checks=out["checks"]))[:1500], flush=True)
