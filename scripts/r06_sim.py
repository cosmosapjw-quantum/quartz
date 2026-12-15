#!/usr/bin/env python3
"""R06: independent numerical checks of the R03/R05 claims, written apart from the derivation.

Usage: r06_sim.py OUT.json   (numpy; deterministic seeds from the R01 diagnostic range 2026121500-549)

Each check returns a fixture: claim, setup, seed, result, verdict. Units: microseconds.
"""
import json
import math
import sys

import numpy as np

B = 8000.0
SEED0 = 2026121500
REGIMES = {  # per-step stall probability and stall-length lognormal (median us, sigma); a step is ~30 us
    "low": {"pi": 0.0003, "stall_med": 300.0, "stall_sig": 0.9},
    "shared": {"pi": 0.002, "stall_med": 600.0, "stall_sig": 0.9},
    "heavy": {"pi": 0.006, "stall_med": 1000.0, "stall_sig": 0.9},
}
C_MED, C_SIG = 30.0, 0.25          # compute cost of one simulation, lognormal
Q_MED = 20.0                       # terminal cost inside the search clock


def lognorm_sf(x, med, sig):
    x = np.maximum(x, 1e-9)
    z = (np.log(x) - math.log(med)) / sig
    return 0.5 * np.vectorize(math.erfc)(z / math.sqrt(2)) if np.ndim(z) else 0.5 * math.erfc(z / math.sqrt(2))


def sf_scalar(x, med, sig):
    if x <= 0:
        return 1.0
    z = (math.log(x) - math.log(med)) / sig
    return 0.5 * math.erfc(z / math.sqrt(2))


def step_survival(s, pi, stall_med, stall_sig):
    """beta(s) = Pr(c > s) + pi * Pr(D > s - c_999): the R05 section 4 bound."""
    c999 = C_MED * math.exp(C_SIG * 3.090232306167813)
    return min(1.0, sf_scalar(s, C_MED, C_SIG) + pi * sf_scalar(s - c999, stall_med, stall_sig))


def beta_table(pi, stall_med, stall_sig):
    grid = np.arange(0, 8001, 1.0)
    return np.array([step_survival(s, pi, stall_med, stall_sig) for s in grid])


def simulate(policy, regime, n_req, rng, pad=340.0, A=0.04, pi_hat=None, first_stage="bounded",
             r=60.0, shift_at=None, regime_after=None):
    """Vectorised over requests; returns per-request latency, simulations, exceedance indicators,
    the summed beta of executed steps and the summed true survival at the used slacks."""
    reg = REGIMES[regime]
    pi_true = np.full(n_req, reg["pi"])
    tab_hat = beta_table(pi_hat if pi_hat is not None else reg["pi"], reg["stall_med"], reg["stall_sig"])
    tab_true = beta_table(reg["pi"], reg["stall_med"], reg["stall_sig"])
    # first stage: GPU wait lognormal(median 400, sigma 0.6) plus two simulations
    w = rng.lognormal(math.log(400.0), 0.6, n_req)
    if first_stage == "bounded":
        w = np.minimum(w, B - r - 200.0)
    d = w + rng.lognormal(math.log(C_MED), C_SIG, (n_req, 2)).sum(1)
    stall0 = rng.random(n_req) < 2 * reg["pi"]
    d = d + stall0 * rng.lognormal(math.log(reg["stall_med"]), reg["stall_sig"], n_req)
    active = d <= B - r if policy != "none" else np.zeros(n_req, bool)
    sims = np.full(n_req, 2)
    rho = np.zeros(n_req)
    true_risk = np.zeros(n_req)
    ema = np.full(n_req, C_MED)
    for step in range(2000):
        if not active.any():
            break
        if shift_at is not None and step == shift_at:
            reg2 = REGIMES[regime_after]
            pi_true[:] = reg2["pi"]
            tab_true = beta_table(reg2["pi"], reg2["stall_med"], reg2["stall_sig"])
            stall_med, stall_sig = reg2["stall_med"], reg2["stall_sig"]
        else:
            stall_med, stall_sig = (REGIMES[regime_after]["stall_med"], REGIMES[regime_after]["stall_sig"]) \
                if (shift_at is not None and step >= shift_at) else (reg["stall_med"], reg["stall_sig"])
        s = np.clip(B - d - r, 0, 8000)
        idx = s.astype(int)
        if policy == "pad":
            go = active & (s >= 2 * ema + pad)
        elif policy == "ledger":
            b = tab_hat[idx]
            go = active & (rho + b <= A)
            rho = np.where(go, rho + b, rho)
        elif policy == "per_step_q95":
            # continue while the step's own 95% cost quantile fits the slack
            q95 = C_MED * math.exp(C_SIG * 1.6448536269514722)
            go = active & (s >= q95)
        else:
            go = np.zeros(n_req, bool)
        true_risk = np.where(go, true_risk + tab_true[idx], true_risk)
        c = rng.lognormal(math.log(C_MED), C_SIG, n_req)
        st = rng.random(n_req) < pi_true
        c = c + st * rng.lognormal(math.log(stall_med), stall_sig, n_req)
        d = np.where(go, d + c, d)
        ema = np.where(go, 0.9 * ema + 0.1 * np.minimum(c, 4 * C_MED), ema)
        sims = sims + go
        active = go
    q = rng.lognormal(math.log(Q_MED), 0.3, n_req)
    q = q + (rng.random(n_req) < REGIMES[regime]["pi"]) * rng.lognormal(math.log(REGIMES[regime]["stall_med"]), REGIMES[regime]["stall_sig"], n_req)
    L = d + q
    return {"L": L, "sims": sims, "exceed": L > B, "true_risk": true_risk}


def summarize(res):
    L = res["L"]
    return {"exceed_rate": float(res["exceed"].mean()), "p95_us": float(np.quantile(L, 0.95)),
            "mean_sims": float(res["sims"].mean()), "mean_true_risk_spent": float(res["true_risk"].mean())}


def check_prop1(n=40000):
    out = {}
    for i, regime in enumerate(REGIMES):
        rng = np.random.default_rng(SEED0 + i)
        out[regime] = summarize(simulate("ledger", regime, n, rng))
    worst = max(v["exceed_rate"] for v in out.values())
    se = math.sqrt(0.05 * 0.95 / n)
    return {"claim": "Proposition 1 with a valid (oracle) step survival keeps Pr(L > B) <= alpha = 0.05",
            "setup": "ledger A = 0.04, alpha_0 + alpha_R budgeted 0.01; lognormal compute, lognormal stalls; bounded first stage",
            "seed": [SEED0, SEED0 + 2], "result": out,
            "verdict": "holds" if worst <= 0.05 + 3 * se else "fails"}


def check_pad_vs_ledger(n=20000):
    # pad sized so that the heavy regime meets 0.05, then used everywhere (a static pad cannot see the regime)
    grid = [200, 400, 700, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000, 6000, 7000]
    chosen = None
    trace = {}
    for j, pad in enumerate(grid):
        rng = np.random.default_rng(SEED0 + 10 + j)
        r = summarize(simulate("pad", "heavy", n, rng, pad=pad))
        trace[pad] = r["exceed_rate"]
        if r["exceed_rate"] <= 0.04 and chosen is None:
            chosen = pad
    if chosen is None:  # no pad meets the target in the heavy regime: use the one with the lowest exceedance
        chosen = min(trace, key=trace.get)
    out = {}
    for i, regime in enumerate(REGIMES):
        rng = np.random.default_rng(SEED0 + 30 + i)
        lp = summarize(simulate("pad", regime, n, rng, pad=chosen))
        rng = np.random.default_rng(SEED0 + 30 + i)
        ll = summarize(simulate("ledger", regime, n, rng))
        out[regime] = {"pad": lp, "ledger": ll, "sims_ratio_ledger_over_pad": ll["mean_sims"] / lp["mean_sims"]}
    return {"claim": "a pad sized for the loaded tail loses simulations at low load; the ledger does not",
            "setup": f"pad chosen as the smallest grid value with heavy-regime exceedance <= 0.04: {chosen} us",
            "seed": [SEED0 + 10, SEED0 + 32], "pad_scan_heavy": trace, "result": out,
            "verdict": "holds" if out["low"]["sims_ratio_ledger_over_pad"] > 1.0 and out["low"]["ledger"]["exceed_rate"] <= 0.05 else "fails"}


def check_underestimation(n=20000):
    # estimator still believes the low regime while the true regime is heavy
    rng = np.random.default_rng(SEED0 + 40)
    stale = simulate("ledger", "heavy", n, rng, pi_hat=REGIMES["low"]["pi"])
    excess_pred = float(np.mean(np.maximum(stale["true_risk"] - 0.0, 0)))
    s = summarize(stale)
    return {"claim": "under-estimated survival adds the summed under-estimation to the risk (R05 section 2)",
            "setup": "heavy regime, beta computed with the low-regime stall probability",
            "seed": SEED0 + 40, "result": s,
            "true_risk_spent_mean": excess_pred,
            "verdict": "holds" if s["exceed_rate"] <= excess_pred + 0.01 + 3 * math.sqrt(0.05 / n) else "fails",
            "note": "exceedance should track the true survival actually spent, not the nominal 0.04"}


def check_regime_switch(n=20000):
    rng = np.random.default_rng(SEED0 + 50)
    r = summarize(simulate("ledger", "low", n, rng, shift_at=120, regime_after="heavy"))
    return {"claim": "a load switch inside a request breaks a ledger whose survival does not see the switch",
            "setup": "low regime for 120 steps, then heavy; beta from the low regime throughout",
            "seed": SEED0 + 50, "result": r,
            "verdict": "counterexample" if r["exceed_rate"] > 0.05 else "no violation found"}


def check_per_step_q95(n=20000):
    rng = np.random.default_rng(SEED0 + 60)
    r = summarize(simulate("per_step_q95", "shared", n, rng))
    return {"claim": "a per-step 95% quantile rule does not bound the request exceedance",
            "setup": "shared regime; continue while the slack exceeds the step's own 95% compute quantile",
            "seed": SEED0 + 60, "result": r,
            "two_block_exact": 1 - 0.95 ** 2,
            "verdict": "counterexample" if r["exceed_rate"] > 0.05 else "no violation found"}


def check_cs_dependent(reps=400, n=3000):
    """Betting confidence sequence for a Bernoulli mean (hedged capital, Waudby-Smith & Ramdas style,
    lower bound only) applied to raw dependent requests vs to block means."""
    def cs_lower_hits(x, alpha=0.05, m_true=0.05):
        # one-sided: test H0: m <= m_true... we track whether the running CS ever excludes m_true from above
        cap = 1.0
        lam_num, lam_den = 0.5, 1.0
        mu_hat, var_hat = 0.5, 0.25
        for t, xi in enumerate(x, 1):
            lam = min(0.5 / max(m_true, 1e-6), math.sqrt(2 * math.log(1 / alpha) / (var_hat * t * math.log(t + 1) + 1e-12)))
            cap *= 1 + lam * (xi - m_true)
            if cap >= 1 / alpha:
                return True
            mu_hat = (mu_hat * t + xi) / (t + 1)
            var_hat = (var_hat * t + (xi - mu_hat) ** 2) / (t + 1)
        return False
    rng = np.random.default_rng(SEED0 + 70)
    raw_rejects = 0
    blk_rejects = 0
    for _ in range(reps):
        # two-state load chain, marginal exceedance exactly 0.05
        loaded = rng.random() < 0.2
        x = np.empty(n)
        for i in range(n):
            x[i] = float(loaded and rng.random() < 0.25)
            loaded = (rng.random() >= 1 / 500) if loaded else (rng.random() < 0.25 / 500)
        raw_rejects += cs_lower_hits(x)
        blocks = x.reshape(-1, 100).mean(1)
        blk_rejects += cs_lower_hits(blocks[::3])  # every third block: separated blocks
    return {"claim": "K-R01: an anytime-valid CS on raw request exceedances keeps its level under dependence",
            "setup": "two-state chain (mean run 500), true marginal 0.05; test H0 m <= 0.05 with a betting capital process; raw requests vs every third 100-request block mean",
            "seed": SEED0 + 70, "reps": reps,
            "false_rejection_raw": raw_rejects / reps, "false_rejection_separated_blocks": blk_rejects / reps,
            "verdict": "fails on raw requests" if raw_rejects / reps > 0.05 + 3 * math.sqrt(0.05 / reps) else "holds"}


def check_aci(steps=200000):
    out = {}
    for eps in (0.0, 0.01, 0.03, 0.08):
        rng = np.random.default_rng(SEED0 + 80 + int(eps * 1000))
        a, gamma, target, floor = 0.05, 0.005, 0.05, -0.05
        errs = 0
        at_floor_errs = 0
        for k in range(steps):
            # the level a maps to the controller's exceedance probability a (clipped); irreducible eps
            p = min(1.0, max(0.0, a)) + eps * (1 - min(1.0, max(0.0, a)))
            e = rng.random() < p
            errs += e
            at_floor_errs += e and a <= 0
            a = max(floor, a + gamma * (target - e))
        out[str(eps)] = {"long_run_error": errs / steps, "errors_at_or_below_zero_level_share": at_floor_errs / steps}
    return {"claim": "ACI long-run frequency bound holds when the most conservative action can still miss",
            "setup": "level a in [floor, 1]; exceedance probability a + eps(1 - a); target 0.05; gamma 0.005",
            "seed": SEED0 + 80, "result": out,
            "verdict": ("holds while eps < target, fails at eps = 0.08"
                        if out["0.03"]["long_run_error"] <= 0.055 and out["0.08"]["long_run_error"] > 0.07
                        else "unexpected: inspect result"),
            "redefined_scope": "the bound holds only while the irreducible exceedance rate is below the target; the long-run error is then near the target, otherwise it is at least eps"}


def check_repeated_looks(reps=4000, batch=100, looks=10, p_true=0.06):
    rng = np.random.default_rng(SEED0 + 90)
    passes = 0
    for _ in range(reps):
        x = rng.random(batch * looks) < p_true
        for k in range(1, looks + 1):
            if x[: batch * k].mean() <= 0.05:
                passes += 1
                break
    return {"claim": "re-testing a growing sample until the observed exceedance is <= 0.05 controls false passes",
            "setup": f"true exceedance {p_true}, batches of {batch}, up to {looks} looks",
            "seed": SEED0 + 90, "false_pass_rate": passes / reps,
            "verdict": "counterexample" if passes / reps > 0.05 else "no violation found"}


def check_locked(reps=20000):
    rng = np.random.default_rng(SEED0 + 100)
    changes_valid, changes_under, locked_valid, locked_under = 0, 0, 0, 0
    for _ in range(reps):
        k = 6
        q = rng.dirichlet(np.ones(k))
        n = rng.multinomial(120, q)
        n_rem_true = int(rng.integers(0, 120))
        # valid bound: N_rem_bound >= n_rem_true; underestimated: half of it
        for bound, tag in ((n_rem_true, "valid"), (n_rem_true // 2, "under")):
            srt = np.sort(n)[::-1]
            locked = srt[0] - srt[1] > bound
            if locked:
                final = n + rng.multinomial(n_rem_true, np.eye(k)[np.argsort(n)[-2]])  # all to the runner-up
                pick_now = int(np.argmax(n))
                pick_end = int(np.argmax(final)) if final.max() > final[pick_now] else pick_now
                changed = pick_end != pick_now
                if tag == "valid":
                    locked_valid += 1
                    changes_valid += changed
                else:
                    locked_under += 1
                    changes_under += changed
    return {"claim": "the locked-decision stop never changes the max-visit pick when N_rem is an upper bound",
            "setup": "6 root edges, 120 visits, remaining simulations all sent to the runner-up (worst case)",
            "seed": SEED0 + 100, "locked_valid": locked_valid, "pick_changes_valid": changes_valid,
            "locked_underestimated": locked_under, "pick_changes_underestimated": changes_under,
            "verdict": "holds" if changes_valid == 0 else "fails",
            "redefined_scope": "requires an upper bound on remaining simulations; with an under-estimate the pick can change"}


def check_account(n=30000, alpha_star=0.05):
    rng = np.random.default_rng(SEED0 + 110)
    # half of the requests are decided (stop early, spend 0.002); the account carries the rest over
    exceed = 0
    acct = 0.0
    spent = []
    for k in range(n):
        acct += alpha_star
        decided = rng.random() < 0.5
        A_k = 0.002 if decided else min(acct, 0.12)
        acct -= A_k
        spent.append(A_k)
        exceed += rng.random() < A_k  # Proposition 1 with an exact ledger: exceedance probability equals the budget
    return {"claim": "Proposition 2: a per-lane account keeps the expected exceedance share <= alpha*",
            "setup": "decided requests spend 0.002; undecided draw up to 0.12 from the account; exact ledger",
            "seed": SEED0 + 110, "exceed_share": exceed / n, "mean_budget": float(np.mean(spent)),
            "verdict": "holds" if exceed / n <= alpha_star + 3 * math.sqrt(alpha_star / n) else "fails"}


def main():
    checks = {
        "R06-01_prop1_oracle": check_prop1(),
        "R06-02_pad_vs_ledger": check_pad_vs_ledger(),
        "R06-03_underestimation": check_underestimation(),
        "R06-04_regime_switch": check_regime_switch(),
        "R06-05_per_step_q95": check_per_step_q95(),
        "R06-06_cs_dependence": check_cs_dependent(),
        "R06-07_aci_irreducible": check_aci(),
        "R06-08_repeated_looks": check_repeated_looks(),
        "R06-09_locked_decision": check_locked(),
        "R06-10_risk_account": check_account(),
    }
    out = {"schema": "quartz_v12conv_counterexamples/1", "units": "microseconds", "budget_us": B,
           "regimes": REGIMES, "compute_model": {"median_us": C_MED, "sigma": C_SIG}, "checks": checks}
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=1, sort_keys=True, default=float)
        f.write("\n")
    print(json.dumps({k: v["verdict"] for k, v in checks.items()}, indent=1))


if __name__ == "__main__":
    main()
