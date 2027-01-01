#!/usr/bin/env python3
"""R02 numerical check: clock-read schedules for CPU-budgeted searches.

Rules (counters are exact every simulation in all rules; only the CPU clock is scheduled):
  every      Origin159: read after every simulation.
  deadline   Origin160: m = max(1, floor(theta (B - e) / qbar)); qbar starts at the entry CPU, is replaced
             by the first observed interval mean and is the running max of interval means afterwards;
             under the root minimum the first interval is forced to one simulation.
  robust     Origin161: as deadline, but (a) an interval of fewer than S_MIN simulations may raise qbar and
             never lowers it below the entry prior, and (b) m_next <= RHO * m_prev (geometric growth cap).
Workloads: synthetic searches (entry, first-simulation cost, lognormal costs that grow with the tree) and
a replay of the 8,832 Origin160 C08 regime queries (entry, first simulation and mean simulation cost from
their receipts, lognormal noise around the mean).
"""

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

import engine161 as E

THETA, RHO, S_MIN = 0.5, 2, 2


def run(rule, entry, costs, budget, root_minimum):
    """Return (cpu at stop, simulations, clock reads)."""
    t, sims, reads = entry, 0, 1
    qbar, observed, wait, since, prev_wait = entry, False, None, 0, 1
    if t >= budget and not root_minimum:
        return t, 0, reads
    if rule == "every":
        for c in costs:
            t += c
            sims += 1
            reads += 1
            if t >= budget:
                return t, sims, reads
        return t, sims, reads
    remaining = budget - t
    guard = rule in (
        "guard",
        "robust",
    )  # (a) single-simulation intervals never lower qbar
    cap = rule in ("cap", "robust")  # (b) geometric growth of the read interval
    if root_minimum:
        wait = 1
    else:
        wait = max(1, math.floor(THETA * remaining / qbar))
        if cap:
            wait = min(wait, 1)  # the first scheduled interval starts at one simulation
    i, last_read = 0, t
    while i < len(costs):
        t += costs[i]
        i += 1
        sims += 1
        since += 1
        if since < wait:
            continue
        reads += 1
        mean = (t - last_read) / since
        if not guard or since >= S_MIN or observed:
            qbar = max(qbar, mean) if observed else mean
            observed = True
        else:
            qbar = max(qbar, mean)
        last_read, since = t, 0
        if t >= budget:
            return t, sims, reads
        m = max(1, math.floor(THETA * (budget - t) / max(qbar, 1e-9)))
        if guard and not observed and S_MIN * mean <= THETA * (budget - t):
            m = max(
                m, S_MIN
            )  # collect one S_MIN-simulation sample to replace the prior
        if cap:
            m = min(m, RHO * max(prev_wait, 1))
        prev_wait, wait = m, m
    return t, sims, reads


def synthetic(rng, n_queries=20000):
    rows = []
    for _ in range(n_queries):
        mu = math.exp(
            rng.uniform(math.log(2e-6), math.log(2e-4))
        )  # median simulation cost 2-200 us
        entry = rng.uniform(0.1e-3, 2.5e-3)
        cheap_first = rng.random() < 0.3  # terminal / decided child first
        n_target = int(rng.choice([8, 32, 128]))
        jitter = rng.uniform(1.2, 3.7)
        budget = jitter * (entry + n_target * mu * 1.5)
        k = np.arange(1, 20001)
        costs = mu * (1 + 0.15 * np.log1p(k)) * rng.lognormal(0.0, 0.5, size=k.size)
        if cheap_first:
            costs[0] = rng.uniform(1.5e-6, 4e-6)
        rows.append((entry, costs, budget, bool(rng.random() < 0.5)))
    return rows


def replay(rng):
    rows = []
    for f in sorted((E.RUN160 / "regime160").glob("*.json")):
        d = json.loads(f.read_text())
        for model, m in d["models"].items():
            for r in m["records"]:
                entry = r.get("init_ns")
                first = r.get("first_ns")
                its = max(1, r["iterations"])
                if entry is None or first is None:
                    continue
                mean = max(1.0, (r["cpu_ns"] - entry) / its)
                n = min(4 * its + 64, 60000)
                costs = mean * rng.lognormal(-0.125, 0.5, size=n)
                costs[0] = first
                rows.append((entry * 1e-9, costs * 1e-9, r["budget_ns"] * 1e-9, True))
    return rows


def evaluate(rows):
    out = {}
    for rule in ("every", "deadline", "guard", "cap", "robust"):
        over, reads, sims = [], [], []
        for entry, costs, budget, rm in rows:
            t, s, k = run(rule, entry, costs, budget, rm)
            over.append(t / budget)
            reads.append(k)
            sims.append(s)
        over = np.asarray(over)
        out[rule] = dict(
            queries=len(rows),
            share_over_1_5=float(np.mean(over > 1.5)),
            share_over_3=float(np.mean(over > 3.0)),
            overshoot_p99=float(np.percentile(over, 99)),
            overshoot_max=float(over.max()),
            reads_median=float(np.median(reads)),
            reads_p99=float(np.percentile(reads, 99)),
            simulations_median=float(np.median(sims)),
        )
    return out


def main():
    rng = np.random.default_rng(1612)
    syn = evaluate(synthetic(rng))
    rep_rows = replay(rng)
    rep = evaluate(rep_rows) if rep_rows else None
    value = dict(
        schema="origin161_deadline_simulation/v1",
        theta=THETA,
        rho=RHO,
        s_min=S_MIN,
        synthetic=syn,
        replay_c08=rep,
        replay_queries=len(rep_rows),
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "theory161" / "DEADLINE_SIM161.json", value)
    print("DEADLINE161", json.dumps(dict(synthetic=syn, replay=rep)))


if __name__ == "__main__":
    main()
