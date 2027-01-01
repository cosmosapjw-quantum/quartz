"""Origin168. Separate query scheduling, predictive assessment and archived lineage."""

from collections import Counter, defaultdict
from statistics import fmean
import gzip
import hashlib
import json
import math
from generate168 import D, OLD, RUN, FAMILY, digest

PARENT = next(
    p
    for p in D.parent.glob("quartz_origin166_coevol*")
    if (p / "MATHHARNESS166.json").exists()
)
Q = (0, 1, 2)


def rows(paths, fresh):
    """Source index within lane, rather than an assumed unique root_id."""
    for lane, path in paths.items():
        with gzip.open(path) as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                assert r["lane"] == lane
                for j, s in enumerate(r["steps"]):
                    y, c, q = (
                        float(s["realized_gain"]),
                        float(s["cost_us"]),
                        int(s["q_id"]),
                    )
                    flip = int(s["flipped"])
                    assert q in Q and 0 <= c < math.inf and abs(y) <= 2 * flip
                    z = s["terminal_gain"] if fresh else None
                    if z is not None:
                        assert abs(z) <= 2 * flip
                    yield dict(lane=lane, i=i, j=j, y=y, c=c, q=q, flip=flip, z=z)


def fit(data):
    out = {}
    for q in Q:
        a = [r for r in data if r["q"] == q]
        n, s = len(a), sum(r["flip"] for r in a)
        assert n > 0
        p = (s + 0.5) / (n + 1)
        # Shrink the switched mean with a single zero pseudo-observation.
        m = sum(r["y"] for r in a) / (s + 1)
        out[q] = dict(
            n=n, switches=s, p=p, m=m, estimate=p * m, cost_us=fmean(r["c"] for r in a)
        )
    return out


def evaluate(data, model):
    """Fixed Origin166-only forecast. No refit, weighting or post-selection here."""

    def loss(obs):
        if not obs:
            return None
        mse = fmean((g - y) ** 2 for g, y in obs)
        null = fmean(y * y for _, y in obs)
        return dict(n=len(obs), mse=mse, zero=null, delta=mse - null)

    cap = loss([(model[r["q"]]["estimate"], r["y"]) for r in data])
    complete = loss(
        [(model[r["q"]]["estimate"], r["z"]) for r in data if r["z"] is not None]
    )
    # (g-z)^2-z^2 = g^2 - 2gz, exact extremes over z in [-2S, 2S].
    lo = hi = missing = 0
    for r in data:
        g = model[r["q"]]["estimate"]
        if r["z"] is None:
            missing += 1
            lo += g * g - 4 * abs(g) * r["flip"]
            hi += g * g + 4 * abs(g) * r["flip"]
        else:
            lo += g * g - 2 * g * r["z"]
            hi += g * g - 2 * g * r["z"]
    return dict(
        capped=cap,
        terminal_observed=complete,
        n_censored=missing,
        terminal_delta_bounds=[lo / len(data), hi / len(data)],
        capped_lower=cap["delta"] < 0,
        robust_terminal_lower=hi < 0,
    )


def update(prior, stats):
    """One pooled scheduler step. No deployment or historical candidate credit."""
    c0 = fmean(t["cost_us"] for t in stats.values())
    step, w = {}, {}
    for q, t in stats.items():
        c = t["cost_us"]
        cost = (c - c0) / (c + c0) if c + c0 else 0
        step[q] = 0.2 * (t["estimate"] / 2 - cost) / 2
        assert abs(step[q]) <= 0.2
        w[q] = prior[q] * math.exp(step[q])
    total = sum(w.values())
    w = {q: v / total for q, v in w.items()}
    kl = sum(w[q] * math.log(w[q] / prior[q]) for q in Q)
    assert -1e-12 <= kl <= 0.02 + 1e-12
    return dict(stats=stats, log_step=step, weights=w, kl_new_old=kl)


def hashkey(x):
    return hashlib.sha256(str(x).encode()).hexdigest()


def replay(pool, w, hist):
    """Largest-remainder apportionment. Same per-query ordering in both arms."""
    by_q = {
        q: sorted(
            [r for r in pool if r["q"] == q],
            key=lambda r: hashkey((r["lane"], r["i"], r["j"])),
        )
        for q in Q
    }
    budget = min(len(x) for x in by_q.values()) * 2
    assert budget >= 3
    n = {q: int(budget * w[q]) for q in Q}
    for q in sorted(Q, key=lambda k: n[k] - budget * w[k])[: budget - sum(n.values())]:
        n[q] += 1
    assert sum(n.values()) == budget and all(n[q] <= len(by_q[q]) for q in Q)
    selected = [r for q in Q for r in by_q[q][: n[q]]]
    return dict(
        n=n,
        budget=budget,
        selected_sha256=hashkey([(r["lane"], r["i"], r["j"]) for r in selected]),
        summed_logged_us=sum(r["c"] for r in selected),
        switches=sum(r["flip"] for r in selected),
        gain=fmean(r["y"] for r in selected),
        forecast=evaluate(selected, hist),
    )


OPERATORS = {
    "coreset": "Stratify replay by lane and actual move change. Preserve rare negative switches.",
    "lifetime_gate": "Invalidate memory at a change of root or continuation law.",
    "pc_cache": "Key cache by legal order, full encoded state, evaluator digest and perspective.",
    "proof_to_shadow": "Evaluate the inherited inequality against real visit-based action switches.",
    "retain_named_component": "Ablate the named component alone under equal measured elapsed time.",
    "teacher_transfer": "Retain paired outcome contrasts. Exclude all external logits and targets.",
    "typed_guard": "Reject censored outcomes as labels. Retain the identified switch bound.",
    "variance_allocation": "Split sampling between switch frequency and signed conditional gain.",
}


def proposals(weights):
    a, b = PARENT / "MUTATIONS166.json", PARENT / "MATHHARNESS166.json"
    entries = json.loads(a.read_text())["entries"]
    archive = json.loads(b.read_text())
    candidates = archive["candidates"]
    assert (len(entries), len(candidates)) == (1271, 20)
    # Never merge incompatible resource units or import their weights as query evidence.
    banks = archive["namespace_weights166"]
    counts = {
        f"{ns}/{unit}": len(bank.get("contexts", {}))
        for ns, units in banks.items()
        for unit, bank in units.items()
    }
    lineage = [
        (
            x["context_id"],
            x["candidate_id"],
            x["proposed166_mutation"]["kind"],
            f"entries/{i}",
        )
        for i, x in enumerate(entries)
    ]
    lineage += [
        (f"origin166:{k}", k, "retain_named_component", f"candidates/{k}")
        for k in sorted(candidates)
    ]
    tally, targets = Counter(), Counter()
    path = D / "mutations.jsonl"
    with path.open("w") as f:
        for i, (ctx, cid, kind, ptr) in enumerate(lineage):
            # Stable weighted draws for future work, not claimed empirical reruns.
            u = int(hashkey((ctx, ptr))[:13], 16) / 2**52
            q = next(
                k for k in Q if u < sum(weights[t] for t in Q if t <= k) or k == Q[-1]
            )
            tally[kind] += 1
            targets[q] += 1
            item = dict(
                id=f"M168-{i + 1:04d}",
                context=ctx,
                candidate=cid,
                source=("MUTATIONS166" if i < len(entries) else "MATHHARNESS166")
                + ".json#/"
                + ptr,
                operator=kind,
                retain_and_test=OPERATORS[kind],
                proposed_query=q,
                individual_run=False,
                new_credit=0,
                status_change=False,
            )
            f.write(json.dumps(item, separators=(",", ":")) + "\n")
    return dict(
        n=len(lineage),
        operator_counts=tally,
        proposed_query_counts=targets,
        parent_sha256={p.name: digest(p) for p in (a, b)},
        preserved_banks_contexts=counts,
        parent_policy="Read only by reference. No transfer across units.",
        sha256=digest(path),
        individual_reruns=0,
        historical_upgrades=0,
    )


def main():
    old = {
        lane: OLD / "exp_a_counterfactual166" / f"{lane}_cf.jsonl.gz" for lane in FAMILY
    }
    fresh = {lane: RUN / f"{lane}_cf.jsonl.gz" for lane in FAMILY}
    h, x = list(rows(old, False)), list(rows(fresh, True))
    assert len(x) == len(FAMILY) * 24 * 4
    hist = fit(h)
    h4 = evaluate(x, hist)
    lanes = {
        lane: evaluate([r for r in x if r["lane"] == lane], hist) for lane in FAMILY
    }
    base = {q: 1 / len(Q) for q in Q}
    old_step = update(base, hist)
    prior = old_step["weights"]
    train = [r for r in x if r["i"] % 2 == 0]
    held = [r for r in x if r["i"] % 2 == 1]
    partial = update(prior, fit(train))
    fork = dict(
        even_roots=partial,
        odd_weighted=replay(held, partial["weights"], hist),
        odd_uniform=replay(held, base, hist),
        scope="Deterministic trace resampling. No online policy or strength estimate.",
    )
    final = update(
        prior, fit(x)
    )  # replace the partial step, do not count even roots twice
    report = dict(
        namespace="origin168/cf_query/pooled_capped_gain_and_relative_us",
        rule="w_new proportional to w_old exp[0.1*(p*m/2-(c-mean_c)/(c+mean_c))]",
        old=old_step,
        final=final,
        H4=h4,
        H4_lane=lanes,
        replay=fork,
        historical_cf_sha256={k: digest(v) for k, v in old.items()},
        fresh_cf_sha256={k: digest(v) for k, v in fresh.items()},
        mutations=proposals(final["weights"]),
    )
    (D / "weights.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            dict(
                h4=h4,
                prior=prior,
                final=final["weights"],
                replay=[fork["odd_uniform"]["n"], fork["odd_weighted"]["n"]],
                proposed=report["mutations"]["proposed_query_counts"],
            )
        )
    )


if __name__ == "__main__":
    main()
