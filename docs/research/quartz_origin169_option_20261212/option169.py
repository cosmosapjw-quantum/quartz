"""One first decision and at most one subsequent calculation per logged root."""

from __future__ import annotations
from collections import Counter, defaultdict
from typing import NamedTuple
from pathlib import Path
import gzip
import json
import math
import sys
import numpy as np
from common169 import D, RUN, OLD, PREV, FAMILY, digest

Q = (0, 1, 2)
STOP = -1


class Step(NamedTuple):
    q: int
    flip: bool
    x: tuple[float, ...]
    y: float
    z: float | None
    us: float


def tests():
    # Full enumeration of uniform first and second queries. A cue predicts the
    # sign perfectly in the first example, with no immediate switch.
    def toy(cue: bool, missing: bool):
        vals = []
        for sign in (-1, 1):
            for a in Q:
                for b in Q:
                    first = Step(a, False, (), 0, 0, 1.0)
                    second = Step(b, True, (), sign, None if missing else sign, 2.0)
                    choice = 1 if (not cue or sign > 0) else STOP
                    vals.append(
                        effect(first, second, weights(first, second, 0, choice))
                    )
        return np.mean(vals, axis=0)

    assert np.allclose(toy(True, False), [0.5, 0.5, 0.5, 2.0, 0.5])
    assert np.allclose(toy(False, False), [0.0, 0.0, 0.0, 3.0, 0.0])
    assert np.allclose(toy(True, True), [0.5, -1.0, 1.0, 2.0, 0.5])
    first, second = (
        Step(0, True, (), 1.0, None, 3.0),
        Step(2, True, (), -1.0, None, 2.0),
    )
    w = weights(first, second, 0, 2)
    assert np.allclose(effect(first, second, w - w), 0.0)
    assert np.allclose(
        effect(first, second, w - weights(first, second, 0, STOP)),
        [-9.0, -18.0, 18.0, 18.0, 0.0],
    )
    assert choose([0, -1, 0]) == STOP and choose([1, 1, 0]) == 0
    print("option169 tests ok")


def weights(a: Step, b: Step, first: int, second: int) -> np.ndarray:
    return np.array([3.0 * (a.q == first), 9.0 * (a.q == first and b.q == second)])


def effect(a: Step, b: Step, w: np.ndarray) -> tuple[float, ...]:
    # w may be a *paired difference* of policy weights. Cancel common terms
    # before computing worst-case intervals for missing terminal outcomes.
    center = sum(c * (s.z or 0.0) for c, s in zip(w, (a, b)))
    radius = sum(abs(c) * 2 * s.flip for c, s in zip(w, (a, b)) if s.z is None)
    return (
        w[0] * a.y + w[1] * b.y,
        center - radius,
        center + radius,
        w[0] * a.us + w[1] * b.us,
        w[1] * (not a.flip) * b.y,
    )


def choose(scores) -> int:
    q = max(Q, key=lambda k: scores[k])
    return q if scores[q] > 0 else STOP


def read(lane: str, file: Path, fresh: bool = False):
    with gzip.open(file, "rt") as f:
        for line in f:
            r = json.loads(line)
            assert r["lane"] == lane and len(r["steps"]) == 4
            pair = []
            for t, s in enumerate(r["steps"][:2]):
                assert s["t"] == t and s["q_id"] in Q
                assert math.isclose(s["propensity"], 1 / 3, rel_tol=1e-6)
                assert len(s["x"]) == 16 and all(math.isfinite(v) for v in s["x"])
                assert s["flipped"] in (True, False)
                assert s["flipped"] == (s["a0"] != s["a_q"]) if "a0" in s else True
                assert (
                    0 <= s["cost_us"] < math.inf
                    and abs(s["realized_gain"]) <= 2 * s["flipped"]
                )
                z = s["terminal_gain"] if fresh else None
                assert z is None or abs(z) <= 2 * s["flipped"]
                pair.append(
                    Step(
                        s["q_id"],
                        s["flipped"],
                        tuple(s["x"]),
                        s["realized_gain"],
                        z,
                        s["cost_us"],
                    )
                )
            yield tuple(pair)


# Every candidate is measured at t=1 following a q0 assignment. Names mark
# inherited operators. A shared feature probe cannot qualify individual parents.
FEATURES = [
    "first switch",
    "visit tie",
    "clamped Q gap zero",
    "TV at least visit lead",
    "top two have majority",
    "gap within summed edge SD",
]
SPECS = dict(
    primary=(0, 1, 2, 3),
    coreset=(0, 1),
    lifetime_gate=(0, 3),
    pc_cache=(0,),
    proof_to_shadow=(2,),
    retain_named_component=(),
    teacher_transfer=(0, 2, 4),
    typed_guard=(0, 2, 5),
    variance_allocation=(0, 1, 5),
)


def context(flip: bool, x: tuple[float, ...]) -> tuple[bool, ...]:
    return (
        bool(flip),
        x[1] == x[2],
        x[3] == 0,
        x[8] >= x[1] - x[2],
        x[1] + x[2] >= 0.5,
        x[3] <= x[5] + x[6],
    )


def key(kind: str, features: tuple[bool, ...]) -> str:
    return "".join("1" if features[i] else "0" for i in SPECS[kind])


def fit(history: list):
    first = [[] for _ in Q]
    parent = [[] for _ in Q]
    cells = {k: defaultdict(lambda: [[] for _ in Q]) for k in SPECS}
    for a, b in history:
        first[a.q].append(a.y)
        if a.q != 0:
            continue
        parent[b.q].append(b.y)
        flags = context(a.flip, b.x)
        for k in SPECS:
            cells[k][key(k, flags)][b.q].append(b.y)
    mu = [sum(z) / len(z) for z in parent]

    def shrink(groups):
        values = []
        for q, ys in enumerate(groups):
            prior_n = math.sqrt(len(parent[q]))
            values.append((sum(ys) + prior_n * mu[q]) / (len(ys) + prior_n))
        return dict(n=list(map(len, groups)), gain=values, choice=choose(values))

    means = [sum(z) / len(z) for z in first]
    return dict(
        first_gain=means,
        blind_single=choose(means),
        second_gain=mu,
        second_n=list(map(len, parent)),
        fallback=choose(mu),
        cells={
            k: {t: shrink(groups) for t, groups in v.items()} for k, v in cells.items()
        },
    )


def policy(
    kind: str, first_flip: bool, current_x: tuple[float, ...], model: dict
) -> int:
    # Deliberately no reward, future action, assignment or measured second cost.
    k = key(kind, context(first_flip, current_x))
    row = model["cells"][kind].get(k)
    return row["choice"] if row is not None else model["fallback"]


def observe(a: Step, b: Step, model: dict, decisions: dict):
    w = {f"q{q}": weights(a, b, q, STOP) for q in Q}
    w["stop"] = weights(a, b, STOP, STOP)
    w["blind_single"] = weights(a, b, model["blind_single"], STOP)
    for q in Q:
        w[f"fixed_pair_0{q}"] = weights(a, b, 0, q)
    for k in SPECS:
        d = policy(k, a.flip, b.x, model) if a.q == 0 else STOP
        if a.q == 0:
            decisions[k][str(d)] += 1
        w[k] = weights(a, b, 0, d)
    w["primary_if_unchanged"] = w["q0"] if a.flip else w["primary"]
    for base in ("q0", "q1", "q2", "blind_single", "retain_named_component"):
        w[f"primary_minus_{base}"] = w["primary"] - w[base]
    for k in SPECS:
        if k != "primary":
            w[k + "_minus_q0"] = w[k] - w["q0"]
    return {name: effect(a, b, c) for name, c in w.items()}


def report(data: dict, seed: int = 169, draws: int = 2000):
    names = list(next(iter(data.values()))[0])
    rng = np.random.default_rng(seed)
    cols = [
        "capped_gain",
        "terminal_lo",
        "terminal_hi",
        "cost_us",
        "unchanged_delayed_gain",
    ]
    fam = Counter(FAMILY.values())
    size = (len(names), len(cols))
    macro, boots = np.zeros(size), np.zeros((draws, *size))
    sums = defaultdict(lambda: np.zeros(size))

    def pack(x):
        return {k: dict(zip(cols, t.tolist())) for k, t in zip(names, x)}

    for lane, records in data.items():
        v = np.asarray([[row[k] for k in names] for row in records])
        n = len(v)
        mean = v.mean(0)
        sums[FAMILY[lane]] += mean / fam[FAMILY[lane]]
        weights = rng.multinomial(n, np.ones(n) / n, size=draws)
        factor = 1 / (len(fam) * fam[FAMILY[lane]])
        macro += mean * factor
        boots += (weights @ v.reshape(n, -1)).reshape((draws, *size)) * (factor / n)
    out = pack(macro)
    for i, k in enumerate(names):
        out[k]["bootstrap95"] = {
            cols[j]: np.quantile(boots[:, i, j], [0.025, 0.975]).tolist()
            for j in [0, 3, 4]
        }
    return dict(
        macro=out,
        by_family={k: pack(v) for k, v in sums.items()},
        draws=draws,
        seed=seed,
    )


def main():
    history, hashes = [], {}
    for lane in FAMILY:
        for path in (
            OLD / "exp_a_counterfactual166" / f"{lane}_cf.jsonl.gz",
            PREV / f"{lane}_cf.jsonl.gz",
            PREV / f"check_{lane}.jsonl.gz",
        ):
            hashes[path.parent.name + "/" + path.name] = digest(path)
            history.extend(read(lane, path))
    frozen = fit(history)
    counters = {k: Counter() for k in SPECS}
    data, counts = {}, {}
    for lane in FAMILY:
        path = RUN / f"options_{lane}.jsonl.gz"
        hashes["fresh/" + path.name] = digest(path)
        pairs = list(read(lane, path, True))
        assert len(pairs) == 256
        data[lane] = [observe(a, b, frozen, counters) for a, b in pairs]
        counts[lane] = dict(
            roots=len(pairs),
            first_q0=sum(a.q == 0 for a, b in pairs),
            selected_t1_matches=sum(
                a.q == 0 and b.q == policy("primary", a.flip, b.x, frozen)
                for a, b in pairs
            ),
            first_unchanged_matches=sum(
                a.q == 0
                and not a.flip
                and b.q == policy("primary", a.flip, b.x, frozen)
                for a, b in pairs
            ),
            censored=sum(s.z is None for pair in pairs for s in pair),
        )
    output = dict(
        scope="At most two blocks. Root-perspective paired rollout proxy, no wall-clock or online claim.",
        assumptions="Conditionally uniform queries, logged continuation consistent across t, no label leakage. Independent evaluation draws telescope only in expectation.",
        protocol="t=0 first, t=1 optional. Stop -1 wins zero tie. HT 3 and 9, all roots in denominator, matched t0=q0 for second rule fit.",
        weighting="Equal lanes within each family, then equal families. Lane-stratified root bootstrap. Terminal bounds are empirical sensitivity, not confidence limits.",
        prior="Per-query t1 parent mean with sqrt(parent n) pseudo-counts, pooled historical 166+168 capped proxy.",
        features=FEATURES,
        specs=SPECS,
        history_roots=len(history),
        historical_model=frozen,
        fresh_counts=counts,
        second_decisions_given_q0=counters,
        sha256=hashes,
        **report(data),
    )
    (D / "option.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            dict(
                primary_minus_q0=output["macro"]["primary_minus_q0"],
                primary_minus_blind=output["macro"]["primary_minus_blind_single"][
                    "capped_gain"
                ],
                choices=counters["primary"],
            )
        )
    )


if __name__ == "__main__":
    tests() if sys.argv[1:] == ["--test"] else main()
