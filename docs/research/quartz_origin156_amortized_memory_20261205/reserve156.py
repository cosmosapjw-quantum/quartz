#!/usr/bin/env python3
"""Origin156 C07-C10 exact-rational reserves; no production integration or speed claim."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from pathlib import Path
import argparse, hashlib, json, random

if not __debug__:
    raise RuntimeError("exact witnesses must not run with Python -O")


def Q(value):
    if isinstance(value, Fraction):
        return value
    if type(value) is int:
        return Fraction(value)
    if type(value) is str:
        return Fraction(value)
    raise TypeError(
        "exact input requires Fraction, int or rational/decimal string; floats/bools are rejected"
    )


def encode(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, Affine):
        return {"a": str(value.a), "b": str(value.b)}
    if isinstance(value, dict):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return value


def shapley_two_costs(C00, C10, C01, C11):
    """Positive attribution means cost saved; negative values are retained."""
    c00, c10, c01, c11 = map(Q, (C00, C10, C01, C11))
    if min(c00, c10, c01, c11) < 0:
        raise ValueError("measured total costs must be nonnegative")
    phi_m = ((c00 - c10) + (c01 - c11)) / 2
    phi_g = ((c00 - c01) + (c10 - c11)) / 2
    assert phi_m + phi_g == c00 - c11
    return dict(
        costs={"00": c00, "10": c10, "01": c01, "11": c11},
        phi_model=phi_m,
        phi_gate=phi_g,
        total_saving=c00 - c11,
        cost_interaction=c00 - c10 - c01 + c11,
        path_marginals={
            "model_then_gate": {"model": c00 - c10, "gate": c10 - c11},
            "gate_then_model": {"model": c01 - c11, "gate": c00 - c01},
        },
        exact_efficiency=True,
    )


def impulse(a, b, lambda1, lambda2, k):
    if type(k) is not int or k < 0:
        raise ValueError("nonnegative integer index required")
    a, b, l1, l2 = map(Q, (a, b, lambda1, lambda2))
    return a * l1**k + b * l2**k


def hankel_two_mode(a, b, lambda1, lambda2):
    a, b, l1, l2 = map(Q, (a, b, lambda1, lambda2))
    h = [impulse(a, b, l1, l2, k) for k in range(5)]
    det = h[0] * h[2] - h[1] ** 2
    assert det == a * b * (l1 - l2) ** 2
    shifted = h[1] * h[3] - h[2] ** 2
    assert shifted == a * b * l1 * l2 * (l1 - l2) ** 2
    for k in range(3):
        assert h[k + 2] == (l1 + l2) * h[k + 1] - l1 * l2 * h[k]
    return dict(
        a=a,
        b=b,
        lambda1=l1,
        lambda2=l2,
        h=h,
        dynamic_markov_hankel=[[h[0], h[1]], [h[1], h[2]]],
        determinant=det,
        tail_determinant=shifted,
        scalar_dynamic_LTI_impossible=det != 0,
        scalar_LTI_even_with_free_feedthrough_impossible=shifted != 0,
        realization_class="finite-dimensional scalar-input scalar-output LTI over rational/real numbers; zero initial state",
        index="h[k]=C A^k B; separate direct feedthrough D is excluded from h[0]",
    )


@dataclass(frozen=True)
class Affine:
    a: Fraction
    b: Fraction

    def __post_init__(self):
        object.__setattr__(self, "a", Q(self.a))
        object.__setattr__(self, "b", Q(self.b))

    def __call__(self, q):
        return self.a * Q(q) + self.b


IDENTITY = Affine(1, 0)


def compose(later, earlier):
    """Chronological composition: return later(earlier(q))."""
    return Affine(later.a * earlier.a, later.a * earlier.b + later.b)


def compose_sequence(sequence):
    combined = IDENTITY
    for step in sequence:
        combined = compose(step, combined)
    return combined


def compose_balanced(sequence):
    sequence = tuple(sequence)
    if not sequence:
        return IDENTITY
    if len(sequence) == 1:
        return sequence[0]
    middle = len(sequence) // 2
    return compose(
        compose_balanced(sequence[middle:]), compose_balanced(sequence[:middle])
    )


def affine_replay(sequence, initial=0):
    q = Q(initial)
    states = [q]
    for step in sequence:
        q = step(q)
        states.append(q)
    assert compose_sequence(sequence)(initial) == states[-1]
    assert compose_balanced(sequence)(initial) == states[-1]
    return states


def softsign(value):
    x = Q(value)
    return x / (1 + abs(x))


def null_vector(matrix):
    """Exact Gaussian elimination; return one rational null vector or None."""
    if not matrix or not matrix[0]:
        raise ValueError("nonempty rectangular matrix required")
    n = len(matrix[0])
    if any(len(row) != n for row in matrix):
        raise ValueError("ragged matrix")
    original = [[Q(x) for x in row] for row in matrix]
    a = [row.copy() for row in original]
    pivots = []
    r = 0
    for col in range(n):
        selected = next((i for i in range(r, len(a)) if a[i][col] != 0), None)
        if selected is None:
            continue
        a[r], a[selected] = a[selected], a[r]
        p = a[r][col]
        a[r] = [x / p for x in a[r]]
        for i in range(len(a)):
            if i != r and a[i][col]:
                scale = a[i][col]
                a[i] = [x - scale * y for x, y in zip(a[i], a[r])]
        pivots.append(col)
        r += 1
        if r == len(a):
            break
    free = next((j for j in range(n) if j not in pivots), None)
    if free is None:
        return None
    vector = [Fraction(0) for _ in range(n)]
    vector[free] = Fraction(1)
    for row, pivot in enumerate(pivots):
        vector[pivot] = -a[row][free]
    assert any(vector) and all(
        sum(x * y for x, y in zip(row, vector)) == 0 for row in original
    )
    return vector


def weighted_mean(points, weights):
    if not points or len(points) != len(weights):
        raise ValueError("matched nonempty points and weights required")
    d = len(points[0])
    if any(len(point) != d for point in points):
        raise ValueError("point dimensions differ")
    return tuple(
        sum(Q(w) * Q(point[j]) for w, point in zip(weights, points)) for j in range(d)
    )


def compress_affine_metadata(points, weights):
    """Remove support only from an affine summary, never delete a node/payload."""
    if not points or len(points) != len(weights):
        raise ValueError("matched nonempty inputs required")
    points = tuple(tuple(Q(x) for x in p) for p in points)
    weights = tuple(Q(w) for w in weights)
    d = len(points[0])
    if any(len(p) != d for p in points):
        raise ValueError("point dimensions differ")
    if any(w < 0 for w in weights) or sum(weights) != 1:
        raise ValueError("nonnegative weights summing exactly to one required")
    original_mean = weighted_mean(points, weights)
    active = [(index, w) for index, w in enumerate(weights) if w > 0]
    steps = []
    while len(active) > d + 1:
        ids = [i for i, _ in active]
        current = [w for _, w in active]
        matrix = [[Fraction(1)] * len(active)] + [
            [points[i][j] for i in ids] for j in range(d)
        ]
        alpha = null_vector(matrix)
        assert (
            alpha is not None
            and sum(alpha) == 0
            and any(x > 0 for x in alpha)
            and any(x < 0 for x in alpha)
        )
        t = min(w / a for w, a in zip(current, alpha) if a > 0)
        updated = [w - t * a for w, a in zip(current, alpha)]
        assert (
            t > 0
            and min(updated) >= 0
            and sum(updated) == 1
            and any(w == 0 for w in updated)
        )
        next_active = [(i, w) for i, w in zip(ids, updated) if w > 0]
        assert len(next_active) < len(active)
        assert (
            weighted_mean(
                [points[i] for i, w in next_active], [w for i, w in next_active]
            )
            == original_mean
        )
        steps.append(
            dict(
                active_indices=ids,
                weights_before=current,
                alpha=alpha,
                t=t,
                weights_after=updated,
                removed_summary_indices=[i for i, w in zip(ids, updated) if w == 0],
            )
        )
        active = next_active
    assert len(active) <= d + 1 and sum(w for _, w in active) == 1
    ids = [i for i, _ in active]
    kept = [w for _, w in active]
    assert weighted_mean([points[i] for i in ids], kept) == original_mean
    return dict(
        dimension=d,
        original_points=points,
        original_weights=weights,
        original_indices=list(range(len(points))),
        surviving_summary_indices=ids,
        summary_weights=kept,
        preserved_mean=original_mean,
        initial_positive_support=sum(w > 0 for w in weights),
        final_support=len(active),
        steps=steps,
        support_bound=d + 1,
        source_nodes_or_payloads_deleted=0,
        preserved_functions="all affine functions of the supplied metadata coordinates only",
    )


def expect_error(kind, function, *args):
    try:
        function(*args)
    except kind:
        return
    raise AssertionError("invalid exact input was accepted")


def C07():
    witness = shapley_two_costs(100, 80, 90, 60)
    assert (witness["phi_model"], witness["phi_gate"], witness["total_saving"]) == (
        25,
        15,
        40,
    )
    harmful = shapley_two_costs(100, 120, 80, 110)
    assert harmful["phi_model"] == -25 and harmful["total_saving"] == -10
    checked = 0
    for values in product((0, 1, 7, 25), repeat=4):
        r = shapley_two_costs(*values)
        assert r["phi_model"] + r["phi_gate"] == r["total_saving"]
        swapped = shapley_two_costs(values[0], values[2], values[1], values[3])
        assert (
            swapped["phi_model"] == r["phi_gate"]
            and swapped["phi_gate"] == r["phi_model"]
        )
        checked += 1
    dummy = shapley_two_costs(100, 100, 90, 90)
    assert dummy["phi_model"] == 0
    expect_error(ValueError, shapley_two_costs, -1, 0, 0, 0)
    expect_error(TypeError, shapley_two_costs, 1.0, 0, 0, 0)
    return dict(
        stage="C07",
        idea="two-factor full-cost attribution",
        witness=witness,
        harmful_component_witness=harmful,
        dummy_component_witness=dummy,
        finite_cost_tables_checked=checked,
        exact_identity=True,
        input_kind="constructed exact cost tables; not observed Quartz measurements",
        scientific_limit="measurement-table counterfactual allocation, not a causal mechanism proof or equal-compute comparison",
        evidence_status={
            "derivation": "derived",
            "code": "implementation-verified with exact rational witnesses",
            "performance": "unresolved",
        },
    )


def C08():
    witness = hankel_two_mode("2/3", "3/5", "1/2", "9/10")
    assert witness["determinant"] == Fraction(8, 125) and witness[
        "tail_determinant"
    ] == Fraction(18, 625)
    checked = 0
    nonzero = 0
    for a, b, l1, l2 in product(
        (-1, 0, 1),
        (-1, 0, 1),
        (Fraction(0), Fraction(1, 2), Fraction(9, 10)),
        (Fraction(0), Fraction(1, 2), Fraction(9, 10)),
    ):
        r = hankel_two_mode(a, b, l1, l2)
        checked += 1
        nonzero += r["determinant"] != 0
    drives = list(map(Q, (1, 0, "1/2", "-1/3", 0, "2/5")))
    a, b, l1, l2 = map(Q, ("2/3", "3/5", "1/2", "9/10"))
    q1 = q2 = Fraction(0)
    outputs = []
    for t, u in enumerate(drives):
        q1 = l1 * q1 + u
        q2 = l2 * q2 + u
        y = a * q1 + b * q2
        assert y == sum(impulse(a, b, l1, l2, t - j) * drives[j] for j in range(t + 1))
        outputs.append(y)
    zero_mode = hankel_two_mode(1, 1, 0, "1/2")
    assert zero_mode["determinant"] != 0 and zero_mode["tail_determinant"] == 0
    return dict(
        stage="C08",
        idea="two-mode Hankel obstruction to scalar LTI state",
        witness=witness,
        finite_parameter_cases_checked=checked,
        nonzero_determinants=nonzero,
        two_state_convolution_witness={"drives": drives, "outputs": outputs},
        feedthrough_boundary_witness=zero_mode,
        scientific_limit="dynamic Markov sequence and scalar LTI class only; no lower bound for nonlinear/time-varying coding or arbitrary finite-horizon lookup",
        evidence_status={
            "derivation": "derived",
            "code": "implementation-verified with exact rational witnesses",
            "controller_benefit": "unresolved",
        },
    )


def C09():
    rng = random.Random(1560901)
    checked = 0
    choices = (Fraction(1, 10), Fraction(1, 2), Fraction(9, 10))
    for _ in range(100):
        maps = []
        for _ in range(3):
            lam = rng.choice(choices)
            u = Fraction(rng.randrange(-10, 11), 10)
            maps.append(Affine(lam, (1 - lam) * u))
        a, b, c = maps
        assert compose(c, compose(b, a)) == compose(compose(c, b), a)
        for f in maps:
            assert compose(f, IDENTITY) == f == compose(IDENTITY, f)
        q = Fraction(rng.randrange(-10, 11), 10)
        states = affine_replay(maps, q)
        assert all(abs(x) <= 1 for x in states)
        checked += 1
    f, g = Affine("1/2", "1/2"), Affine("9/10", 0)
    assert compose(g, f) != compose(f, g)
    observations = [
        (
            Fraction((k % 7) - 3),
            Fraction(((3 * k) % 7) - 3),
            Fraction(((2 * k) % 9) - 4),
            Fraction(((5 * k) % 9) - 4),
        )
        for k in range(12)
    ]
    channels = []
    for index, lam in enumerate((Fraction(1, 2), Fraction(9, 10))):
        drives = [
            softsign(row[index * 2]) * softsign(row[index * 2 + 1])
            for row in observations
        ]
        sequence = [Affine(lam, (1 - lam) * u) for u in drives]
        states = affine_replay(sequence, 0)
        chunks = [
            compose_sequence(sequence[i : i + 4]) for i in range(0, len(sequence), 4)
        ]
        assert (
            compose_sequence(chunks)
            == compose_sequence(sequence)
            == compose_balanced(sequence)
        )
        channels.append(
            dict(
                lambda_value=lam,
                frozen_drives=drives,
                serial_states=states,
                total_transform=compose_sequence(sequence),
                chunk_transforms=chunks,
                final=states[-1],
            )
        )
    return dict(
        stage="C09",
        idea="ordered affine segment composition for exact offline trace replay",
        identity=IDENTITY,
        noncommutative_witness={
            "f": f,
            "g": g,
            "g_after_f": compose(g, f),
            "f_after_g": compose(f, g),
        },
        exact_associative_cases_checked=checked,
        trace_channels=channels,
        scientific_limit="frozen observed drives; no native float bitwise equality, online feedback equivalence, changed-cost equivalence, or speedup claim",
        evidence_status={
            "derivation": "derived",
            "code": "implementation-verified with exact rational replay",
            "production_integration": "reserve only",
        },
    )


def C10():
    one = compress_affine_metadata([(0,), (1,), (2,)], [Fraction(1, 3)] * 3)
    assert one["preserved_mean"] == (Fraction(1),) and one["final_support"] == 1
    before = sum(
        w * p[0] ** 2 for w, p in zip(one["original_weights"], one["original_points"])
    )
    after = sum(
        w * one["original_points"][i][0] ** 2
        for i, w in zip(one["surviving_summary_indices"], one["summary_weights"])
    )
    assert before == Fraction(5, 3) and after == 1 and before != after
    two = compress_affine_metadata(
        [(0, 0), (1, 0), (1, 1), (0, 1), ("1/2", "1/2")], [Fraction(1, 5)] * 5
    )
    rng = random.Random(1561001)
    checked = 0
    eliminations = 0
    for d in range(5):
        for _ in range(30):
            n = rng.randrange(1, d + 9)
            points = [
                tuple(
                    Fraction(rng.randrange(-5, 6), rng.randrange(1, 5))
                    for j in range(d)
                )
                for i in range(n)
            ]
            integers = [rng.randrange(0, 7) for _ in range(n)]
            if not any(integers):
                integers[0] = 1
            weights = [Fraction(x, sum(integers)) for x in integers]
            original_points = tuple(points)
            original_weights = tuple(weights)
            result = compress_affine_metadata(points, weights)
            assert (
                tuple(points) == original_points and tuple(weights) == original_weights
            )
            assert (
                result["final_support"] <= d + 1
                and result["source_nodes_or_payloads_deleted"] == 0
            )
            assert (
                len(result["steps"])
                <= result["initial_positive_support"] - result["final_support"]
            )
            eliminations += len(result["steps"])
            checked += 1
    assert null_vector([[1, 0], [0, 1]]) is None
    v = null_vector([[1, 1, 1], [0, 1, 2]])
    assert v == [Fraction(1), Fraction(-2), Fraction(1)]
    expect_error(
        ValueError,
        compress_affine_metadata,
        [(0,), (1,)],
        [Fraction(1, 2), Fraction(1, 3)],
    )
    expect_error(ValueError, compress_affine_metadata, [(0,), (1,)], [-1, 2])
    expect_error(
        ValueError, compress_affine_metadata, [(0,), (1, 2)], [Fraction(1, 2)] * 2
    )
    expect_error(TypeError, compress_affine_metadata, [(0.0,)], [1])
    return dict(
        stage="C10",
        idea="constructive convex-support elimination for affine metadata",
        one_dimensional_witness=one,
        two_dimensional_witness=two,
        nonlinear_nonpreservation_witness={
            "function": "x squared",
            "before": before,
            "after": after,
            "mean": one["preserved_mean"],
        },
        finite_convex_inputs_checked=checked,
        actual_elimination_rounds=eliminations,
        scientific_limit="summary coordinates and affine observables only; no payload/state identity merging, nonlinear future utility preservation, or optimal minimum support claim",
        evidence_status={
            "derivation": "derived",
            "code": "implementation-verified with exact rational Gaussian elimination",
            "search_performance": "unresolved",
        },
    )


RUNNERS = {"C07": C07, "C08": C08, "C09": C09, "C10": C10}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", *RUNNERS], default="all")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("results.json")
    )
    args = parser.parse_args()
    stages = list(RUNNERS) if args.stage == "all" else [args.stage]
    results = [RUNNERS[stage]() for stage in stages]
    output = dict(
        schema="origin156_exact_reserves/v1",
        date_kst="2026-12-05",
        status="exact_finite_witnesses_verified",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        arithmetic="Python Fraction; no floating-point theorem check",
        stages=results,
        source_scope="local reserve_agent only",
        new_native_queries=0,
        new_games=0,
        new_fits=0,
        production_algorithm_changed=False,
        global_mathematical_novelty_claimed=False,
        corpus_novelty_scope="Root reports no previous Shapley/Hankel/Caratheodory/affine-monoid construction in reviewed Quartz corpus; this agent does not claim independent exhaustive corpus search.",
        excluded_as_not_new=["Neyman allocation", "directed asymmetric lag"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".partial")
    temporary.write_text(
        json.dumps(encode(output), sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(args.output)
    print(
        json.dumps(
            {
                "status": output["status"],
                "stages": stages,
                "output": str(args.output),
                "source_sha256": output["source_sha256"],
                "new_native_queries": 0,
                "new_games": 0,
                "new_fits": 0,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
