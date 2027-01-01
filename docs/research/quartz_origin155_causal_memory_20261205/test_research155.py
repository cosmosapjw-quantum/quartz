"""Independent finite contracts for the new155 driver and fixed-gate bound."""

import math
import random
import pytest
import research155 as R
import gate155 as G


def test_typed_reference_alias_and_missing_scores():
    legal = [
        {"move_id": 10, "policy_idx": 0},
        {"move_id": 20, "policy_idx": 0},
        {"move_id": 30, "policy_idx": 1},
    ]
    state = {"legal": legal}
    rows = [
        {**legal[0], "q": -0.5, "visits": 2},
        {**legal[1], "q": 0.8, "visits": 3},
        {**legal[2], "q": None, "visits": 0},
    ]
    p = R.reference_proxy(state, {"root_action_scores": rows, "root_value": 0.2})
    assert p["class_min"] == {"0": -0.5, "1": 0.2}
    assert p["qstar"] == 0.8 and p["vstar"] == 0.2
    assert p["alias_floor"] == pytest.approx(0.6)
    assert p["visited_fraction"] == pytest.approx(2 / 3)
    assert p["typed"][-1]["imputed"] and p["uniform_true_score_error_bound"] is None


def test_gate_input_radius_bound_and_strict_sign():
    rng = random.Random(155)
    for _ in range(64):
        a = G.artifact(
            [[rng.uniform(-2, 2) for _ in range(12)] for _ in range(8)],
            [rng.uniform(-1, 1) for _ in range(8)],
            [rng.uniform(-2, 2) for _ in range(8)],
            rng.uniform(-1, 1),
        )
        x = [rng.uniform(-3, 3) for _ in range(12)]
        q = G.routing_sensitivity(a, x)
        for delta in (0.0, 1e-8, 0.01, 1.0):
            xx = [v + rng.uniform(-delta, delta) for v in x]
            changed = G.predict(a, xx)
            assert (
                abs(changed - q["score_ms"])
                <= q["input_linf_lipschitz_ms"] * delta + 1e-13
            )
            if (
                q["strict_raw_route_radius"] is not None
                and delta < q["strict_raw_route_radius"]
            ):
                assert (changed > 0) == (q["score_ms"] > 0)
    a = G.artifact([[0.0] * 12 for _ in range(8)], [0.0] * 8, [0.0] * 8, -1.0)
    q = G.routing_sensitivity(a, [0.0] * 12)
    assert (
        q["constant_gate"]
        and q["strict_raw_route_radius"] is None
        and q["score_ms"] == -1.0
    )


def test_cost_design_has_exact_balanced_cross_product():
    for w in (0, 1):
        rows = R.cost_specs(w)
        assert len(rows) == 23 * 4 * 2 * 2 * 5
        ids = [v["id"] for v in rows]
        assert len(set(ids)) == len(ids)
        contexts = {
            tuple(v[k] for k in ("lane", "context", "cap", "resource")) for v in rows
        }
        assert len(contexts) == 23 * 4 * 2 * 2
        for ctx in contexts:
            subset = [
                v
                for v in rows
                if tuple(v[k] for k in ("lane", "context", "cap", "resource")) == ctx
            ]
            assert {v["arm"] for v in subset} == {"F", "M", "G", "C", "Z"}


def test_gate_predict_rejects_invalid_feature_contract():
    a = G.artifact([[0.0] * 12 for _ in range(8)], [0.0] * 8, [0.0] * 8, 0.0)
    with pytest.raises(AssertionError):
        G.predict(a, [0.0] * 11)
    with pytest.raises(AssertionError):
        G.predict(a, [math.nan] + [0.0] * 11)
