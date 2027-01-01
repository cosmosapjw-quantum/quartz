"""Contracts whose regression would change the scientific estimand."""

import copy
import pytest
import research153 as R


def response(physical=True):
    r = {
        "model_bytes": 100,
        "model_digest": "abc",
        "model_digest_kind": "fnv1a64_noncryptographic_bytes_index",
        "n_actions": 9,
        "requested_iters": 4,
        "iterations": 7,
        "physical_budget_used": 4,
        "evaluator_calls": 4,
        "root_evaluator_calls": 1,
        "iteration_evaluator_calls": 3,
        "revalidation_forwards": 0,
        "work_tokens_used": 7,
        "root_visits": 7,
        "physical_cap": 4,
        "logical_limit": 8,
        "stop_reason": "physical_evaluator_cap",
        "root_value": 0.0,
        "memory": {
            k: 0
            for k in (
                "initial_live_visits",
                "initial_live_w",
                "initial_live_m2",
                "historical_visits_imported",
                "stale_evaluator_hits",
            )
        },
    }
    if not physical:
        r.update(
            iterations=4,
            physical_cap=None,
            logical_limit=4,
            root_visits=4,
            work_tokens_used=4,
            stop_reason="logical_iteration_cap",
        )
    return {"search": r}


def validate(monkeypatch, r, arm="reinvest153"):
    monkeypatch.setattr(R.L, "same_state", lambda *a, **kw: None)
    return R.validate_search(
        {}, r, arm, {"bytes": 100, "native_digest": "abc", "n_actions": 9}, 4
    )


def test_physical_cap_permits_more_logical_steps(monkeypatch):
    assert validate(monkeypatch, response())["iterations"] == 7


def test_root_is_part_of_paid_budget(monkeypatch):
    r = response()
    r["search"].update(
        physical_budget_used=5, evaluator_calls=5, iteration_evaluator_calls=4
    )
    with pytest.raises(AssertionError):
        validate(monkeypatch, r)


def test_terminal_free_simulations_still_have_finite_cap(monkeypatch):
    r = response()
    r["search"].update(iterations=9, work_tokens_used=9, root_visits=9)
    with pytest.raises(AssertionError):
        validate(monkeypatch, r)


def test_stop_reason_is_bound_to_exhausted_resource(monkeypatch):
    r = response()
    r["search"]["stop_reason"] = "logical_safety_cap"
    with pytest.raises(AssertionError):
        validate(monkeypatch, r)


def test_incomplete_fixed_logical_run_is_not_accepted(monkeypatch):
    r = response(False)
    r["search"].update(iterations=3, root_visits=3, work_tokens_used=3)
    with pytest.raises(AssertionError):
        validate(monkeypatch, r, "fresh153")


def test_native_terminal_receipt(monkeypatch):
    r = response()
    r["search"].update(
        iterations=0,
        work_tokens_used=0,
        root_visits=0,
        physical_budget_used=0,
        evaluator_calls=0,
        root_evaluator_calls=0,
        iteration_evaluator_calls=0,
        stop_reason="native_terminal",
    )
    for field in ("model_bytes", "model_digest", "model_digest_kind"):
        r["search"].pop(field)
    monkeypatch.setattr(R.L, "same_state", lambda *a, **kw: None)
    assert (
        R.validate_search(
            {"terminal": True},
            r,
            "reinvest153",
            {"bytes": 100, "native_digest": "abc", "n_actions": 9},
            4,
        )["evaluator_calls"]
        == 0
    )


def test_fixed_logical_cannot_use_physical_limit(monkeypatch):
    with pytest.raises(AssertionError):
        validate(monkeypatch, response(), "lazy153")
    assert validate(monkeypatch, response(False), "lazy153")["iterations"] == 4


@pytest.mark.parametrize(
    "field",
    ["initial_live_visits", "historical_visits_imported", "stale_evaluator_hits"],
)
def test_old_evidence_cannot_enter_fresh_statistics(monkeypatch, field):
    r = response()
    r["search"]["memory"][field] = 1
    with pytest.raises(AssertionError):
        validate(monkeypatch, r)


def test_mismatched_model_identity_is_rejected(monkeypatch):
    r = response()
    r["search"]["model_digest"] = "old"
    with pytest.raises(AssertionError):
        validate(monkeypatch, r)


def test_unknown_outcome_is_not_loss_or_draw():
    out = R.bounds([{"candidate_outcome": 1}, {"candidate_outcome": None}])
    assert (
        out["bounds"] == [0.0, 1.0]
        and out["unknown"] == 1
        and out["D"] == 0
        and out["L"] == 0
    )
    assert R.bounds([])["bounds"] == [-1.0, 1.0]


def test_rule_family_mapping_keeps_gomoku_out_of_go():
    assert R.family("gomoku15_renju") == R.family("rapfi15") == "gomoku"
    assert R.family("go19_kr") == "go"
    assert R.family("chess960") == "chess"
