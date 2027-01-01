"""Isolated contract tests for teacher-free ReaderV13 feedback into MCTS."""

import pytest
import torch

from tools.v13.dev_return import Deployment, summarize, validate_record

SHA = "fedcba9876543210" * 4
OBS = "b" * 64


def test_uses_learned_value_instead_of_base():
    reader = lambda b: (b["l"], b["v"], -2.0, b["c"], -3.0)
    data = dict(l=torch.tensor([0.0, 1.0]), v=torch.tensor([0.75]), c=torch.ones(2, 2))
    out = Deployment(reader)(data)
    assert out["value"] is data["v"]
    assert out["logits"] is data["l"]
    assert out["capsules"] is data["c"]


def response():
    return dict(
        controller_mode="quartz_prod",
        observer_kind="plastic_ctm",
        clock="virtual",
        budget_scope="search",
        budget_us=8000,
        blocks=10,
        evaluator_loaded=True,
        evaluator_sha256=SHA,
        weights_digest=int(SHA[:16], 16),
        observer_sha256=OBS,
        chosen_idx=1,
        visit_probs=[[2, 1.0]],
        next_is_terminal=False,
        sims_total=160,
    )


@pytest.mark.parametrize(
    "overrides",
    [
        dict(weights_digest=0),
        dict(observer_sha256="x"),
        dict(evaluator_sha256="x"),
        dict(blocks=11),
        dict(clock="wall"),
        dict(controller_mode="fixed"),
        dict(visit_probs=[[3, 1.0]]),
        dict(visit_probs=[[2, 0.5], [2, 0.5]]),
        dict(blocks=0),
        dict(chosen_idx=3),
    ],
)
def test_invalid_record(overrides):
    with pytest.raises(ValueError):
        validate_record({**response(), **overrides}, SHA, OBS, [1, 2], 1)


def test_off_support_preserved_and_zero_work():
    r = response()
    assert validate_record(r, SHA, OBS, [1, 2], -1)
    r.update(blocks=0, sims_total=0, visit_probs=[[1, 1.0]])
    assert not validate_record(r, SHA, OBS, [1], -1)
    r.update(next_is_terminal=True, next_outcome_p1=-1)
    assert not validate_record(r, SHA, OBS, [1, 2], -1)
    with pytest.raises(ValueError):
        validate_record(r, SHA, OBS, [1, 2], 1)


def test_censored_is_not_draw():
    rec = summarize([{"result": x} for x in "WDLC"])
    assert rec["D"] == rec["C"] == 1
    assert rec["score_bounds"] == [0.375, 0.625]
