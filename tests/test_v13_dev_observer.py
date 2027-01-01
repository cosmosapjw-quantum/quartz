"""No GPU or external traces needed."""

import math

import pytest
import torch

from tools.v13.dev_observer import (
    Feedback,
    KINDS,
    history_weights,
    mixture,
    nll,
    signals,
    split,
    stat,
)


def path():
    return [
        dict(
            value_before=i / 10,
            value_after=(i + 1) / 10,
            top_before=i % 2,
            top_after=(i + 1) % 2,
            sims=16,
            action="CpuFastBlock",
            observed=False,
        )
        for i in range(10)
    ]


def test_telemetry_target_delay_and_no_identity_or_timing():
    raw = path()
    for i, b in enumerate(raw):
        b.update(
            top_before=b["top_before"] + 9,
            top_after=b["top_after"] + 9,
            cost_ns=1000 * i,
        )
    assert signals(raw) == signals(path())
    old, y = signals(raw)
    raw[-1].update(top_after=raw[-1]["top_before"], value_after=0.3)
    new, changed = signals(raw)
    assert old == new and y[:-1] == changed[:-1] and y[-1] != changed[-1]
    assert len(new) == 9 and len(new[0]) == 19
    assert all(
        row[4] == truth[0] and row[2] == truth[1] for row, truth in zip(new[1:], y)
    )


@pytest.mark.parametrize(
    "field,value",
    [("sims", 0), ("action", "Stop"), ("top_before", 5), ("value_after", math.nan)],
)
def test_invalid_trace(field, value):
    raw = path()
    raw[2][field] = value
    with pytest.raises(ValueError):
        signals(raw)


def test_family_and_history_disjoint():
    keys = [(1, lane) for lane in ("gomoku7", "gomoku15_omok", "othello6", "othello8")]
    assert split(keys, list("abcd"), "gomoku") == ([2, 3], [0, 1])
    with pytest.raises(ValueError):
        split(keys, list("abca"), "gomoku")
    torch.testing.assert_close(
        history_weights(["a", "b", "b"]), torch.tensor([0.5, 0.25, 0.25])
    )


@pytest.mark.parametrize("kind", KINDS)
def test_model_causality_and_root_reset(kind):
    torch.manual_seed(22)
    x = torch.randn(2, 9, 19)
    net = Feedback(kind)
    p = net(x)
    changed = x.clone()
    changed[:, 4:] *= -1
    torch.testing.assert_close(net(changed)[:, :4], p[:, :4])
    torch.testing.assert_close(net(x[:, :4]), p[:, :4])
    assert torch.isfinite(p).all() and p[..., 0].min() >= 0 and p[..., 0].max() <= 1
    p.mean().backward()
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters()
    )


def test_stat_absent_condition_fallback():
    x = torch.zeros(1, 2, 19)
    y = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    torch.testing.assert_close(
        stat(x, y, torch.ones(1), x + 1), torch.full_like(y, 0.5)
    )


def test_mixture_delayed_observations_and_bound():
    x = torch.zeros(2, 9, 19)
    y = torch.zeros(2, 9, 2)
    y[1, :, 0] = x[1, 1:, 4] = 1
    experts = [torch.full_like(y, p) for p in (0.1, 0.3, 0.7, 0.9)]
    observed = mixture(experts, x)
    torch.testing.assert_close(observed[0, 0], observed[1, 0])
    assert observed[0, 1, 0] < 0.5 < observed[1, 1, 0]
    losses = torch.stack([nll(p, y).sum(1) for p in experts])
    torch.testing.assert_close(
        nll(observed, y).sum(1), math.log(4) - torch.logsumexp(-losses, dim=0)
    )
    with pytest.raises(ValueError):
        mixture([torch.zeros_like(y)], x)
