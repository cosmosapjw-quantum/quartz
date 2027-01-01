"""Meaningful mathematical/gradient checks; native protocol checked separately."""

import math
import pytest
import research154 as R


def test_alias_floor_and_unvisited_reference_are_explicit():
    state = {
        "legal": [
            {"move_id": 11, "policy_idx": 0},
            {"move_id": 12, "policy_idx": 0},
            {"move_id": 13, "policy_idx": 1},
            {"move_id": 14, "policy_idx": 2},
        ]
    }
    search = {
        "root_value": -0.1,
        "root_action_scores": [
            {"move_id": 11, "policy_idx": 0, "visits": 3, "q": 0.8},
            {"move_id": 12, "policy_idx": 0, "visits": 1, "q": -0.2},
            {"move_id": 13, "policy_idx": 1, "visits": 2, "q": 0.4},
            {"move_id": 14, "policy_idx": 2, "visits": 0, "q": None},
        ],
    }
    p = R.reference_proxy(state, search)
    assert p["class_min"] == {"0": -0.2, "1": 0.4, "2": -0.1}
    assert p["alias_floor"] == pytest.approx(0.4)
    assert p["typed"][-1]["imputed"] and p["visited_fraction"] == 0.75
    assert p["uniform_true_score_error_bound"] is None
    search["root_action_scores"][0]["policy_idx"] = 2
    with pytest.raises(AssertionError):
        R.reference_proxy(state, search)


def test_gap_gradient_matches_independent_finite_difference():
    torch = R.L.torch_runtime()

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.z = torch.nn.Parameter(torch.tensor([0.1, 0.2]))
            self.v = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, x):
            return self.z.expand(len(x), -1), self.v.expand(len(x))

    proxy = {
        "class_min": {"0": 0.7, "1": -0.3},
        "qstar": 0.7,
        "vstar": 0.7,
        "alias_floor": 0.0,
        "visited_fraction": 1.0,
    }
    gap = R.gap_tensors([proxy], 2)
    data = (
        torch.zeros(1, 256),
        torch.ones(1, 2, dtype=torch.bool),
        torch.tensor([[0.5, 0.5]]),
        torch.zeros(1),
    )
    net = Net()
    loss = R.loss_parts(net, data, gap, 1.0)[0] - R.loss_parts(net, data, gap, 0.0)[0]
    loss.backward()
    assert float(loss.detach()) == pytest.approx(1.1, abs=2e-7)
    assert net.z.grad.tolist() == pytest.approx([-1.0, 1.0], abs=1e-7)
    for i in (0, 1):
        original = float(net.z[i])
        eps = 1e-3
        values = []
        with torch.no_grad():
            for sign in (-1, 1):
                net.z[i] = original + sign * eps
                values.append(
                    float(
                        R.loss_parts(net, data, gap, 1.0)[0]
                        - R.loss_parts(net, data, gap, 0.0)[0]
                    )
                )
            net.z[i] = original
        assert (values[1] - values[0]) / (2 * eps) == pytest.approx(
            (-1.0, 1.0)[i], abs=1e-4
        )


def test_tied_best_nonconvexity_is_retained_without_one_hot_target():
    torch = R.L.torch_runtime()
    p = {
        "class_min": {"0": 1.0, "1": 1.0, "2": 0.0},
        "qstar": 1.0,
        "vstar": 1.0,
        "alias_floor": 0.0,
        "visited_fraction": 1.0,
    }
    g = R.gap_tensors([p], 3)
    assert g["best"].tolist() == [[True, True, False]]

    def hinge(z):
        z = torch.tensor([z])
        best = z.masked_fill(~g["best"], -1e9).max(1).values
        return float((g["gap"] + z - best[:, None]).max())

    assert hinge([1.0, 0.0, 0.0]) == 0 and hinge([0.0, 1.0, 0.0]) == 0
    assert hinge([0.5, 0.5, 0.0]) == 0.5


def test_actual_smallnet_backward_changes_parameters_with_finite_gradient():
    torch = R.L.torch_runtime()
    torch.manual_seed(1540602)
    net = R.L.Net(3)
    x = torch.arange(512, dtype=torch.float32).reshape(2, 256) / 512
    data = (
        x,
        torch.ones(2, 3, dtype=torch.bool),
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        torch.tensor([0.5, -0.5]),
    )
    p = {
        "class_min": {"0": 1.0, "1": 0.0, "2": -0.5},
        "qstar": 1.0,
        "vstar": 1.0,
        "alias_floor": 0.0,
        "visited_fraction": 1.0,
    }
    g = R.gap_tensors([p, p], 3)
    before = [v.detach().clone() for v in net.parameters()]
    loss = R.loss_parts(net, data, g, 0.25)[0]
    loss.backward()
    assert all(
        v.grad is not None and bool(torch.isfinite(v.grad).all())
        for v in net.parameters()
    )
    torch.optim.SGD(net.parameters(), lr=0.08).step()
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))


def test_native_game_and_cost_design_cardinalities(monkeypatch):
    lanes = ["tictactoe"] + ["chess" + str(i) for i in range(22)]
    monkeypatch.setattr(R, "lanes", lambda: lanes)
    monkeypatch.setattr(R, "roots", lambda lane, split: [{"id": lane + ":play0"}])
    games = R.game_specs()
    assert len(games) == 368 and len({x["id"] for x in games}) == 368
    assert sum(x["kind"] == "weight" for x in games) == 276
    for window in (0, 1):
        cells = R.cost_specs(window)
        assert len(cells) == 1472 and len({x["id"] for x in cells}) == 1472
        assert all(x["window"] == window for x in cells)
