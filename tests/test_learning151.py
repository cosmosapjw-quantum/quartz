"""Focused Origin151 contracts: data leakage, auxiliary contrast and finite guards."""

from pathlib import Path
import copy
import sys
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/p2"))
from learning151 import (
    aggregate_native,
    tensors_native,
    root_loss,
    auxiliary_contrast,
    project_correction,
    lc_step,
    nn7_maps,
    nn7_transform,
    nn7_orbit_key,
    filter_validation,
    aggregate_nn7,
)


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.policy = torch.nn.Linear(2, 2)
        self.value = torch.nn.Linear(2, 1)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.policy(x), torch.tanh(self.value(x)).squeeze(-1)


def fixture():
    torch.manual_seed(15151)
    net = TinyNet().double()
    x = torch.tensor([[0.2, -0.7], [0.3, 0.4]], dtype=torch.float64)
    mask = torch.ones(2, 2, dtype=torch.bool)
    pe = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=torch.float64)
    pq = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    ve = torch.tensor([-0.3, 0.4], dtype=torch.float64)
    vq = torch.tensor([1.0, -1.0], dtype=torch.float64)
    w = torch.tensor([2.0, 1.0], dtype=torch.float64)
    root = x, mask, pe, ve, w
    aux = dict(
        x=x,
        mask=mask,
        empirical_policy=pe,
        exact_policy=pq,
        empirical_value=ve,
        exact_value=vq,
        weights=w,
    )
    return net, root, aux


def test_weighted_duplicate_mean_keeps_gradient_and_legal_aliases():
    rows = [
        ([0.2, -0.7], [0, 0, 1], [0.25, 0.25, 0.5], 1.0, 2.0),
        ([0.2, -0.7], [0, 0, 1], [0.5, 0.5, 0.0], -1.0, 1.0),
    ]
    collapsed, receipt = aggregate_native(rows)
    assert len(collapsed) == 1 and collapsed[0][-1] == 3.0
    assert receipt["raw_rows"] == 2
    net, _, _ = fixture()
    a = tensors_native(rows, 2, dtype=torch.float64)
    b = tensors_native(collapsed, 2, dtype=torch.float64)
    la, lb = root_loss(net, a), root_loss(net, b)
    ga = torch.autograd.grad(la, tuple(net.parameters()))
    gb = torch.autograd.grad(lb, tuple(net.parameters()))
    assert float((la - lb).detach()) == pytest.approx(8 / 9, abs=1e-12)
    assert all(torch.allclose(x, y, atol=1e-12, rtol=1e-12) for x, y in zip(ga, gb))


def test_aux_contrast_one_forward_detached_targets_matches_formula():
    net, _, aux = fixture()
    aux = {
        k: (
            v.clone().requires_grad_()
            if k
            in ("empirical_policy", "exact_policy", "empirical_value", "exact_value")
            else v
        )
        for k, v in aux.items()
    }
    net.calls = 0
    loss = auxiliary_contrast(net, aux)
    assert net.calls == 1
    grads = torch.autograd.grad(loss, tuple(net.parameters()), retain_graph=True)
    target_grads = torch.autograd.grad(
        loss,
        [
            aux[k]
            for k in (
                "empirical_policy",
                "exact_policy",
                "empirical_value",
                "exact_value",
            )
        ],
        allow_unused=True,
    )
    assert all(x is None for x in target_grads)
    logits, value = net(aux["x"])
    logp = torch.log_softmax(logits.masked_fill(~aux["mask"], -1e9), 1)
    dp = aux["exact_policy"].detach() - aux["empirical_policy"].detach()
    ze, zb = aux["exact_value"].detach(), aux["empirical_value"].detach()
    direct = (
        (-(dp * logp).sum(1) + 2 * (zb - ze) * value + ze.square() - zb.square())
        * aux["weights"]
    ).sum() / aux["weights"].sum()
    expected = torch.autograd.grad(direct, tuple(net.parameters()))
    assert all(
        torch.allclose(a, b, atol=1e-12, rtol=1e-12) for a, b in zip(grads, expected)
    )


def test_equal_aux_targets_zero_correction():
    net, _, aux = fixture()
    aux["exact_policy"] = aux["empirical_policy"].clone()
    aux["exact_value"] = aux["empirical_value"].clone()
    loss = auxiliary_contrast(net, aux)
    grads = torch.autograd.grad(loss, tuple(net.parameters()))
    assert float(loss.detach()) == 0.0
    assert all(torch.count_nonzero(g) == 0 for g in grads)


def test_projection_sign_norm_cap_and_zero_root():
    g = [torch.tensor([1.0, 0.0], dtype=torch.float64)]
    a = [torch.tensor([-1000.0, 4.0], dtype=torch.float64)]
    guarded, info = project_correction(g, a, kappa=1.0)
    assert float(guarded[0] @ g[0]) >= -1e-14
    assert float(guarded[0].norm()) <= 1.0 + 1e-14
    zero, _ = project_correction([torch.zeros_like(g[0])], a, kappa=1.0)
    assert torch.count_nonzero(zero[0]) == 0


def test_empty_aux_is_exact_baseline_sgd():
    net, root, _ = fixture()
    expected = copy.deepcopy(net)
    grad = torch.autograd.grad(root_loss(expected, root), tuple(expected.parameters()))
    with torch.no_grad():
        for p, g in zip(expected.parameters(), grad):
            p.add_(g, alpha=-0.08)
    log = lc_step(net, root, None, lr=0.08, lam=0.5, kappa=1.0)
    assert log["empty_aux_fallback"]
    assert all(
        torch.equal(a, b) for a, b in zip(net.parameters(), expected.parameters())
    )


def test_finite_trial_guard_uses_current_root_baseline():
    net, root, aux = fixture()
    before = float(root_loss(net, root).detach())
    log = lc_step(net, root, aux, lr=1e6, lam=0.5, kappa=1.0)
    after = float(root_loss(net, root).detach())
    assert after <= log["baseline_root_loss"] + 1e-7
    assert log["baseline_root_loss"] <= before + 1e-7
    assert log["root_before"] == pytest.approx(before)
    assert log["forward_passes"] >= 2 and log["backward_passes"] == 2
    assert log["actual_root_loss"] == pytest.approx(after)
    assert log["root_trials"] and log["correction_trials"]


def test_nonfinite_aux_is_not_silently_accepted():
    net, root, aux = fixture()
    aux["exact_policy"][0, 0] = float("nan")
    with pytest.raises((ValueError, FloatingPointError)):
        lc_step(net, root, aux, lr=0.08, lam=0.5, kappa=1.0)


def nnrow(board, player=1, policy=None, value=1.0):
    if policy is None:
        policy = np.ones(49, dtype=np.float32)
        policy[np.asarray(board) != 0] = 0
        policy /= policy.sum()
    return dict(
        board=list(board),
        player=player,
        policy=np.asarray(policy, dtype=np.float32),
        value=value,
        opening_family="fixed_example",
        source="synthetic_contract",
    )


def test_nn7_d4_transform_and_side_identity():
    board = [0] * 49
    board[1], board[16], board[37] = 1, -1, 1
    row = nnrow(board, -1)
    key = nn7_orbit_key(board, -1)
    assert nn7_orbit_key(board, 1) != key
    for mapping in nn7_maps():
        b, p = nn7_transform(board, row["policy"], mapping)
        assert nn7_orbit_key(b, -1) == key
        assert p.sum() == pytest.approx(1.0)
        assert np.all(p[np.asarray(b) != 0] == 0)


def test_validation_excludes_training_orbit_before_augmentation():
    board = [0] * 49
    board[1], board[16], board[37] = 1, -1, 1
    row = nnrow(board, -1)
    b, p = nn7_transform(board, row["policy"], nn7_maps()[3])
    same = nnrow(b, -1, p)
    other_board = board.copy()
    other_board[12] = -1
    other = nnrow(other_board, 1)
    kept, receipt = filter_validation([row], [same, other])
    assert len(kept) == 1
    assert receipt["validation_original"] == 2
    assert receipt["excluded_train_orbit"] == 1
    assert nn7_orbit_key(kept[0]["board"], kept[0]["player"]) != nn7_orbit_key(
        board, -1
    )


def test_nn7_aggregation_records_multiplicity_without_bn_identity_claim():
    board = [0] * 49
    board[1], board[16] = 1, -1
    row = nnrow(board, 1, value=1.0)
    second = nnrow(board, 1, value=-1.0)
    records, receipt = aggregate_nn7([row, second])
    assert len(records) == 1
    assert records[0]["value"] == pytest.approx(0.0)
    assert records[0]["multiplicity"] == 2
    assert receipt["gradient_identity_with_training_bn"] is False


def test_teacher_loader_replays_natural_terminal_and_value_perspective(tmp_path):
    import json
    from exit_train import load_records

    game = dict(
        opening_id="O4_0_7_1_8",
        x_black=True,
        x_score=1.0,
        moves=[
            dict(best=2, side="X", pi=[[2, 1.0]]),
            dict(best=9, side="Y", pi=[[9, 1.0]]),
            dict(best=3, side="X", pi=[[3, 1.0]]),
        ],
    )
    p = tmp_path / "teacher.jsonl"
    p.write_text(json.dumps(game) + "\n")
    rows, receipt = load_records([p])
    assert [r["value"] for r in rows] == [1.0, -1.0, 1.0]
    assert receipt["games"] == 1 and receipt["records"] == 3


def test_teacher_loader_rejects_censored_score_as_terminal_label(tmp_path):
    import json
    from exit_train import load_records

    game = dict(
        opening_id="O4_0_7_1_8",
        x_black=True,
        x_score=0.5,
        moves=[dict(best=2, side="X", pi=[[2, 1.0]])],
    )
    p = tmp_path / "censored.jsonl"
    p.write_text(json.dumps(game) + "\n")
    with pytest.raises(ValueError, match="censored"):
        load_records([p])


@pytest.mark.parametrize("tolerance", [float("nan"), float("inf"), -1e-7])
def test_nonfinite_or_negative_tolerance_rejected(tolerance):
    net, root, aux = fixture()
    before = [p.detach().clone() for p in net.parameters()]
    with pytest.raises(ValueError):
        lc_step(net, root, aux, tolerance=tolerance)
    assert all(torch.equal(a, b) for a, b in zip(before, net.parameters()))


def test_balanced_sampler_is_identity_when_orbits_already_equal():
    from learning151 import choose_nn7_sampler

    board = [0] * 49
    board[1] = 1
    board[16] = -1
    one = nnrow(board, 1)
    board2 = board.copy()
    board2[37] = 1
    rows = [one, nnrow(board2, -1)]
    fit, receipt = choose_nn7_sampler(rows, "balanced")
    assert fit is rows
    assert receipt["identity_fallback"] and not receipt["sampling_distribution_changed"]
    assert receipt["input_order_preserved"]
