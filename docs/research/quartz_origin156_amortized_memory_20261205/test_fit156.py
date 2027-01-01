"""Behavioral156 checks using real Torch and the retained actual SmallNet format.

Verification fits have no campaign evidence credit. API may be supplied by
QUARTZ_FIT156_TEST_API for integrated checks against the root's frozen module.
"""

import copy
import importlib
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import fit_test_api156 as fixture_api
import fit156 as F

R = importlib.import_module(os.environ.get("QUARTZ_FIT156_TEST_API", "fit_test_api156"))


@pytest.fixture
def artifact_dir(request, tmp_path):
    root = os.environ.get("QUARTZ_FIT156_TEST_ARTIFACTS")
    if not root:
        return tmp_path / "fit"
    path = Path(root) / request.node.name.replace("[", "_").replace("]", "")
    assert not path.exists(), "earlier verification artifacts must be retained"
    return path


def fixture(*args, **kwargs):
    return fixture_api.fixture_data(*args, **kwargs)


def record(path, value):
    path.mkdir(parents=True, exist_ok=True)
    (path / "observations.json").write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )


def independently_train(net, data, gaps, lam=0.0):
    torch = R.L.torch_runtime()
    opt = torch.optim.SGD(net.parameters(), lr=0.08)
    arrays = {name: [] for name, _ in net.named_parameters()}
    objectives = []
    for step in range(48):
        opt.zero_grad(set_to_none=True)
        loss = R.loss_parts(net, data, gaps, lam)[0]
        loss.backward()
        objectives.append(float(loss.detach()))
        for name, param in net.named_parameters():
            arrays[name].append(param.grad.detach().numpy().copy())
        opt.step()
    return {name: np.stack(v) for name, v in arrays.items()}, objectives


@pytest.mark.parametrize("mode", ["F", "M", "G", "T", "B", "D"])
def test_ordinary_actual_sgd_and_original_streams(mode, artifact_dir):
    net, data, gaps = fixture(zero_model=False)
    ref = copy.deepcopy(net)
    original, objectives = independently_train(
        ref, data, gaps, 0.25 if mode == "D" else 0.0
    )
    result = F.actual_fit(net, data, gaps, mode, artifact_dir, api=R)
    assert R.L.bytes_net(net, 2) == R.L.bytes_net(ref, 2)
    assert result["primary_optimizer_updates"] == result["backward_passes"] == 48
    assert result["total_autograd_backward_calls"] == 48
    assert [r["objective"] for r in result["step_receipts"]] == objectives
    manifest = F.verify_archive(result["gradient_archive"]["path"])
    assert manifest["stream_steps"] == {"primary": list(range(1, 49))}
    with np.load(result["gradient_archive"]["path"], allow_pickle=False) as saved:
        for name, array in original.items():
            assert saved["primary." + name].tobytes() == array.tobytes()


def test_P_exact_parent_arithmetic_and_gradients(artifact_dir):
    parent = importlib.import_module("fit155")
    net, data, gaps = fixture(target=[0.9, 0.1])
    old = copy.deepcopy(net)
    actual = F.actual_fit(net, data, gaps, "P", artifact_dir / "new", api=R)
    previous = parent.actual_fit(old, data, gaps, "P", artifact_dir / "parent")
    assert R.L.bytes_net(net, 2) == R.L.bytes_net(old, 2)
    assert actual["acceptance_summary"] == previous["acceptance_summary"]
    assert (
        actual["extra_head_gradient_calls"]
        == previous["extra_head_gradient_calls"]
        == 96
    )
    with (
        np.load(actual["gradient_archive"]["path"], allow_pickle=False) as a,
        np.load(previous["gradient_archive"]["path"], allow_pickle=False) as b,
    ):
        assert set(a.files) == set(b.files)
        for key in a.files:
            if key != "manifest_utf8":
                assert a[key].tobytes() == b[key].tobytes(), key
    record(
        artifact_dir,
        {
            "parent_and156_model_byte_equal": True,
            "all_original_gradient_arrays_equal": True,
            "new_train_cpu_ns": actual["train_cpu_ns"],
            "parent_train_cpu_ns": previous["train_cpu_ns"],
            "production_credit": False,
        },
    )


@pytest.mark.parametrize("n,actions", [(1, 2), (3, 7), (16, 49), (5, 362)])
def test_cached_baseline_and_loaded_candidate_equal_actual_full_forward(
    n, actions, artifact_dir
):
    torch = R.L.torch_runtime()
    net, data, gaps = fixture(n=n, actions=actions, zero_model=False)
    counts = Counter()
    h, value, parts = F._cached_snapshot(R, net, data, gaps, counts)
    full = R.loss_parts(net, data, gaps)
    assert all(torch.equal(a, b) for a, b in zip(parts, full))
    candidate = copy.deepcopy(net)
    with torch.no_grad():
        candidate.policy.weight.add_(0.03125)
        candidate.policy.bias.sub_(0.0625)
    artifact_dir.mkdir(parents=True)
    loaded, payload = F._roundtrip_candidate(
        R, candidate, actions, artifact_dir / "candidate.bin", counts
    )
    cached = F._cached_guard_parts(R, loaded, h, value, data, gaps, counts)
    actual = R.loss_parts(loaded, data, gaps)
    assert all(torch.equal(a, b) for a, b in zip(cached, actual))
    record(
        artifact_dir,
        {
            "batch": n,
            "actions": actions,
            "all5parts_byte_equal": True,
            "baseline_and_candidate": True,
            "counts": dict(counts),
        },
    )


def test_algebraic_general_mask_jacobian_and_rounded_ties(artifact_dir):
    torch = R.L.torch_runtime()
    checks = []
    cases = [
        (-7.0, [-8.0, -6.0], [0.0, 1.0], [True, True], [True, False]),
        (
            -1e9,
            [1.0, 2.0, -float(2**28)],
            [1.0, 1.0, 0.0],
            [True, True, True],
            [False, False, True],
        ),
        (
            -1e9,
            [0.2, -0.1, 50.0],
            [0.0, 1.0, 0.0],
            [True, True, False],
            [True, False, False],
        ),
        (-7.0, [-20.0, -21.0], [0.0, 1.0], [True, False], [True, False]),
    ]
    for sentinel, z, q, mask, best in cases:
        a = len(z)
        h = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32)
        logits = torch.tensor([z], dtype=torch.float32, requires_grad=True)
        legal = torch.tensor([mask])
        good = torch.tensor([best])
        policy = torch.tensor([[0.9 if i == 0 else 0.0 for i in range(a)]])
        data = (torch.zeros((1, 256)), legal, policy, torch.zeros(1))
        gaps = {"gap": torch.tensor([q]), "best": good, "mask": legal}
        masked = logits.masked_fill(~legal, sentinel)
        ce = -(policy * torch.log_softmax(masked, 1)).sum(1).mean()
        zb = logits.masked_fill(~good, sentinel).max(1).values
        hinge = (
            (gaps["gap"] + logits - zb[:, None])
            .masked_fill(~legal, sentinel)
            .max(1)
            .values.mean()
        )
        eb = torch.autograd.grad(ce, logits, retain_graph=True)[0]
        eh = torch.autograd.grad(hinge, logits)[0]
        gb, gh, diag = F._head_pullbacks(
            torch, h, logits.detach(), data, gaps, sentinel=sentinel
        )
        assert torch.allclose(gb[0], eb.T @ h, rtol=2e-6, atol=1e-7)
        assert torch.allclose(gb[1], eb.sum(0), rtol=2e-6, atol=1e-7)
        assert torch.equal(gh[0], eh.T @ h) and torch.equal(gh[1], eh.sum(0))
        checks.append(
            {
                "sentinel": sentinel,
                "logits": z,
                "hinge_autograd": eh.tolist(),
                "hinge_algebraic": gh[1].tolist(),
                "selection": diag,
            }
        )
    assert checks[0]["hinge_algebraic"] == [0.0, 1.0]
    assert checks[1]["hinge_algebraic"] == [1.0, 0.0, -1.0]
    record(artifact_dir, {"cases": checks})


def test_random_masked_nonunit_head_gradients(artifact_dir):
    torch = R.L.torch_runtime()
    torch.manual_seed(156602)
    observations = []
    for n, a in [(2, 3), (5, 17), (16, 49)]:
        h = torch.rand(n, 32)
        weight = torch.randn(a, 32, requires_grad=True) * 0.1
        weight = weight.detach().requires_grad_()
        bias = torch.randn(a, requires_grad=True)
        logits = h @ weight.T + bias
        mask = torch.rand(n, a) > 0.3
        mask[:, 0] = True
        best = torch.zeros_like(mask)
        best[:, 0] = True
        target = torch.rand(n, a) * mask
        target = (
            target / target.sum(1, keepdim=True) * torch.linspace(0.7, 1.3, n)[:, None]
        )
        gap = torch.rand(n, a)
        gap[:, 0] = 0.0
        data = (torch.zeros((n, 256)), mask, target, torch.zeros(n))
        gaps = {"mask": mask, "best": best, "gap": gap}
        logp = torch.log_softmax(logits.masked_fill(~mask, -1e9), 1)
        ce = -(target * logp).sum(1).mean()
        zb = logits.masked_fill(~best, -1e9).max(1).values
        hinge = (
            (gap + logits - zb[:, None]).masked_fill(~mask, -1e9).max(1).values.mean()
        )
        ab = torch.autograd.grad(ce, (weight, bias), retain_graph=True)
        ah = torch.autograd.grad(hinge, (weight, bias))
        gb, gh, diag = F._head_pullbacks(torch, h, logits.detach(), data, gaps)
        ce_error = max(float((x - y).abs().max()) for x, y in zip(gb, ab))
        h_error = max(float((x - y).abs().max()) for x, y in zip(gh, ah))
        assert ce_error < 3e-7 and h_error < 3e-7
        observations.append(
            {"n": n, "actions": a, "ce_max_abs": ce_error, "hinge_max_abs": h_error}
        )
    record(artifact_dir, {"gradient_cases": observations})


def test_Q_actual_48steps_guarded_updates_and_streams(artifact_dir):
    torch = R.L.torch_runtime()
    net, data, gaps = fixture(target=[0.9, 0.1])
    with torch.no_grad():
        net.hidden.bias.fill_(0.1)
        net.value.weight.fill_(0.01)
        net.value.bias.fill_(0.05)
    result = F.actual_fit(net, data, gaps, "Q", artifact_dir, api=R)
    rows = json.loads((artifact_dir / "acceptance.json").read_text())["attempts"]
    assert (
        result["updates"]
        == result["primary_optimizer_updates"]
        == result["total_autograd_backward_calls"]
        == 48
    )
    assert (
        result["extra_head_gradient_calls"] == 0
        and result["algebraic_head_pulls"] == 96
    )
    assert result["execution_counts"]["cached_hidden_rows"] == 48 * len(data[0])
    assert len(rows) == 48 and any(
        r["accepted"] and r["effective_changed_parameters"] > 2 for r in rows
    )
    for row in rows:
        if row["accepted"]:
            assert row["after"]["base"] <= row["before"]["base"]
            assert row["after"]["hinge"] <= row["before"]["hinge"]
            assert row["after"]["mse"] == row["before"]["mse"]
            assert row["nonpolicy_bytes_equal"] and row["loaded_nonpolicy_bytes_equal"]
        else:
            assert row["fallback_bytes_equal"]
    manifest = F.verify_archive(result["gradient_archive"]["path"])
    assert manifest["head_gradient_provider"] == "algebraic_before_update"
    assert all(v == list(range(1, 49)) for v in manifest["stream_steps"].values())
    assert len({r["hidden_snapshot_sha256"] for r in rows}) > 1


def test_Q_conflict_fallback_matches_independent_base(artifact_dir):
    net, data, gaps = fixture(target=[0.0, 1.0])
    ref = copy.deepcopy(net)
    independently_train(ref, data, gaps)
    result = F.actual_fit(net, data, gaps, "Q", artifact_dir, api=R)
    assert result["manual_corrections_accepted"] == 0
    assert R.L.bytes_net(net, 2) == R.L.bytes_net(ref, 2)
    rows = json.loads((artifact_dir / "acceptance.json").read_text())["attempts"]
    assert len(rows) == 48 and all(r["fallback_bytes_equal"] for r in rows)


def test_Q_unsafe_step_is_refused_and_bytes_restored(monkeypatch, artifact_dir):
    net, data, gaps = fixture(target=[0.6, 0.4])
    before = R.L.bytes_net(net, 2)
    original = F.line_guard

    def unsafe(*a, **k):
        row = original(*a, **k)
        assert row["analytic_accepted"]
        row["step_size"] = 100.0
        return row

    monkeypatch.setattr(F, "line_guard", unsafe)
    artifact_dir.mkdir(parents=True)
    row = F._correction_cached(
        R, net, data, gaps, F.GradientCapture(net, "Q"), 1, artifact_dir, Counter(), []
    )
    assert not row["accepted"] and row["reason"] == "observed_base_increased"
    assert row["fallback_bytes_equal"] and R.L.bytes_net(net, 2) == before


def test_Q_loaded_nonpolicy_mutation_is_refused(monkeypatch, artifact_dir):
    net, data, gaps = fixture(target=[0.9, 0.1])
    before = R.L.bytes_net(net, 2)
    original = F._roundtrip_candidate

    def changed(*args, **kwargs):
        loaded, payload = original(*args, **kwargs)
        with R.L.torch_runtime().no_grad():
            loaded.hidden.bias.add_(1.0)
        return loaded, payload

    monkeypatch.setattr(F, "_roundtrip_candidate", changed)
    artifact_dir.mkdir(parents=True)
    row = F._correction_cached(
        R, net, data, gaps, F.GradientCapture(net, "Q"), 1, artifact_dir, Counter(), []
    )
    assert not row["accepted"] and row["reason"] == "loaded_nonpolicy_candidate_changed"
    assert row["fallback_bytes_equal"] and R.L.bytes_net(net, 2) == before


def test_Q_failed_roundtrip_preserves_real_gradient_prefix(monkeypatch, artifact_dir):
    net, data, gaps = fixture(target=[0.9, 0.1])
    ref = copy.deepcopy(net)
    torch = R.L.torch_runtime()
    opt = torch.optim.SGD(ref.parameters(), lr=0.08)
    R.loss_parts(ref, data, gaps)[0].backward()
    primary = {
        name: p.grad.detach().numpy().copy() for name, p in ref.named_parameters()
    }
    opt.step()
    expected = R.L.bytes_net(ref, 2)

    def fail(*args, **kwargs):
        raise RuntimeError("deliberate Q load failure")

    monkeypatch.setattr(R.L, "load_net", fail)
    with pytest.raises(RuntimeError, match="deliberate Q load failure"):
        F.actual_fit(net, data, gaps, "Q", artifact_dir, api=R)
    assert R.L.bytes_net(net, 2) == expected
    receipt = json.loads((artifact_dir / "failure.json").read_text())
    assert receipt["counts"]["primary_optimizer_updates"] == 1
    manifest = F.verify_archive(receipt["failure_archive"]["path"])
    assert all(s == [1] for s in manifest["stream_steps"].values())
    with np.load(receipt["failure_archive"]["path"], allow_pickle=False) as saved:
        for name, v in primary.items():
            assert saved["primary." + name][0].tobytes() == v.tobytes()
    assert receipt["acceptance_prefix"][0]["fallback_bytes_equal"]


def test_Q_zero_direction_no_fabricated_stream(artifact_dir):
    net, data, gaps = fixture(target=[0.5, 0.5])
    before = R.L.bytes_net(net, 2)
    result = F.actual_fit(net, data, gaps, "Q", artifact_dir, api=R)
    assert result["acceptance_summary"]["reasons"] == {"zero_base_head_gradient": 48}
    assert R.L.bytes_net(net, 2) == before
    manifest = F.verify_archive(result["gradient_archive"]["path"])
    assert manifest["stream_steps"]["direction"] == []
