"""Focused execution checks; test fits are never campaign evidence.

Set QUARTZ_FIT155_TEST_API=research154 only while the root155 API is being
prepared. Artifacts use a caller-provided unique persistent directory.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

API_NAME = os.environ.get("QUARTZ_FIT155_TEST_API", "research155")
R = importlib.import_module(API_NAME)
if API_NAME != "research155":
    sys.modules["research155"] = R
RED_PARENT = os.environ.get("QUARTZ_FIT155_RED_PARENT") == "1"
F = None if RED_PARENT else importlib.import_module("fit155")


@pytest.fixture
def artifact_dir(request, tmp_path):
    parent = os.environ.get("QUARTZ_FIT155_TEST_ARTIFACTS")
    if parent is None:
        return tmp_path / "fit"
    name = request.node.name.replace("[", "_").replace("]", "")
    dest = Path(parent) / name
    assert not dest.exists(), "test artifacts from an earlier attempt are retained"
    return dest


def fixture_data(target=(1.0, 0.0), zero_model=True):
    torch = R.L.torch_runtime()
    torch.manual_seed(1550506)
    net = R.L.Net(2)
    if zero_model:
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
    x = torch.zeros((2, 256), dtype=torch.float32)
    if not zero_model:
        x = torch.arange(512, dtype=torch.float32).reshape(2, 256) / 512
    data = (
        x,
        torch.ones((2, 2), dtype=torch.bool),
        torch.tensor([target, target], dtype=torch.float32),
        torch.zeros(2, dtype=torch.float32),
    )
    proxy = {
        "class_min": {"0": 1.0, "1": 0.0},
        "qstar": 1.0,
        "vstar": 1.0,
        "alias_floor": 0.0,
        "visited_fraction": 1.0,
    }
    gaps = R.gap_tensors([proxy, proxy], 2)
    return net, data, gaps


def save_test_capture(path, arrays, provenance):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(path / "gradients.npz", **arrays)
    record = {
        "provenance": provenance,
        "scientific_campaign_credit": False,
        "arrays": {
            name: {
                "shape": list(a.shape),
                "dtype": a.dtype.str,
                "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            }
            for name, a in arrays.items()
        },
    }
    with np.load(path / "gradients.npz", allow_pickle=False) as saved:
        assert set(saved.files) == set(arrays)
        assert all(saved[name].tobytes() == a.tobytes() for name, a in arrays.items())
    record["archive_sha256"] = hashlib.sha256(
        (path / "gradients.npz").read_bytes()
    ).hexdigest()
    (path / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")


def independent_sgd(net, data, gaps, lam, capture_path):
    torch = R.L.torch_runtime()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.08)
    captured = {name: [] for name, _ in net.named_parameters()}
    objectives = []
    for _ in range(48):
        optimizer.zero_grad(set_to_none=True)
        loss = R.loss_parts(net, data, gaps, lam)[0]
        loss.backward()
        objectives.append(float(loss.detach()))
        for name, param in net.named_parameters():
            captured[name].append(param.grad.detach().numpy().copy())
        optimizer.step()
    arrays = {name: np.stack(values) for name, values in captured.items()}
    save_test_capture(capture_path, arrays, "test_reference_original_before_update")
    return arrays, objectives


@pytest.mark.parametrize("mode", ["F", "M", "G", "D"])
def test_plain_sgd_and_original_gradient_archive(mode, artifact_dir):
    net, data, gaps = fixture_data(zero_model=False)
    reference = copy.deepcopy(net)
    gradients, objectives = independent_sgd(
        reference,
        data,
        gaps,
        0.25 if mode == "D" else 0.0,
        artifact_dir.with_name(artifact_dir.name + "_reference"),
    )
    if RED_PARENT:
        actual = {name: [] for name, _ in net.named_parameters()}
        handles = [
            param.register_hook(
                lambda grad, name=name: actual[name].append(
                    grad.detach().numpy().copy()
                )
            )
            for name, param in net.named_parameters()
        ]
        try:
            result = R.actual_fit(net, data, gaps, 0.25 if mode == "D" else 0.0)
        finally:
            for handle in handles:
                handle.remove()
            save_test_capture(
                artifact_dir.with_name(artifact_dir.name + "_parent_test_capture"),
                {name: np.stack(values) for name, values in actual.items()},
                "test_hook_original_parent_before_update",
            )
    else:
        result = F.actual_fit(net, data, gaps, mode, artifact_dir)
    assert R.L.bytes_net(net, 2) == R.L.bytes_net(reference, 2)
    assert "gradient_archive" in result, (
        "ordinary fits must contemporaneously save actual gradients"
    )
    manifest = F.verify_archive(result["gradient_archive"]["path"])
    assert manifest["provenance"] == "original_execution_before_update"
    with np.load(result["gradient_archive"]["path"], allow_pickle=False) as archive:
        for name, expected in gradients.items():
            assert archive["primary." + name].dtype == np.dtype("<f4")
            assert archive["primary." + name].tobytes() == expected.tobytes()
        assert archive["steps.primary"].tolist() == list(range(1, 49))
    assert [row["objective"] for row in result["step_receipts"]] == objectives
    assert result["backward_passes"] == result["optimizer_updates"] == 48
    assert result["updates"] == result["primary_optimizer_updates"] == 48
    assert result["manual_corrections_accepted"] == 0
    assert result["source_identities"]["research_api"]["sha256"]


def test_actual_target_mass_ties_and_affine_segment():
    z = np.array([[0.2, -0.1, 50.0], [0.0, 0.0, -100.0]])
    u = np.array([[1.0, -1.0, 300.0], [0.0, 1.0, -5.0]])
    p = np.array(
        [[0.8, 0.20000004, 0.0], [0.0, 1.000001, 0.0]], dtype=np.float32
    ).astype(np.float64)
    mask = np.array([[True, True, False], [True, True, False]])
    gap = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    best = np.array([[True, False, False], [True, True, False]])
    result = F.line_guard(z, u, p, mask, gap, best)
    assert result["analytic_accepted"]
    assert result["tau"] == pytest.approx(0.35)
    assert result["b"] == pytest.approx(-1.0)
    mass = p.sum(1)
    expected_curvature = (mass[0] + 0.25 * mass[1]) / 2
    assert result["Ldir"] == expected_curvature
    assert result["Ldir"] != 0.625

    def actual_ce(t):
        terms = []
        for zz, uu, pp, mm in zip(z, u, p, mask):
            zz = (zz + t * uu)[mm]
            pp = pp[mm]
            terms.append(pp.sum() * np.logaddexp.reduce(zz) - np.dot(pp, zz))
        return float(np.mean(terms))

    eps = 1e-5
    assert (actual_ce(eps) - actual_ce(-eps)) / (2 * eps) == pytest.approx(
        result["a"], abs=2e-10
    )
    t = result["step_size"]
    assert actual_ce(t) <= actual_ce(0.0) + 0.5 * result["a"] * t

    def hinge(t):
        return np.mean(
            [
                np.max((qq + zz + t * uu)[mm]) - np.max((zz + t * uu)[bb])
                for zz, uu, qq, mm, bb in zip(z, u, gap, mask, best)
            ]
        )

    assert hinge(t) == pytest.approx(hinge(0.0) + result["b"] * t, abs=1e-15)


def test_envelope_event_can_cancel_and_common_shift_cannot_descend():
    m = np.ones((1, 2), dtype=bool)
    cancelled = F.line_guard(
        [[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 1.0]], m, [[0.0, 0.0]], m
    )
    assert cancelled["tau"] == 1.0 and cancelled["b"] == 0.0
    assert not cancelled["analytic_accepted"]
    constant = F.line_guard(
        [[0.0, 0.0]], [[2.0, 2.0]], [[0.5, 0.5]], m, [[0.0, 1.0]], [[True, False]]
    )
    assert constant["Ldir"] == 0.0 and not constant["analytic_accepted"]
    no_event = F.line_guard(
        [[0.0, 0.0]], [[0.0, 0.0]], [[0.5, 0.5]], m, [[0.0, 0.0]], m
    )
    assert no_event["tau"] is None and no_event["tau_unbounded"]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 1e308])
def test_nonfinite_or_overflowed_line_is_rejected(bad):
    result = F.line_guard(
        [[bad, 0.0]],
        [[1.0, -1.0]],
        [[1.0, 0.0]],
        [[True, True]],
        [[1e308, 0.0]],
        [[True, False]],
    )
    assert not result["analytic_accepted"]
    json.dumps(result, allow_nan=False)


def test_P_accepts_real_serialized_joint_descent_and_retains_every_stream(artifact_dir):
    net, data, gaps = fixture_data(target=(0.9, 0.1))
    result = F.actual_fit(net, data, gaps, "P", artifact_dir)
    ledger = json.loads((artifact_dir / "acceptance.json").read_text())["attempts"]
    assert (
        result["updates"]
        == result["optimizer_updates"]
        == result["backward_passes"]
        == 48
    )
    assert result["extra_head_gradient_calls"] == 96
    assert result["total_autograd_backward_calls"] == 144
    assert result["acceptance_summary"]["accepted"] > 0
    assert result["acceptance_summary"]["rejected"] > 0
    assert result["target_normalization"]["max_absolute_error"] > 0
    for row in ledger:
        if row["accepted"]:
            assert row["a"] < 0 and row["b"] < 0 and row["Ldir"] > 0
            assert row["after"]["base"] <= row["before"]["base"]
            assert row["after"]["hinge"] <= row["before"]["hinge"]
            assert row["after"]["mse"] == row["before"]["mse"]
            assert row["nonpolicy_bytes_equal"] and row["serialization_bytes_equal"]
        else:
            assert row["fallback_bytes_equal"]
    manifest = F.verify_archive(result["gradient_archive"]["path"])
    for stream in ("primary", "base", "hinge", "direction"):
        assert manifest["stream_steps"][stream] == list(range(1, 49))
    with np.load(result["gradient_archive"]["path"], allow_pickle=False) as archive:
        assert archive["direction.policy.weight"].dtype == np.dtype("<f8")
        assert archive["base.policy.bias"].dtype == np.dtype("<f4")


def test_conflicting_hinge_is_rejected_and_P_equals_ordinary_G_bytes(artifact_dir):
    net, data, gaps = fixture_data(target=(0.0, 1.0))
    reference = copy.deepcopy(net)
    independent_sgd(
        reference,
        data,
        gaps,
        0.0,
        artifact_dir.with_name(artifact_dir.name + "_reference"),
    )
    result = F.actual_fit(net, data, gaps, "P", artifact_dir)
    assert result["manual_corrections_accepted"] == 0
    assert result["acceptance_summary"]["rejected"] == 48
    assert R.L.bytes_net(net, 2) == R.L.bytes_net(reference, 2)
    rows = json.loads((artifact_dir / "acceptance.json").read_text())["attempts"]
    assert all(r["fallback_bytes_equal"] for r in rows)


def test_zero_base_gradient_is_explicit_fallback_without_fabricated_direction(
    artifact_dir,
):
    net, data, gaps = fixture_data(target=(0.5, 0.5))
    before = R.L.bytes_net(net, 2)
    result = F.actual_fit(net, data, gaps, "P", artifact_dir)
    assert R.L.bytes_net(net, 2) == before
    assert result["acceptance_summary"]["reasons"] == {"zero_base_head_gradient": 48}
    manifest = F.verify_archive(result["gradient_archive"]["path"])
    assert (
        len(manifest["stream_steps"]["base"])
        == len(manifest["stream_steps"]["hinge"])
        == 48
    )
    assert manifest["stream_steps"]["direction"] == []


def test_observed_loss_guard_rejects_injected_unsafe_step_and_restores_bytes(
    monkeypatch, artifact_dir
):
    net, data, gaps = fixture_data(target=(0.6, 0.4))
    before = R.L.bytes_net(net, 2)
    capture = F.GradientCapture(net, "P")
    original_guard = F.line_guard

    def unsafe_step(*args, **kwargs):
        guard = original_guard(*args, **kwargs)
        assert guard["analytic_accepted"]
        guard["step_size"] = (
            100.0  # Deliberate fault injection, never campaign behavior.
        )
        return guard

    monkeypatch.setattr(F, "line_guard", unsafe_step)
    artifact_dir.mkdir(parents=True)
    counts, ledger = Counter(), []
    row = F._correction(R, net, data, gaps, capture, 1, artifact_dir, counts, ledger)
    assert not row["accepted"] and row["reason"] == "observed_base_increased"
    assert row["fallback_bytes_equal"] and R.L.bytes_net(net, 2) == before
    F._write_archive(
        artifact_dir / "injected_step_gradients.npz",
        capture,
        {
            "mode": "P",
            "provenance": "original_execution_before_update",
            "test_fault_injection": True,
            "scientific_campaign_credit": False,
        },
    )
    (artifact_dir / "acceptance.json").write_text(json.dumps(ledger, indent=2) + "\n")


def test_roundtrip_preserves_parameters_and_rng(artifact_dir):
    net, _, _ = fixture_data(zero_model=False)
    torch = R.L.torch_runtime()
    state = torch.get_rng_state().clone()
    artifact_dir.mkdir(parents=True)
    counts = Counter()
    loaded, payload = F._roundtrip_candidate(
        R, net, 2, artifact_dir / "candidate.bin", counts
    )
    assert torch.equal(torch.get_rng_state(), state)
    assert payload == R.L.bytes_net(net, 2) == R.L.bytes_net(loaded, 2)
    assert counts["candidate_roundtrips"] == 1 and counts["model_deserializations"] == 1
    (artifact_dir / "roundtrip.bin").write_bytes(payload)


def test_failure_preserves_two_original_steps_and_current_model(
    monkeypatch, artifact_dir
):
    net, data, gaps = fixture_data(zero_model=False)
    original = R.loss_parts
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:  # Initial monitoring, two updates, then failure.
            raise RuntimeError("deliberate fixture interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(R, "loss_parts", interrupted)
    with pytest.raises(RuntimeError, match="deliberate fixture interruption"):
        F.actual_fit(net, data, gaps, "G", artifact_dir)
    failure = json.loads((artifact_dir / "failure.json").read_text())
    assert (
        failure["status"] == "failed"
        and failure["counts"]["primary_optimizer_updates"] == 2
    )
    manifest = F.verify_archive(failure["failure_archive"]["path"])
    assert manifest["status"] == "failed" and manifest["stream_steps"]["primary"] == [
        1,
        2,
    ]
    assert (artifact_dir / "failure_model.bin").read_bytes() == R.L.bytes_net(net, 2)
    with pytest.raises(FileExistsError, match="retained"):
        F.actual_fit(net, data, gaps, "G", artifact_dir)


def test_archive_rejects_changed_tensor_bytes(artifact_dir):
    net, data, gaps = fixture_data(zero_model=False)
    result = F.actual_fit(net, data, gaps, "G", artifact_dir)
    with np.load(result["gradient_archive"]["path"], allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    key = "primary.hidden.weight"
    arrays[key].flat[0] = np.nextafter(arrays[key].flat[0], np.float32(math.inf))
    bad = artifact_dir / "deliberately_corrupt.npz"
    np.savez_compressed(bad, **arrays)
    with pytest.raises(ValueError, match="tensor mismatch"):
        F.verify_archive(bad)


def persist_correction_fixture(
    artifact_dir, capture, ledger, counts, before, after, fault
):
    """Retain red and green test tensors even when an assertion follows."""
    F._write_archive(
        artifact_dir / "original_gradients.npz",
        capture,
        {
            "mode": "P",
            "provenance": "original_execution_before_update",
            "test_fault_injection": fault,
            "scientific_campaign_credit": False,
        },
    )

    def safe(value):
        if isinstance(value, float) and not math.isfinite(value):
            return {"nonfinite_observed_value": repr(value)}
        if isinstance(value, dict):
            return {key: safe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [safe(item) for item in value]
        return value

    (artifact_dir / "before.bin").write_bytes(before)
    (artifact_dir / "after.bin").write_bytes(after)
    (artifact_dir / "fixture.json").write_text(
        json.dumps(
            {"ledger": safe(ledger), "counts": dict(counts), "fault": fault},
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )


def test_loaded_candidate_sentinel_is_rejected_even_when_observed_losses_nonincrease(
    monkeypatch, artifact_dir
):
    net, data, gaps = fixture_data(target=(0.1, 0.9))
    torch = R.L.torch_runtime()
    with torch.no_grad():
        net.policy.bias.copy_(
            torch.tensor([-1e9 + 64, -1e9 + 1024], dtype=torch.float32)
        )
    baseline = R.L.bytes_net(net, 2)
    faulty = copy.deepcopy(net)
    with torch.no_grad():
        faulty.policy.bias.sub_(128.0)
        before_parts = R.loss_parts(net, data, gaps)
        after_parts = R.loss_parts(faulty, data, gaps)
    assert float(after_parts[0]) == float(before_parts[0]) == 96.0
    assert float(before_parts[3]) == 960.0 and float(after_parts[3]) == 896.0
    roundtrip = F._roundtrip_candidate

    def inject_shift(api, candidate, actions, path, counts):
        return roundtrip(api, faulty, actions, path, counts)

    monkeypatch.setattr(F, "_roundtrip_candidate", inject_shift)
    artifact_dir.mkdir(parents=True)
    capture, counts, ledger = F.GradientCapture(net, "P"), Counter(), []
    row = F._correction(R, net, data, gaps, capture, 1, artifact_dir, counts, ledger)
    persist_correction_fixture(
        artifact_dir,
        capture,
        ledger,
        counts,
        baseline,
        R.L.bytes_net(net, 2),
        "loaded_candidate_common_shift_minus128",
    )
    assert not row["accepted"]
    assert row["reason"] == "candidate_finite_mask_sentinel_not_inactive"
    assert row["fallback_bytes_equal"] and R.L.bytes_net(net, 2) == baseline
    assert row["candidate_mask_sentinel_inactive"] is False


def test_nonfinite_returned_candidate_loss_is_rejected_with_strict_JSON(
    monkeypatch, artifact_dir
):
    net, data, gaps = fixture_data(target=(0.9, 0.1))
    original = R.loss_parts
    calls = 0

    def injected(*args, **kwargs):
        nonlocal calls
        calls += 1
        parts = original(*args, **kwargs)
        if calls == 2:
            return parts[0] * math.nan, parts[1] * math.inf, *parts[2:]
        return parts

    monkeypatch.setattr(R, "loss_parts", injected)
    artifact_dir.mkdir(parents=True)
    capture, counts, ledger = F.GradientCapture(net, "P"), Counter(), []
    baseline = R.L.bytes_net(net, 2)
    row = F._correction(R, net, data, gaps, capture, 1, artifact_dir, counts, ledger)
    persist_correction_fixture(
        artifact_dir,
        capture,
        ledger,
        counts,
        baseline,
        R.L.bytes_net(net, 2),
        "nonfinite_returned_candidate_loss",
    )
    assert row["reason"] == "nonfinite_observed_candidate_loss" and not row["accepted"]
    assert row["fallback_bytes_equal"]
    json.dumps(row, allow_nan=False)
    assert row["after"]["base"] is None and row["after"]["ce"] is None


def test_nonfinite_illegal_forward_logit_is_rejected_without_poisoning_ledger(
    monkeypatch, artifact_dir
):
    torch = R.L.torch_runtime()
    net = R.L.Net(3)
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
    data = (
        torch.zeros((2, 256)),
        torch.tensor([[True, True, False]] * 2),
        torch.tensor([[0.9, 0.1, 0.0]] * 2),
        torch.zeros(2),
    )
    proxy = {
        "class_min": {"0": 1.0, "1": 0.0},
        "qstar": 1.0,
        "vstar": 1.0,
        "alias_floor": 0.0,
        "visited_fraction": 1.0,
    }
    gaps = R.gap_tensors([proxy, proxy], 3)
    original = R.loss_parts
    calls = 0

    def injected(*args, **kwargs):
        nonlocal calls
        calls += 1
        parts = original(*args, **kwargs)
        if calls == 1:
            logits = parts[4].detach().clone()
            logits[:, 2] = math.inf
            return *parts[:4], logits
        return parts

    monkeypatch.setattr(R, "loss_parts", injected)
    artifact_dir.mkdir(parents=True)
    capture, counts, ledger = F.GradientCapture(net, "P"), Counter(), []
    baseline = R.L.bytes_net(net, 3)
    row = F._correction(R, net, data, gaps, capture, 1, artifact_dir, counts, ledger)
    persist_correction_fixture(
        artifact_dir,
        capture,
        ledger,
        counts,
        baseline,
        R.L.bytes_net(net, 3),
        "nonfinite_illegal_returned_forward_logit",
    )
    assert not row["accepted"] and row["reason"] == "nonfinite_forward_or_affine_logits"
    assert row["fallback_bytes_equal"]
    json.dumps(row, allow_nan=False)


def test_P_correction_changes_head_weights_with_nonzero_hidden_features(artifact_dir):
    net, data, gaps = fixture_data(target=(0.9, 0.1))
    torch = R.L.torch_runtime()
    with torch.no_grad():
        net.hidden.bias.fill_(0.1)
        net.value.weight.fill_(0.01)
        net.value.bias.fill_(0.05)
    result = F.actual_fit(net, data, gaps, "P", artifact_dir)
    rows = json.loads((artifact_dir / "acceptance.json").read_text())["attempts"]
    accepted = [row for row in rows if row["accepted"]]
    assert accepted and any(row["effective_changed_parameters"] > 2 for row in accepted)
    assert all(row["after"]["mse"] == row["before"]["mse"] for row in accepted)
    assert all(row["nonpolicy_bytes_equal"] for row in accepted)
    with np.load(result["gradient_archive"]["path"], allow_pickle=False) as archive:
        steps = archive["steps.direction"].tolist()
        assert any(
            bool(
                np.any(
                    archive["direction.policy.weight"][steps.index(row["step"])] != 0
                )
            )
            for row in accepted
        )


def test_P_serialization_failure_preserves_attempt_gradients_and_post_base_bytes(
    monkeypatch, artifact_dir
):
    net, data, gaps = fixture_data(target=(0.9, 0.1))
    baseline = copy.deepcopy(net)
    torch = R.L.torch_runtime()
    optimizer = torch.optim.SGD(baseline.parameters(), lr=0.08)
    R.loss_parts(baseline, data, gaps)[0].backward()
    gradients = {
        name: p.grad.detach().numpy().copy()[None]
        for name, p in baseline.named_parameters()
    }
    save_test_capture(
        artifact_dir.with_name(artifact_dir.name + "_reference"),
        gradients,
        "test_one_primary_update_original_before_update",
    )
    optimizer.step()
    expected = R.L.bytes_net(baseline, 2)

    def interrupted(*args, **kwargs):
        raise RuntimeError("deliberate candidate load interruption")

    monkeypatch.setattr(R.L, "load_net", interrupted)
    with pytest.raises(RuntimeError, match="deliberate candidate load interruption"):
        F.actual_fit(net, data, gaps, "P", artifact_dir)
    assert R.L.bytes_net(net, 2) == expected
    failure = json.loads((artifact_dir / "failure.json").read_text())
    assert failure["counts"]["primary_optimizer_updates"] == 1
    assert failure["counts"]["extra_head_gradient_calls"] == 2
    assert failure["acceptance_prefix"][0]["fallback_bytes_equal"]
    manifest = F.verify_archive(failure["failure_archive"]["path"])
    assert all(steps == [1] for steps in manifest["stream_steps"].values())
