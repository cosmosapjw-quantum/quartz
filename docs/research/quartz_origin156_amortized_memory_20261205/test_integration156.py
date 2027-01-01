"""Narrow actual root-API integration; no native campaign or heldout claims."""

from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter

import numpy as np
import pytest
import fit156 as F

HERE = Path(__file__).resolve().parent
ROOT_D = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205/docs/research/quartz_origin156_amortized_memory_20261205"
)
sys.path.insert(0, str(ROOT_D))
spec = importlib.util.spec_from_file_location(
    "research156_integrated", HERE / "root_api/research156.py"
)
R = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = R
spec.loader.exec_module(R)


def equal_bytes(a, b):
    return (
        a.dtype == b.dtype
        and tuple(a.shape) == tuple(b.shape)
        and a.detach().cpu().contiguous().numpy().tobytes()
        == b.detach().cpu().contiguous().numpy().tobytes()
    )


def fingerprint(x):
    raw = x.detach().cpu().contiguous().numpy().tobytes()
    return {
        "dtype": str(x.dtype),
        "shape": list(x.shape),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


@pytest.fixture
def artifact_dir(request, tmp_path):
    root = os.environ.get("QUARTZ_FIT156_INTEGRATION_ARTIFACTS")
    p = Path(root) / request.node.name if root else tmp_path / "case"
    assert not p.exists()
    p.mkdir(parents=True)
    return p


def fixture(n=2, actions=2):
    torch = R.L.torch_runtime()
    torch.manual_seed(1560506)
    net = R.L.Net(actions)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.hidden.bias.fill_(0.1)
        net.value.weight.fill_(0.01)
        net.value.bias.fill_(0.05)
    x = torch.arange(n * 256, dtype=torch.float32).reshape(n, 256) / (n * 256)
    policy = torch.zeros((n, actions), dtype=torch.float32)
    policy[:, 0] = 0.9
    policy[:, 1] = 0.1
    proxies = []
    for _ in range(n):
        legal = range(actions - 1) if actions > 2 else range(actions)
        proxies.append(
            {
                "class_min": {str(i): 1.0 if i == 0 else 0.0 for i in legal},
                "qstar": 1.0,
                "vstar": 1.0,
                "alias_floor": 0.0,
                "visited_fraction": 1.0,
            }
        )
    gaps = R.gap_tensors(proxies, actions)
    data = (x, gaps["mask"], policy, torch.zeros(n))
    return net, data, gaps


def test_actual_api_cached_outputs_shape_dtype_raw_bytes(artifact_dir):
    torch = R.L.torch_runtime()
    records = []
    assert torch.equal(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert not equal_bytes(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert not equal_bytes(
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float64),
    )
    for n, a in [(1, 2), (3, 7), (16, 49), (5, 362)]:
        net, data, gaps = fixture(n, a)
        with torch.no_grad():
            net.hidden.weight.copy_(torch.linspace(-0.1, 0.1, 8192).reshape(32, 256))
            net.policy.weight.copy_(torch.linspace(-0.01, 0.02, a * 32).reshape(a, 32))
        counts = Counter()
        h, v, cached = F._cached_snapshot(R, net, data, gaps, counts)
        full = R.loss_parts(net, data, gaps)
        assert len(cached) == len(full) == 5
        assert all(equal_bytes(x, y) for x, y in zip(cached, full))
        before = [fingerprint(x) for x in cached]
        with torch.no_grad():
            net.policy.bias.add_(0.03125)
        loaded, payload = F._roundtrip_candidate(
            R, net, a, artifact_dir / f"candidate_{n}_{a}.bin", counts
        )
        actual_cached = F._cached_guard_parts(R, loaded, h, v, data, gaps, counts)
        actual_full = R.loss_parts(loaded, data, gaps)
        assert all(equal_bytes(x, y) for x, y in zip(actual_cached, actual_full))
        records.append(
            {
                "n": n,
                "actions": a,
                "baseline": before,
                "loaded_candidate": [fingerprint(x) for x in actual_cached],
                "shape_dtype_raw_bytes_equal": True,
                "counts": dict(counts),
            }
        )
    (artifact_dir / "receipt.json").write_text(
        json.dumps(
            {
                "status": "verified",
                "cases": records,
                "signed_zero_discrimination": True,
                "dtype_discrimination": True,
                "prior_E1_resolution": "The prior green01 torch.equal observations establish exact tensor-value equality only. This new run explicitly adds dtype/shape/raw bytes checks.",
                "campaign_credit": False,
            },
            indent=2,
        )
        + "\n"
    )


def fitted(mode, artifact_dir):
    net, data, gaps = fixture()
    initial = hashlib.sha256(R.L.bytes_net(net, 2)).hexdigest()
    fit = R.actual_fit(net, data, gaps, mode, artifact_dir / "fit")
    assert fit["primary_optimizer_updates"] == 48 and fit["updates"] == 48
    assert fit["source_identities"]["research_api"]["path"] == str(
        HERE / "root_api/research156.py"
    )
    rows = json.loads((artifact_dir / "fit/acceptance.json").read_text())["attempts"]
    assert len(rows) == 48 and any(r["accepted"] for r in rows)
    for row in rows:
        if row["accepted"]:
            assert row["after"]["base"] <= row["before"]["base"]
            assert row["after"]["hinge"] <= row["before"]["hinge"]
            assert row["after"]["mse"] == row["before"]["mse"]
            assert row["nonpolicy_bytes_equal"] and row["serialization_bytes_equal"]
            if mode == "Q":
                assert row["loaded_nonpolicy_bytes_equal"]
        else:
            assert row["fallback_bytes_equal"]
    manifest = F.verify_archive(fit["gradient_archive"]["path"])
    assert (
        manifest["stream_steps"]["primary"]
        == manifest["stream_steps"]["base"]
        == manifest["stream_steps"]["hinge"]
        == list(range(1, 49))
    )
    summary = {
        "mode": mode,
        "initial_sha256": initial,
        "final_sha256": hashlib.sha256(R.L.bytes_net(net, 2)).hexdigest(),
        "accepted": fit["acceptance_summary"],
        "actual_api_sha256": hashlib.sha256(
            (HERE / "root_api/research156.py").read_bytes()
        ).hexdigest(),
        "fit_source_sha256": hashlib.sha256(Path(F.__file__).read_bytes()).hexdigest(),
        "train_cpu_ns": fit["train_cpu_ns"],
        "primary_autograd": fit["backward_passes"],
        "extra_head_autograd": fit["extra_head_gradient_calls"],
        "algebraic_head_pulls": fit["algebraic_head_pulls"],
        "own_post_base_guard_checked": True,
        "campaign_credit": False,
    }
    (artifact_dir / "receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    return fit, summary


def test_actual_api_P_48step_wrapper_and_guard(artifact_dir):
    result, summary = fitted("P", artifact_dir)
    assert (
        result["extra_head_gradient_calls"] == 96
        and result["algebraic_head_pulls"] == 0
    )


def test_actual_api_Q_48step_wrapper_and_guard(artifact_dir):
    result, summary = fitted("Q", artifact_dir)
    assert (
        result["extra_head_gradient_calls"] == 0
        and result["algebraic_head_pulls"] == 96
    )
