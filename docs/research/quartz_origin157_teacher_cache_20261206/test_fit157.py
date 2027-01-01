"""Origin157 real-Torch, actual156-API discriminators for cached-autograd PC.

Focused verification only: no campaign learning/strength credit and no heldout
selection. Artifacts live in pytest's new temporary output. Run this file in a
fresh interpreter: retained156's relocation loader validates the actual API.
"""

from pathlib import Path
from collections import Counter
import copy
import ast
import hashlib
import importlib
import json
import sys
import tempfile

import numpy as np
import pytest

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
DATA = Path("/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data")
sys.path.insert(0, str(ROOT / "docs/research/quartz_consolidation_20261205"))
from consolidation_runtime156 import load_context

R = load_context(ROOT, DATA, Path(tempfile.mkdtemp(prefix="quartz157_fit_api_")))
PARENT = importlib.import_module("fit156")
sys.path.insert(0, str(D))
import fit157 as F


def fixture(actions=2, n=2, target=None, zero_model=True, nonunit=False):
    torch = R.L.torch_runtime()
    torch.manual_seed(1570506)
    net = R.L.Net(actions)
    if zero_model:
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
    x = torch.zeros((n, 256), dtype=torch.float32)
    if not zero_model:
        x = torch.arange(n * 256, dtype=torch.float32).reshape(n, 256) / (n * 256)
    if target is None:
        target = [0.9] + [0.1 / (actions - 1)] * (actions - 1)
    policy = torch.tensor([target] * n, dtype=torch.float32)
    if nonunit:
        policy = policy * torch.linspace(0.7, 1.3, n)[:, None]
    data = (
        x,
        torch.ones((n, actions), dtype=torch.bool),
        policy,
        torch.zeros(n, dtype=torch.float32),
    )
    proxy = {
        "class_min": {str(i): 1.0 if i == 0 else 0.0 for i in range(actions)},
        "qstar": 1.0,
        "vstar": 1.0,
        "alias_floor": 0.0,
        "visited_fraction": 1.0,
    }
    gaps = R.gap_tensors([proxy] * n, actions)
    return net, data, gaps


def assert_stream_bytes(left, right):
    with (
        np.load(left["gradient_archive"]["path"], allow_pickle=False) as a,
        np.load(right["gradient_archive"]["path"], allow_pickle=False) as b,
    ):
        assert set(a.files) == set(b.files)
        for key in a.files:
            if key == "manifest_utf8":
                continue
            assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
            assert a[key].tobytes() == b[key].tobytes(), key


def acceptance(path):
    return json.loads(Path(path).read_text())["attempts"]


def assert_decisions_equal(left, right):
    assert len(left) == len(right) == 48
    for a, b in zip(left, right):
        # All shared algorithmic observations, including each post-base and
        # serialized candidate identity, must match. Provider/cost differs.
        keys = (set(a) & set(b)) - {"cpu_ns", "head_gradient_provider"}
        for key in keys:
            assert a[key] == b[key], (a["step"], key, a[key], b[key])


@pytest.mark.parametrize(
    "actions,n,nonunit", [(2, 2, False), (7, 3, True), (49, 16, False), (362, 5, True)]
)
def test_PC_P_actual48_every_gradient_guard_and_model_byte(
    actions, n, nonunit, tmp_path
):
    net, data, gaps = fixture(actions=actions, n=n, zero_model=False, nonunit=nonunit)
    other = copy.deepcopy(net)
    p = F.actual_fit(net, data, gaps, "P", tmp_path / "P", api=R)
    pc = F.actual_fit(other, data, gaps, "PC", tmp_path / "PC", api=R)
    assert p["final_model_sha256"] == pc["final_model_sha256"]
    assert R.L.bytes_net(net, actions) == R.L.bytes_net(other, actions)
    assert_stream_bytes(p, pc)
    assert_decisions_equal(
        acceptance(p["acceptance_ledger"]["path"]),
        acceptance(pc["acceptance_ledger"]["path"]),
    )
    assert p["extra_head_gradient_calls"] == pc["extra_head_gradient_calls"] == 96
    assert pc["head_gradient_provider"] == "cached_autograd_before_update"
    assert pc["algebraic_head_pulls"] == 0
    assert p["acceptance_summary"] == pc["acceptance_summary"]
    c0, c1 = p["execution_counts"], pc["execution_counts"]
    assert c1["correction_hidden_forward_rows"] == 48 * n
    assert c0["correction_hidden_forward_rows"] - c1[
        "correction_hidden_forward_rows"
    ] == c1.get("cached_avoided_hidden_rows", 0)
    assert c0["correction_value_forward_rows"] - c1[
        "correction_value_forward_rows"
    ] == c1.get("cached_avoided_value_rows", 0)
    manifest = F.verify_archive(pc["gradient_archive"]["path"])
    assert manifest["schema"] == "origin157_original_gradients/v1"
    assert manifest["source_identities"]["research_api"]["path"] == R.__file__
    print(
        json.dumps(
            {
                "test": "PC_P48",
                "actions": actions,
                "batch": n,
                "nonunit_mass": nonunit,
                "per_step_gradient_guard_model_bytes_equal": True,
                "final_model_sha256": pc["final_model_sha256"],
                "P_counts": c0,
                "PC_counts": c1,
                "actual_API": R.__file__,
                "verification_credit": False,
            },
            sort_keys=True,
        )
    )


@pytest.mark.parametrize("mode", ["P", "Q"])
def test_retained_P_Q_match_original156_arithmetic(mode, tmp_path):
    net, data, gaps = fixture(zero_model=False)
    other = copy.deepcopy(net)
    new = F.actual_fit(net, data, gaps, mode, tmp_path / "157", api=R)
    old = PARENT.actual_fit(other, data, gaps, mode, tmp_path / "156", api=R)
    assert new["final_model_sha256"] == old["final_model_sha256"]
    assert_stream_bytes(new, old)
    assert_decisions_equal(
        acceptance(new["acceptance_ledger"]["path"]),
        acceptance(old["acceptance_ledger"]["path"]),
    )
    assert new["acceptance_summary"] == old["acceptance_summary"]


def test_PC_original_autograd_masks_masses_and_rounded_ties(tmp_path):
    torch = R.L.torch_runtime()
    cases = [
        ([-1e9 - 256.0, -1e9 + 64.0], [0.0, 1.0], [True, True], [True, False]),
        ([-8.0, -6.0], [0.0, 1.0], [True, True], [True, False]),
        (
            [1.0, 2.0, -float(2**28)],
            [1.0, 1.0, 0.0],
            [True, True, True],
            [False, False, True],
        ),
        ([0.2, -0.1, 50.0], [0.0, 1.0, 0.0], [True, True, False], [True, False, False]),
    ]
    for z, q, legal, best in cases:
        A = len(z)
        net, data, gaps = fixture(actions=A, n=1)
        with torch.no_grad():
            net.hidden.bias.fill_(0.125)
            net.policy.bias.copy_(torch.tensor(z))
        mask = torch.tensor([legal])
        target = torch.tensor([[0.7 if legal[i] else 0.0 for i in range(A)]])
        data = (data[0], mask, target, data[3])
        gaps = {
            **gaps,
            "mask": mask,
            "best": torch.tensor([best]),
            "gap": torch.tensor([q]),
        }
        full = R.loss_parts(net, data, gaps)
        heads = tuple(dict(net.named_parameters())[n] for n in F.HEAD_NAMES)
        eb = torch.autograd.grad(full[0], heads, retain_graph=True)
        eh = torch.autograd.grad(full[3], heads)
        H, V, parts = F._cached_autograd_snapshot(R, net, data, gaps, Counter())
        assert not H.requires_grad and not V.requires_grad and parts[4].requires_grad
        cb = torch.autograd.grad(parts[0], heads, retain_graph=True)
        ch = torch.autograd.grad(parts[3], heads)
        assert all(torch.equal(a, b) for a, b in zip(eb, cb))
        assert all(torch.equal(a, b) for a, b in zip(eh, ch))
        if z[0] == -1e9 - 256.0:
            assert ch[1].tolist() == [0.0, 1.0]
        if A == 3 and z[-1] == -float(2**28):
            assert ch[1].tolist() == [1.0, 0.0, -1.0]


def test_retained_arithmetic_AST_changes_only_bookkeeping():
    """Source-level preservation complement to bounded numerical trajectories."""
    names = {
        "_envelope",
        "line_guard",
        "_roundtrip_candidate",
        "_loss_values",
        "_finite_mask_inactive",
        "_correction",
        "_head_pullbacks",
        "_cached_snapshot",
        "_cached_guard_parts",
        "_correction_cached",
        "_validate_inputs",
    }

    class StripCounters(ast.NodeTransformer):
        def visit_AugAssign(self, node):
            target = node.target
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id == "counts"
            ):
                return None
            return self.generic_visit(node)

    def selected(path):
        module = ast.parse(Path(path).read_text())
        return {
            n.name: ast.dump(StripCounters().visit(n), include_attributes=False)
            for n in module.body
            if isinstance(n, ast.FunctionDef) and n.name in names
        }

    assert (
        hashlib.sha256(Path(PARENT.__file__).read_bytes()).hexdigest()
        == F.PARENT_FIT156_SHA256
    )
    old, new = selected(PARENT.__file__), selected(F.__file__)
    assert set(old) == set(new) == names
    for name in names:
        assert old[name] == new[name], name


def test_PC_snapshot_is_refreshed_after_hidden_mutation():
    torch = R.L.torch_runtime()
    net, data, gaps = fixture(zero_model=False)
    h0, v0, p0 = F._cached_autograd_snapshot(R, net, data, gaps, Counter())
    with torch.no_grad():
        net.hidden.bias.add_(0.5)
    h1, v1, p1 = F._cached_autograd_snapshot(R, net, data, gaps, Counter())
    assert not torch.equal(h0, h1)
    full = R.loss_parts(net, data, gaps)
    assert all(torch.equal(a, b) for a, b in zip(p1, full))
    assert h0.data_ptr() != h1.data_ptr()


def test_PC_zero_direction_preserves_empty_direction_stream(tmp_path):
    net, data, gaps = fixture(target=[0.5, 0.5])
    before = R.L.bytes_net(net, 2)
    result = F.actual_fit(net, data, gaps, "PC", tmp_path / "fit", api=R)
    assert result["acceptance_summary"]["reasons"] == {"zero_base_head_gradient": 48}
    assert before == R.L.bytes_net(net, 2)
    assert (
        F.verify_archive(result["gradient_archive"]["path"])["stream_steps"][
            "direction"
        ]
        == []
    )


def test_PC_unsafe_step_rejected_and_every_byte_restored(monkeypatch, tmp_path):
    net, data, gaps = fixture(target=[0.6, 0.4])
    before = R.L.bytes_net(net, 2)
    old = F.line_guard

    def bad(*args, **kwargs):
        result = old(*args, **kwargs)
        assert result["analytic_accepted"]
        result["step_size"] = 100.0
        return result

    monkeypatch.setattr(F, "line_guard", bad)
    row = F._correction_cached_autograd(
        R, net, data, gaps, F.GradientCapture(net, "PC"), 1, tmp_path, Counter(), []
    )
    assert not row["accepted"] and row["reason"] == "observed_base_increased"
    assert row["fallback_bytes_equal"] and before == R.L.bytes_net(net, 2)


def test_PC_loaded_nonpolicy_mutation_rejected(monkeypatch, tmp_path):
    net, data, gaps = fixture(target=[0.9, 0.1])
    before = R.L.bytes_net(net, 2)
    old = F._roundtrip_candidate

    def bad(*args, **kwargs):
        loaded, payload = old(*args, **kwargs)
        with R.L.torch_runtime().no_grad():
            loaded.hidden.bias.add_(1.0)
        return loaded, payload

    monkeypatch.setattr(F, "_roundtrip_candidate", bad)
    row = F._correction_cached_autograd(
        R, net, data, gaps, F.GradientCapture(net, "PC"), 1, tmp_path, Counter(), []
    )
    assert not row["accepted"] and row["reason"] == "loaded_nonpolicy_candidate_changed"
    assert row["fallback_bytes_equal"] and before == R.L.bytes_net(net, 2)


def test_PC_load_failure_preserves_gradient_prefix_and_postbase_bytes(
    monkeypatch, tmp_path
):
    net, data, gaps = fixture(target=[0.9, 0.1])
    reference = copy.deepcopy(net)
    torch = R.L.torch_runtime()
    opt = torch.optim.SGD(reference.parameters(), lr=0.08)
    R.loss_parts(reference, data, gaps)[0].backward()
    gradients = {
        n: p.grad.detach().numpy().copy() for n, p in reference.named_parameters()
    }
    opt.step()
    expected = R.L.bytes_net(reference, 2)

    def bad(*a, **k):
        raise RuntimeError("intentional PC loaded failure")

    monkeypatch.setattr(R.L, "load_net", bad)
    with pytest.raises(RuntimeError, match="intentional PC loaded failure"):
        F.actual_fit(net, data, gaps, "PC", tmp_path / "fit", api=R)
    assert R.L.bytes_net(net, 2) == expected
    failure = json.loads((tmp_path / "fit/failure.json").read_text())
    assert failure["counts"]["primary_optimizer_updates"] == 1
    manifest = F.verify_archive(failure["failure_archive"]["path"])
    assert all(x == [1] for x in manifest["stream_steps"].values())
    with np.load(failure["failure_archive"]["path"], allow_pickle=False) as archive:
        for name, g in gradients.items():
            assert archive["primary." + name][0].tobytes() == g.tobytes()
    assert failure["acceptance_prefix"][0]["fallback_bytes_equal"]


def test_PC_nonfinite_or_invalid_support_rejects_without_normalization(tmp_path):
    torch = R.L.torch_runtime()
    net, data, gaps = fixture()
    invalid = (data[0], data[1], data[2].clone(), data[3])
    invalid[2][0, 0] = -1
    with pytest.raises(ValueError, match="invalid target support or sign"):
        F.actual_fit(net, invalid, gaps, "PC", tmp_path / "negative", api=R)
    net, data, gaps = fixture()
    data[0][0, 0] = float("nan")
    with pytest.raises(
        ValueError, match="invalid training tensor dtype/finite contract: x"
    ):
        F.actual_fit(net, data, gaps, "PC", tmp_path / "nan", api=R)
