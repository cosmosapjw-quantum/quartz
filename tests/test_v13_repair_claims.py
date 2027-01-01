"""Independent checks for diagnostic credit, native failure semantics and thesis scope."""

import itertools
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from tools.v13 import g03_thesis as g03
from tools.v13 import m02_autosim as m02
from tools.v13 import m03_controller as m03
from tools.v13 import mathharness_v13 as m01


def row(op="A", sig="shared", gain=1.0, cost=5.0):
    return dict(operator=op, signature=sig, gain=gain, us=cost)


def test_fractional_credit_aliases_duplicates_reversal_and_withdrawals():
    rows = [dict(row(), id="bad"), row("B"), row("A", "own", -1.0)]
    weights, info = m01.paired_sign_weights(rows, set())
    for perm in itertools.permutations(rows):
        assert m01.paired_sign_weights(list(perm) + rows[:1], set()) == (weights, info)
    assert weights["A"] < weights["B"]
    assert info["physical_mass"] == 2
    assert info["per_operator"]["A"]["w"] == info["per_operator"]["B"]["w"] == 0.5
    assert info["per_operator"]["A"]["l"] == 1
    for key in ("bad", "shared"):
        w, audit = m01.paired_sign_weights(rows, {key})
        assert w == {"A": 1.0} and audit["excluded_withdrawn_rows"] == 2
    assert (
        m01.paired_sign_weights(rows + [row("teacher_transfer")], set())[0] == weights
    )


@pytest.mark.parametrize(
    "alias", [row(gain=-1.0), row(cost=6.0), row(cost=-1.0), row(gain=float("nan"))]
)
def test_conflicting_alias_data_do_not_acquire_credit(alias):
    with pytest.raises(ValueError):
        m01.paired_sign_weights([row(), alias], set())


def test_archived_credit_order_invariance():
    src = m01.DOC173 / "descendants173.jsonl"
    rows = list(map(json.loads, src.read_text().splitlines()))
    keys = {"C14", "c14", "c14_vs_v110", "29e139cb"}
    w, evidence = m01.paired_sign_weights(rows, keys)
    random.Random(20261229).shuffle(rows)
    assert m01.paired_sign_weights(rows, keys) == (w, evidence)
    assert m01.paired_sign_weights(rows[::-1], keys) == (w, evidence)
    assert evidence["multi_operator_sigs"] == 116
    assert evidence["physical_mass"] == evidence["distinct_physical_sigs"] == 479
    assert evidence["excluded_teacher_rows"] == 309
    assert set(m01.largest_remainder_seats(w, 32).values()) == {4}


def test_censored_rows_fail_before_cli(tmp_path):
    labels = np.array(["train", "val", "test", "val_gen2", "test_gen2"])
    y = np.ones((5, 8))
    with pytest.raises(ValueError, match="censored"):
        m02.run_native_autosim(tmp_path, y, labels, y)
    assert not list(tmp_path.iterdir())


def test_native_error_cannot_become_fallback_kb(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        return SimpleNamespace(returncode=1, stderr="unknown option", stdout="")

    monkeypatch.setattr(m02.sp, "run", fail)
    labels = np.array(["train", "val", "test", "val_gen2", "test_gen2"])
    y = np.ones((5, 8))
    with pytest.raises(RuntimeError, match="native version failed"):
        m02.run_native_autosim(tmp_path, y, labels, np.zeros_like(y))
    assert not (tmp_path / "kb.sqlite").exists()
    with pytest.raises(FileExistsError):
        m02.run_native_autosim(tmp_path, y, labels, np.zeros_like(y))


def test_identical_executables_do_not_certify_control(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"same")
    b.write_bytes(a.read_bytes())
    with pytest.raises(ValueError, match="identical binaries"):
        m03.compare_binary_paths(a, b)


def test_g03_worker_rows_are_distinct_from_batches():
    out = g03.worker_counts([1, 12, 48, 0], 10)
    assert out["rows"] == 61 and out["batches"] == 3 and out["empty_dispatches"] == 1
    assert out["rows_per_move"] == 6.1 and out["batches_per_move"] == 0.3
    assert set(g03.thesis_limits()) == {"P1", "P2", "P3", "P4"}
    for malformed in ([], [0], [-1], [3.2], [True]):
        with pytest.raises(ValueError):
            g03.worker_counts(malformed, 5)


def test_g03_virtual_clock_keeps_distinct_work_and_actual_sims():
    def send(q):
        blocks = q["virtual_clock_blocks"]
        mode = "fixed_v5eb" if q["controller_mode"] == "fixed" else "quartz_prod"
        return {
            "response": dict(
                blocks=blocks,
                chosen_idx=0,
                sims_total=blocks * 16,
                clock="virtual",
                controller_mode=mode,
            )
        }

    rows = g03.short_budget_probe(SimpleNamespace(send=send), "tictactoe")
    assert len(rows) == 4
    assert [r["fixed"]["sims"] for r in rows.values()] == [16, 32, 64, 128]


def test_cost_online_uses_only_observed_prefix_and_training_trajectories():
    from tools.v13.claims_diagnostic import online_forecast, leave_family_out

    y = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 3.0, 6.0, 7.0],
            [5.0, 7.0, 9.0, 11.0],
            [3.0, 5.0, 6.0, 6.0],
            [2.0, 7.0, 9.0, 9.0],
            [1.0, 3.0, 6.0, 7.0],
        ]
    )
    families = np.array(["A", "A", "B", "B", "A", "B"])
    labels = np.array(["train"] * 4 + ["test_gen2"] * 2)
    r = online_forecast(y[:2], y[4, :2])
    assert r["first"] == 2.0 and r["previous"] == 7.0
    assert r["center"] == 12.0 and r["tail95"] >= r["center"]
    before = leave_family_out(y, labels, families)
    y[:2] *= 200
    after = leave_family_out(y, labels, families)
    assert before["families"]["A"] == after["families"]["A"]
    assert before["families"]["B"] != after["families"]["B"]
