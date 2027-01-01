"""Local metadata regressions; no Torch, fitting, model inference or remote jobs.

Actual metadata cases check the three producer schemas/counts. Their cached
input identities are not an independent data-provenance validation. Independent
input reconstruction is exercised separately with explicit NumPy data.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

import reconcile_fit155 as Q

HERE = Path(__file__).resolve().parent
ACTUAL = json.loads((HERE / "fixtures/actual_metadata155.json").read_text())


def case(index=1):
    row = copy.deepcopy(ACTUAL["rows"][index])
    x, gm, acceptance = row["fit"], row["manifest"], row["acceptance"]
    context = {
        key: x[key]
        for key in (
            "lane",
            "seed",
            "arm",
            "plan_sha256",
            "teacher_sha256",
            "initial_sha256",
            "final_sha256",
            "model_path",
        )
    }
    context.update(
        gradient_archive_path=row["observed_paths"]["archive"],
        gradient_archive_sha256=x["gradient_archive"]["sha256"],
        acceptance_ledger_path=row["observed_paths"]["acceptance"],
        acceptance_ledger_sha256=x["acceptance_ledger"]["sha256"],
    )
    sources = {
        key: {
            "path": gm["source_identities"][key]["path"],
            "sha256": ACTUAL["plan"][plan_key],
        }
        for key, plan_key in (
            ("fit_module", "fit_driver_sha256"),
            ("research_api", "driver_sha256"),
            ("model_helper", "helper_sha256"),
        )
    }
    n, actions = gm["input_tensors"]["policy"]["shape"]
    expected = {
        "n_rows": n,
        "n_actions": actions,
        "input_tensors": copy.deepcopy(gm["input_tensors"]),
        "target_normalization": copy.deepcopy(gm["target_normalization"]),
    }
    return (
        x,
        gm,
        acceptance,
        row["mode"],
        {
            "expected_sources": sources,
            "expected_inputs": expected,
            "expected_context": context,
        },
    )


def run_case(pack):
    x, gm, acceptance, mode, kwargs = pack
    return Q.reconcile_fit(x, gm, acceptance, mode, **kwargs)


def legacy_primary_only(pack):
    x, gm, _, _, _ = pack
    assert gm["stream_steps"]["primary"] == list(range(1, 49))
    assert gm["initial_model_sha256"] == x["initial_sha256"]
    assert gm["final_model_sha256"] == x["final_sha256"]
    return {"primary_only_passed": True}


def verified_synthetic_truncation(pack, directory):
    """Make the missing-stream witness satisfy the real archive verifier."""
    x, gm, _, _, kwargs = pack
    arrays = {}
    for name, spec in gm["arrays"].items():
        if name.startswith("steps."):
            stream = name.split(".", 1)[1]
            array = np.asarray(gm["stream_steps"][stream], dtype="<i8")
        else:
            stream = name.split(".", 1)[0]
            shape = [len(gm["stream_steps"][stream]), *spec["shape"][1:]]
            array = np.zeros(shape, dtype=spec["dtype"])
        arrays[name] = array
        gm["arrays"][name] = {
            "shape": list(array.shape),
            "dtype": array.dtype.str,
            "bytes": array.nbytes,
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }
    payload = json.dumps(
        gm, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    path = Path(directory) / "synthetic_truncated.npz"
    np.savez_compressed(
        path, **arrays, manifest_utf8=np.frombuffer(payload, dtype=np.uint8)
    )
    verifier_path = HERE / "fit155.py"
    if not verifier_path.exists():
        verifier_path = HERE.parent / "learning_agent/fit155.py"
    spec = importlib.util.spec_from_file_location(
        "synthetic_archive_verifier155", verifier_path
    )
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)  # Import only: no actual_fit/model call.
    verified = verifier.verify_archive(path)
    if verified != gm:
        raise AssertionError(
            "synthetic manifest did not satisfy the real archive verifier"
        )
    x["gradient_archive"].update(
        path=str(path.resolve()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        bytes=path.stat().st_size,
        raw_array_bytes=sum(a.nbytes for a in arrays.values()),
    )
    kwargs["expected_context"].update(
        gradient_archive_path=str(path.resolve()),
        gradient_archive_sha256=x["gradient_archive"]["sha256"],
    )


def synthetic_stage(kind):
    """Change one stage in a deep-copied metadata fixture; no performance data."""
    pack = case()
    x, gm, acceptance, _, _ = pack
    row = acceptance["attempts"][0]
    row.update(
        accepted=False,
        reason=kind,
        after=None,
        candidate_sha256=None,
        serialization_bytes_equal=False,
        candidate_bytes_equal_baseline=None,
        candidate_mask_sentinel_inactive=None,
        baseline_mask_sentinel_inactive=None,
        affine_base_logit_rounding_max_abs=None,
        effective_changed_parameters=0,
        fallback_bytes_equal=True,
    )
    for key in (
        "a",
        "b",
        "Ldir",
        "tau",
        "tau_unbounded",
        "step_size",
        "analytic_accepted",
    ):
        row.pop(key, None)
    if kind in ("zero_base_head_gradient", "nonfinite_observed_baseline_loss"):
        row.update(
            beta=None,
            base_gradient_l2=0.0,
            hinge_gradient_l2=0.5,
            gradient_inner_product=0.0,
        )
        gm["stream_steps"]["direction"].remove(1)
    if kind == "nonfinite_observed_baseline_loss":
        row["before"]["base"] = None
        for stream in ("base", "hinge"):
            gm["stream_steps"][stream].remove(1)
    x["step_receipts"][0].update(
        manual_correction_accepted=False,
        extra_head_gradient_calls=0
        if kind == "nonfinite_observed_baseline_loss"
        else 2,
    )
    for stream in ("base", "hinge", "direction"):
        count = len(gm["stream_steps"][stream])
        for name, spec in gm["arrays"].items():
            if name == "steps." + stream or name.startswith(stream + "."):
                spec["shape"][0] = count
                spec["bytes"] = (
                    math.prod(spec["shape"]) * np.dtype(spec["dtype"]).itemsize
                )
                spec["sha256"] = hashlib.sha256(
                    f"synthetic-only:{kind}:{name}:{count}".encode()
                ).hexdigest()
    x["gradient_archive"]["stream_steps"] = copy.deepcopy(gm["stream_steps"])
    x["gradient_archive"]["raw_array_bytes"] = sum(
        a["bytes"] for a in gm["arrays"].values()
    )
    counts = x["execution_counts"]
    counts["candidate_roundtrips"] -= 1
    counts["model_deserializations"] -= 1
    counts["model_serializations"] -= 2
    counts["guard_loss_forward_rows"] -= 32
    counts["hidden_feature_rows"] -= 32
    for key in (
        "manual_corrections_accepted",
        "manual_corrections_effective",
        "manual_corrections_byte_changed",
    ):
        counts[key] -= 1
        x[key] -= 1
    if kind == "nonfinite_observed_baseline_loss":
        counts["extra_head_gradient_calls"] -= 2
        x["extra_head_gradient_calls"] -= 2
        x["total_autograd_backward_calls"] -= 2
    gm["counts"] = copy.deepcopy(counts)
    x["acceptance_summary"] = {
        "attempts": 48,
        "accepted": 47,
        "rejected": 1,
        "reasons": dict(Counter(a["reason"] for a in acceptance["attempts"])),
    }
    return pack


class ReconcileTests(unittest.TestCase):
    def test_actual_metadata_three_completed_fits(self):
        for index in range(3):
            with self.subTest(index=index):
                result = run_case(case(index))
                self.assertEqual(result["status"], "reconciled")
                self.assertEqual(result["primary_named_step_tensors"], 288)
        self.assertEqual(run_case(case(2))["acceptance_summary"]["rejected"], 6)

    def test_missing_direction_rejected_legacy_gap(self):
        pack = case()
        pack[1]["stream_steps"]["direction"].pop()
        pack[0]["gradient_archive"]["stream_steps"]["direction"].pop()
        with tempfile.TemporaryDirectory(prefix="reconcile155_synthetic_") as directory:
            verified_synthetic_truncation(pack, directory)
            legacy_primary_only(pack)  # Even after the real archive verifier.
            checker = (
                legacy_primary_only
                if os.environ.get("RECONCILE155_RED") == "1"
                else run_case
            )
            with self.assertRaises(Q.ReconciliationError):
                checker(pack)

    def test_duplicate_or_reordered_stream_steps_rejected(self):
        for stream in ("primary", "base", "hinge", "direction"):
            for kind in ("duplicate", "reorder"):
                with self.subTest(stream=stream, kind=kind):
                    pack = case()
                    values = pack[1]["stream_steps"][stream]
                    if kind == "duplicate":
                        values[1] = values[0]
                    else:
                        values[0], values[1] = values[1], values[0]
                    with self.assertRaises(Q.ReconciliationError):
                        run_case(pack)

    def test_variable_valid_P_stages_are_not_forced_to_48_directions(self):
        expected = {
            "zero_base_head_gradient": (48, 47, 96),
            "nonfinite_observed_baseline_loss": (47, 47, 94),
            "nonfinite_head_direction": (48, 48, 96),
        }
        for reason, (base, direction, calls) in expected.items():
            with self.subTest(reason=reason):
                result = run_case(synthetic_stage(reason))
                self.assertEqual(result["stream_counts"]["base"], base)
                self.assertEqual(result["stream_counts"]["direction"], direction)
                self.assertEqual(result["extra_head_gradient_calls"], calls)

    def test_zero_gradient_cannot_claim_a_fabricated_direction(self):
        pack = synthetic_stage("zero_base_head_gradient")
        pack[1]["stream_steps"]["direction"].insert(0, 1)
        with self.assertRaises(Q.ReconciliationError):
            run_case(pack)

    def test_extra_gradient_calls_must_match_each_step_and_totals(self):
        changes = (
            lambda p: p[0].__setitem__("extra_head_gradient_calls", 95),
            lambda p: p[0].__setitem__("total_autograd_backward_calls", 48),
            lambda p: p[0]["step_receipts"][4].__setitem__(
                "extra_head_gradient_calls", 1
            ),
            lambda p: p[1]["counts"].__setitem__("hidden_feature_rows", 0),
        )
        for change in changes:
            pack = case()
            change(pack)
            with self.assertRaises(Q.ReconciliationError):
                run_case(pack)

    def test_all_execution_counters_recomputed_even_if_both_records_tampered(self):
        for key in Q.COUNT_KEYS:
            with self.subTest(key=key):
                pack = case()
                for counts in (pack[0]["execution_counts"], pack[1]["counts"]):
                    counts[key] = counts.get(key, 0) + 1
                with self.assertRaises(Q.ReconciliationError):
                    run_case(pack)

    def test_source_input_optimizer_and_model_binding(self):
        for kind in (
            "source",
            "input",
            "proxy",
            "optimizer",
            "initial",
            "final",
            "mode",
            "context",
        ):
            with self.subTest(kind=kind):
                pack = case()
                x, gm, _, _, _ = pack
                if kind == "source":
                    for record in (x, gm):
                        record["source_identities"]["fit_module"]["sha256"] = "0" * 64
                elif kind == "input":
                    gm["input_tensors"]["best"]["sha256"] = "0" * 64
                elif kind == "proxy":
                    gm["input_tensors"]["reference_proxies_sha256"] = "0" * 64
                elif kind == "optimizer":
                    gm["lr"] = x["lr"] = 0.081
                elif kind in ("initial", "final"):
                    gm[kind + "_model_sha256"] = x[kind + "_model_sha256"] = "0" * 64
                elif kind == "mode":
                    gm["mode"] = "D"
                else:
                    x["seed"] += 1
                with self.assertRaises(Q.ReconciliationError):
                    run_case(pack)

    def test_array_shapes_dtype_and_named_order_are_fixed(self):
        for kind in ("dtype", "shape", "bytes", "name", "order"):
            pack = case()
            if kind == "name":
                pack[1]["arrays"]["unexpected"] = copy.deepcopy(
                    next(iter(pack[1]["arrays"].values()))
                )
            elif kind == "order":
                pack[1]["parameter_order"].reverse()
            else:
                spec = pack[1]["arrays"]["direction.policy.weight"]
                if kind == "dtype":
                    spec["dtype"] = "<f4"
                elif kind == "shape":
                    spec["shape"][1] += 1
                else:
                    spec["bytes"] -= 8
            with self.assertRaises(Q.ReconciliationError):
                run_case(pack)

    def test_accepted_guards_and_last_model_hash_are_bound(self):
        changes = (
            lambda r: r.__setitem__("a", 0.0),
            lambda r: r.__setitem__("step_size", r["step_size"] * 2),
            lambda r: r.__setitem__("baseline_mask_sentinel_inactive", False),
            lambda r: r.__setitem__("candidate_mask_sentinel_inactive", False),
            lambda r: r["after"].__setitem__("base", r["before"]["base"] + 1),
            lambda r: r.__setitem__("candidate_sha256", "0" * 64),
        )
        for change in changes:
            pack = case()
            change(pack[2]["attempts"][-1])
            with self.assertRaises(Q.ReconciliationError):
                run_case(pack)

    def test_rejected_candidate_reason_and_fallback_are_bound(self):
        for kind in ("reason", "fallback", "manual"):
            pack = case(2)
            row = next(a for a in pack[2]["attempts"] if not a["accepted"])
            if kind == "reason":
                row["reason"] = "observed_hinge_increased"
            elif kind == "fallback":
                row["fallback_bytes_equal"] = False
            else:
                pack[0]["step_receipts"][row["step"] - 1][
                    "manual_correction_accepted"
                ] = True
            with self.assertRaises(Q.ReconciliationError):
                run_case(pack)

    def test_summary_duplicate_steps_and_sparse_zero_counters(self):
        pack = case(0)
        for record in (pack[0]["execution_counts"], pack[1]["counts"]):
            record["extra_head_gradient_calls"] = 0
        self.assertEqual(run_case(pack)["extra_head_gradient_calls"], 0)
        for change in (
            lambda p: p[2]["attempts"][1].__setitem__("step", 1),
            lambda p: p[0]["acceptance_summary"].__setitem__("accepted", 47),
            lambda p: p[0]["execution_counts"].__setitem__("unlogged_work", 1),
        ):
            pack = case()
            change(pack)
            with self.assertRaises(Q.ReconciliationError):
                run_case(pack)

    def test_independent_input_bytes_masks_proxy_and_mass(self):
        n, actions = 2, 3
        x = np.zeros((n, 256), dtype=np.float32)
        mask = np.array([[True, True, False]] * n)
        p = np.array([[0.9, 0.1, 0.0]] * n, dtype=np.float32)
        data = x, mask, p, np.zeros(n, dtype=np.float32)
        proxies = [{"vstar": 1.0, "class_min": {"0": 1.0, "1": 0.0}}] * n
        gaps = {
            "mask": mask.copy(),
            "best": np.array([[True, False, False]] * n),
            "gap": np.array([[0.0, 1.0, 0.0]] * n, dtype=np.float32),
            "floor": np.zeros(n, dtype=np.float32),
            "proxies": proxies,
        }
        result = Q.input_context(data, gaps)
        self.assertEqual(
            result["input_tensors"]["policy"]["sha256"],
            hashlib.sha256(p.tobytes()).hexdigest(),
        )
        self.assertEqual(
            result["target_normalization"]["maximum_mass"], 0.9999999776482582
        )
        before = p.tobytes()
        Q.input_context(data, gaps)
        self.assertEqual(p.tobytes(), before)
        old = result["input_tensors"]["best"]["sha256"]
        gaps["best"][0] = [False, True, False]
        self.assertNotEqual(
            Q.input_context(data, gaps)["input_tensors"]["best"]["sha256"], old
        )
        old = result["input_tensors"]["reference_proxies_sha256"]
        gaps["proxies"] = [{"vstar": 0.9, "class_min": {"0": 0.9, "1": 0.0}}] * n
        self.assertNotEqual(
            Q.input_context(data, gaps)["input_tensors"]["reference_proxies_sha256"],
            old,
        )

    def test_independent_mass_diagnostic_detects_shared_metadata_tampering(self):
        pack = case()
        for record in (pack[0], pack[1]):
            record["target_normalization"]["maximum_mass"] += 1e-4
        with self.assertRaises(Q.ReconciliationError):
            run_case(pack)


if __name__ == "__main__":
    unittest.main()
