"""Read-only reconciliation of completed Origin155 fit evidence.

Call verify_archive first. Independently reconstruct input_context from the
declared teacher/reference rows; do not copy expected inputs from the manifest.
This module imports neither fit155 nor Torch and executes no model.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter

import numpy as np

STEPS = 48
PARAMETERS = (
    "hidden.weight",
    "hidden.bias",
    "policy.weight",
    "policy.bias",
    "value.weight",
    "value.bias",
)
HEADS = ("policy.weight", "policy.bias")
SOURCE_KEYS = {"fit_module", "research_api", "model_helper"}
CONTEXT_KEYS = {
    "lane",
    "seed",
    "arm",
    "plan_sha256",
    "teacher_sha256",
    "initial_sha256",
    "final_sha256",
    "model_path",
    "gradient_archive_path",
    "gradient_archive_sha256",
    "acceptance_ledger_path",
    "acceptance_ledger_sha256",
}
NO_DIRECTION = {
    "nonfinite_observed_baseline_loss",
    "nonfinite_extra_gradient",
    "nonfinite_projection_scalar",
    "zero_base_head_gradient",
    "nonfinite_projection_beta",
}
PRE_GUARD = {
    "nonfinite_head_direction",
    "nonfinite_forward_or_affine_logits",
    "nonfinite_affine_rounding_diagnostic",
    "finite_mask_sentinel_not_inactive",
}
LOSS_KEYS = {"base", "ce", "mse", "hinge"}
COUNT_KEYS = {
    "model_serializations",
    "model_deserializations",
    "candidate_roundtrips",
    "monitoring_forward_rows",
    "primary_backward_calls",
    "primary_optimizer_updates",
    "training_update_forward_rows",
    "extra_head_gradient_calls",
    "hidden_feature_rows",
    "guard_loss_forward_rows",
    "manual_corrections_accepted",
    "manual_corrections_effective",
    "manual_corrections_byte_changed",
}


class ReconciliationError(ValueError):
    pass


def _check(condition, field, message="mismatch"):
    if not condition:
        raise ReconciliationError(f"{field}: {message}")


def _integer(value, field, minimum=0):
    _check(
        type(value) is int and value >= minimum, field, "expected nonnegative integer"
    )
    return value


def _finite(value, field):
    _check(
        type(value) in (int, float) and math.isfinite(value),
        field,
        "expected finite number",
    )
    return value


def _sha(value, field):
    _check(
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value),
        field,
        "invalid SHA-256",
    )
    return value


def _json_finite(value, field):
    if isinstance(value, dict):
        for key, item in value.items():
            _json_finite(item, field + "." + str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _json_finite(item, field + f"[{index}]")
    elif isinstance(value, float):
        _check(math.isfinite(value), field, "nonfinite JSON diagnostic")


def array_identity(value):
    """Independent C-order byte identity; no dtype conversion or fit helper."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    _check(not array.dtype.hasobject, "input array", "object arrays forbidden")
    raw = array.tobytes(order="C")
    return {
        "shape": list(array.shape),
        "dtype": array.dtype.str,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def input_context(data, gaps):
    """Build once per lane/teacher arm from actual R.L.tensors/R.gap_tensors."""
    x, mask, policy, value = data
    values = {
        "x": x,
        "mask": mask,
        "policy": policy,
        "value": value,
        "gap": gaps["gap"],
        "best": gaps["best"],
        "gap_mask": gaps["mask"],
        "floor": gaps["floor"],
    }
    arrays = {
        key: np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v)
        for key, v in values.items()
    }
    p = arrays["policy"]
    _check(p.ndim == 2 and p.shape[0] > 0 and p.shape[1] > 0, "input.policy.shape")
    n, actions = map(int, p.shape)
    shapes = {
        "x": (n, 256),
        "mask": (n, actions),
        "policy": (n, actions),
        "value": (n,),
        "gap": (n, actions),
        "best": (n, actions),
        "gap_mask": (n, actions),
        "floor": (n,),
    }
    for key, arr in arrays.items():
        dtype = (
            np.dtype(bool) if key in ("mask", "best", "gap_mask") else np.dtype("<f4")
        )
        _check(
            arr.shape == shapes[key] and arr.dtype == dtype,
            "input." + key,
            "shape/dtype mismatch",
        )
        _check(bool(np.isfinite(arr).all()), "input." + key, "nonfinite input")
    legal, best = arrays["mask"], arrays["best"]
    _check(np.array_equal(legal, arrays["gap_mask"]), "input.gap_mask")
    _check(
        bool(legal.any(1).all())
        and bool(best.any(1).all())
        and not bool((best & ~legal).any()),
        "input.support",
    )
    _check(
        not bool((p < 0).any()) and not bool((p[~legal] != 0).any()),
        "input.policy.support",
    )
    _check(len(gaps["proxies"]) == n, "input.proxies.length")
    identities = {key: array_identity(arr) for key, arr in arrays.items()}
    proxy_bytes = json.dumps(
        gaps["proxies"], sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    identities["reference_proxies_sha256"] = hashlib.sha256(proxy_bytes).hexdigest()
    masses = p.astype(np.float64).sum(axis=1)
    normalization = {
        "minimum_mass": float(masses.min()),
        "maximum_mass": float(masses.max()),
        "max_absolute_error": float(np.abs(masses - 1).max()),
        "mean_absolute_error": float(np.abs(masses - 1).mean()),
        "guard_target_renormalization": False,
    }
    return {
        "n_rows": n,
        "n_actions": actions,
        "input_tensors": identities,
        "target_normalization": normalization,
    }


def _loss(record, field):
    _check(
        isinstance(record, dict) and set(record) == LOSS_KEYS,
        field,
        "loss fields missing/extra",
    )
    for name, value in record.items():
        if value is not None:
            _finite(value, field + "." + name)
    return all(value is not None for value in record.values())


def _guard(row, field):
    for key in ("a", "b", "Ldir", "step_size"):
        _finite(row[key], field + "." + key)
    _check(
        row["a"] < 0 and row["b"] < 0 and row["Ldir"] > 0, field + ".analytic_slopes"
    )
    if row["tau"] is None:
        _check(row["tau_unbounded"] is True, field + ".tau_unbounded")
        tau = math.inf
    else:
        tau = _finite(row["tau"], field + ".tau")
        _check(tau > 0 and row["tau_unbounded"] is False, field + ".tau")
    chosen = min(0.08, 0.9 * tau, -row["a"] / row["Ldir"])
    _check(
        row["step_size"] == chosen and row["step_size"] > 0,
        field + ".step_size",
        "frozen step rule violated",
    )


def _attempt(row, primary, actions):
    field = f"acceptance.step{row['step']}"
    for key in (
        "accepted",
        "reason",
        "baseline_sha256",
        "candidate_sha256",
        "before",
        "after",
        "gamma",
        "sigma",
        "beta",
        "base_gradient_l2",
        "hinge_gradient_l2",
        "gradient_inner_product",
        "nonpolicy_bytes_equal",
        "serialization_bytes_equal",
        "effective_changed_parameters",
        "candidate_bytes_equal_baseline",
        "baseline_mask_sentinel_inactive",
        "candidate_mask_sentinel_inactive",
        "affine_base_logit_rounding_max_abs",
        "fallback_bytes_equal",
        "cpu_ns",
    ):
        _check(key in row, field + "." + key, "missing")
    _check(
        type(row["accepted"]) is bool and isinstance(row["reason"], str),
        field + ".decision",
    )
    _sha(row["baseline_sha256"], field + ".baseline_sha256")
    _check(row["gamma"] == 0.05 and row["sigma"] == 0.5, field + ".frozen_constants")
    _integer(row["cpu_ns"], field + ".cpu_ns")
    _check(
        primary["cpu_ns"] >= row["cpu_ns"],
        field + ".cpu_ns",
        "correction exceeds enclosing step",
    )
    base = _loss(row["before"], field + ".before")
    _check(
        base or row["reason"] == "nonfinite_observed_baseline_loss",
        field + ".baseline_stage",
    )
    _check(
        row["reason"] != "nonfinite_observed_baseline_loss" or not base,
        field + ".baseline_rejection",
    )
    direction = row["beta"] is not None
    if direction:
        _check(base and row["reason"] not in NO_DIRECTION, field + ".direction_stage")
        _check(_finite(row["beta"], field + ".beta") >= 0, field + ".beta")
        _check(
            _finite(row["base_gradient_l2"], field + ".base_gradient_l2") > 0,
            field + ".base_gradient_l2",
        )
        _check(
            _finite(row["hinge_gradient_l2"], field + ".hinge_gradient_l2") >= 0,
            field + ".hinge_gradient_l2",
        )
        _finite(row["gradient_inner_product"], field + ".gradient_inner_product")
    else:
        _check(
            row["reason"] in NO_DIRECTION,
            field + ".missing_direction",
            "reason requires captured direction",
        )
        if row["reason"] == "zero_base_head_gradient":
            _check(base and row["base_gradient_l2"] == 0, field + ".zero_base_gradient")
    hidden = direction and row["reason"] != "nonfinite_head_direction"
    if row["affine_base_logit_rounding_max_abs"] is not None:
        _check(
            hidden
            and _finite(row["affine_base_logit_rounding_max_abs"], field + ".rounding")
            >= 0,
            field + ".rounding",
        )
    analytic = row.get("analytic_accepted")
    _check(analytic is None or type(analytic) is bool, field + ".analytic_accepted")
    if analytic is not None:
        _check(
            hidden and row["baseline_mask_sentinel_inactive"] is True,
            field + ".analytic_stage",
        )
    else:
        _check(
            row["reason"] in NO_DIRECTION | PRE_GUARD, field + ".missing_analytic_stage"
        )
    if analytic is True:
        _guard(row, field)
    elif analytic is False:
        _check(row["step_size"] is None, field + ".rejected_guard_step")
    if row["reason"] == "finite_mask_sentinel_not_inactive":
        _check(
            row["baseline_mask_sentinel_inactive"] is False, field + ".baseline_mask"
        )
    for key in ("serialization_bytes_equal", "nonpolicy_bytes_equal"):
        _check(type(row[key]) is bool, field + "." + key)
    candidate = row["serialization_bytes_equal"]
    if candidate:
        _check(analytic is True, field + ".candidate_without_certificate")
        _sha(row["candidate_sha256"], field + ".candidate_sha256")
        _check(
            type(row["candidate_bytes_equal_baseline"]) is bool,
            field + ".candidate_bytes_equal_baseline",
        )
        _check(
            row["candidate_bytes_equal_baseline"]
            == (row["candidate_sha256"] == row["baseline_sha256"]),
            field + ".candidate_byte_identity",
        )
    else:
        _check(
            row["candidate_sha256"] is None
            and row["candidate_bytes_equal_baseline"] is None
            and row["after"] is None
            and row["candidate_mask_sentinel_inactive"] is None,
            field + ".unserialized_candidate_fields",
        )
    changed = _integer(
        row["effective_changed_parameters"], field + ".effective_changed_parameters"
    )
    _check(changed <= 33 * actions, field + ".head_change_count")
    if row["accepted"]:
        _check(
            candidate
            and row["nonpolicy_bytes_equal"] is True
            and row["candidate_mask_sentinel_inactive"] is True,
            field + ".accepted_invariants",
        )
        _check(
            row["fallback_bytes_equal"] is None
            and _loss(row["after"], field + ".after"),
            field + ".accepted_losses",
        )
        b, a = row["before"], row["after"]
        _check(
            a["base"] <= b["base"]
            and a["hinge"] <= b["hinge"]
            and a["mse"] == b["mse"],
            field + ".local_nonincrease",
        )
        identical = row["candidate_bytes_equal_baseline"]
        _check(
            row["reason"] == ("accepted_byte_identical" if identical else "accepted"),
            field + ".accepted_reason",
        )
        _check(not identical or changed == 0, field + ".byte_vs_numeric_change")
    else:
        _check(
            row["fallback_bytes_equal"] is True and changed == 0,
            field + ".rejected_fallback",
        )
        reason = row["reason"]
        if candidate:
            if reason == "candidate_loss_evaluation_failed":
                _check(
                    row["after"] is None
                    and row["candidate_mask_sentinel_inactive"] is None
                    and isinstance(row["candidate_loss_error"], str),
                    field + ".candidate_loss_exception",
                )
            else:
                finite_after = _loss(row["after"], field + ".after")
                b, a = row["before"], row["after"]
                if not finite_after:
                    expected_reason = "nonfinite_observed_candidate_loss"
                elif row["candidate_mask_sentinel_inactive"] is False:
                    expected_reason = "candidate_finite_mask_sentinel_not_inactive"
                else:
                    _check(
                        row["candidate_mask_sentinel_inactive"] is True,
                        field + ".candidate_mask",
                    )
                    expected_reason = (
                        "observed_value_mse_changed"
                        if a["mse"] != b["mse"]
                        else "observed_base_increased"
                        if a["base"] > b["base"]
                        else "observed_hinge_increased"
                        if a["hinge"] > b["hinge"]
                        else None
                    )
                _check(
                    reason == expected_reason and expected_reason is not None,
                    field + ".rejection_reason",
                )
        elif analytic is True:
            _check(
                reason
                in ("nonfinite_float32_candidate", "nonpolicy_candidate_changed"),
                field + ".pre_serialization_rejection",
            )
            _check(
                row["nonpolicy_bytes_equal"]
                == (reason != "nonpolicy_candidate_changed"),
                field + ".nonpolicy_rejection",
            )
    _check(
        primary["manual_correction_accepted"] is row["accepted"],
        field + ".step_receipt_decision",
    )
    _check(
        primary["extra_head_gradient_calls"] == (2 if base else 0),
        field + ".extra_head_calls",
    )
    return {
        "base": base,
        "hinge": base,
        "direction": direction,
        "hidden": hidden,
        "candidate": candidate,
    }


def reconcile_fit(
    x, gm, acceptance, mode, *, expected_sources, expected_inputs, expected_context
):
    """Reconcile verified-archive metadata against an independently bound context.

    expected_context contains CONTEXT_KEYS from the actual planned lane/files.
    expected_inputs is input_context(actual_data, actual_gaps). This verifies
    consistency, not SGD replay or the honesty of an untrusted producer.
    """
    try:
        return _reconcile(
            x, gm, acceptance, mode, expected_sources, expected_inputs, expected_context
        )
    except ReconciliationError:
        raise
    except (KeyError, TypeError, IndexError, OverflowError) as error:
        raise ReconciliationError(
            "missing or malformed evidence: " + str(error)
        ) from error


def _reconcile(x, gm, acceptance, mode, sources, inputs, context):
    _check(mode in ("F", "M", "G", "D", "P"), "mode")
    _check(set(context) == CONTEXT_KEYS, "expected_context.keys")
    _check(context["arm"] == mode, "expected_context.arm")
    for key in (
        "lane",
        "seed",
        "arm",
        "plan_sha256",
        "teacher_sha256",
        "initial_sha256",
        "final_sha256",
        "model_path",
    ):
        _check(x[key] == context[key], "fit." + key, "actual context mismatch")
    for key in CONTEXT_KEYS:
        if key.endswith("sha256"):
            _sha(context[key], "expected_context." + key)
    _check(
        x["schema"] == "origin155_fit/v1"
        and x["status"] == gm["status"] == "completed",
        "completion",
    )
    _check(
        gm["schema"] == "origin155_original_gradients/v1" and gm["mode"] == mode,
        "manifest.identity",
    )
    _check(
        gm["provenance"] == "original_execution_before_update", "manifest.provenance"
    )
    _check(
        gm["gradient_point"] == "after actual backward, before ordinary SGD update"
        and gm["extra_gradient_point"] == "current P theta_B after ordinary base SGD",
        "manifest.capture_points",
    )
    _check(set(sources) == SOURCE_KEYS, "expected_sources.keys")
    for key, identity in sources.items():
        _check(
            set(identity) == {"path", "sha256"} and isinstance(identity["path"], str),
            "expected_sources." + key,
        )
        _sha(identity["sha256"], "expected_sources." + key)
    _check(
        x["source_identities"] == gm["source_identities"] == sources,
        "source_identities",
    )
    _check(
        gm["input_tensors"] == inputs["input_tensors"],
        "manifest.input_tensors",
        "teacher/reference byte identities differ",
    )
    n = _integer(inputs["n_rows"], "expected_inputs.n_rows", 1)
    actions = _integer(inputs["n_actions"], "expected_inputs.n_actions", 1)
    _check(
        inputs["input_tensors"]["policy"]["shape"] == [n, actions],
        "expected_inputs.policy.shape",
    )
    for kind in ("initial", "final"):
        _check(
            gm[kind + "_model_sha256"]
            == x[kind + "_model_sha256"]
            == context[kind + "_sha256"],
            "model." + kind,
        )
    _check(
        x["target_normalization"] == gm["target_normalization"]
        and gm["target_normalization"]["guard_target_renormalization"] is False,
        "target_normalization",
    )
    normalization = inputs["target_normalization"]
    _check(
        set(normalization) == set(gm["target_normalization"])
        and normalization["guard_target_renormalization"] is False,
        "expected_target_normalization",
    )
    # Only scalar diagnostics allow this conservative double-summation error
    # allowance. Actual tensor bytes, sources and every count remain exact.
    mass_tolerance = (
        8
        * np.finfo(np.float64).eps
        * (actions + n + 1)
        * max(1.0, normalization["maximum_mass"])
    )
    for key in (
        "minimum_mass",
        "maximum_mass",
        "max_absolute_error",
        "mean_absolute_error",
    ):
        expected_mass = _finite(
            normalization[key], "expected_target_normalization." + key
        )
        observed_mass = _finite(
            gm["target_normalization"][key], "target_normalization." + key
        )
        _check(
            expected_mass >= 0 and observed_mass >= 0,
            "target_normalization." + key,
            "negative diagnostic",
        )
        _check(
            abs(observed_mass - expected_mass) <= mass_tolerance,
            "target_normalization." + key,
        )
    _check(
        gm["torch_version"] == x["torch_version"]
        and isinstance(x["torch_version"], str),
        "torch_version",
    )
    _check(
        type(gm["threads"]) is int
        and gm["threads"] == x["threads"] == 1
        and type(gm["interop_threads"]) is int
        and gm["interop_threads"] == 1,
        "thread_contract",
    )
    _check(x["selection"] == "fixed_final_update", "fit.selection")
    lam = 0.25 if mode == "D" else 0.0
    _check(
        x["optimizer"] == gm["optimizer"] == "torch.optim.SGD"
        and x["lr"] == gm["lr"] == 0.08
        and x["gap_lambda"] == gm["gap_lambda"] == lam,
        "optimizer_contract",
    )
    for field in (
        "updates",
        "optimizer_updates",
        "primary_optimizer_updates",
        "backward_passes",
    ):
        _check(_integer(x[field], "fit." + field) == STEPS, "fit." + field)
    _check(
        gm["planned_updates"] == gm["ordinary_updates"] == STEPS
        and x["backward_passes_scope"] == "ordinary_full_network_primary_calls",
        "primary_update_contract",
    )
    _json_finite(x, "fit")
    _json_finite(gm, "manifest")
    _json_finite(acceptance, "acceptance")
    steps = x["step_receipts"]
    _check(
        len(steps) == STEPS and [s["step"] for s in steps] == list(range(1, STEPS + 1)),
        "primary.step_indices",
    )
    for s in steps:
        for field in (
            "step",
            "backward_passes",
            "optimizer_updates",
            "extra_head_gradient_calls",
            "cpu_ns",
        ):
            _integer(s[field], "step." + field)
        _check(
            s["backward_passes"] == s["optimizer_updates"] == 1, "step.primary_calls"
        )
        _check(_finite(s["gradient_l2"], "step.gradient_l2") >= 0, "step.gradient_l2")
        _finite(s["objective"], "step.objective")
        _check(
            type(s["manual_correction_accepted"]) is bool,
            "step.manual_correction_accepted",
        )
    _check(
        [c["step"] for c in x["curve"]] == [0, 8, 16, 24, 32, 40, 48],
        "curve.step_indices",
    )
    _check(
        acceptance["schema"] == "origin155_P_acceptance/v1"
        and acceptance["mode"] == mode
        and acceptance["heldout_used"] is False
        and acceptance["comparator"] == "current_P_post_base_SGD_theta_B",
        "acceptance.scope",
    )
    ledger = acceptance["attempts"]
    expected_streams = {"primary": list(range(1, STEPS + 1))}
    stages = []
    if mode == "P":
        _check(
            len(ledger) == STEPS
            and [a["step"] for a in ledger] == list(range(1, STEPS + 1)),
            "acceptance.step_indices",
        )
        for row, primary in zip(ledger, steps):
            _integer(row["step"], "acceptance.step")
            stages.append(_attempt(row, primary, actions))
        for stream in ("base", "hinge", "direction"):
            expected_streams[stream] = [
                i + 1 for i, stage in enumerate(stages) if stage[stream]
            ]
        last = ledger[-1]
        _check(
            (last["candidate_sha256"] if last["accepted"] else last["baseline_sha256"])
            == context["final_sha256"],
            "acceptance.final_model_binding",
        )
    else:
        _check(
            ledger == []
            and all(
                s["extra_head_gradient_calls"] == 0
                and s["manual_correction_accepted"] is False
                for s in steps
            ),
            "ordinary_fit_has_P_activity",
        )
    _check(set(gm["stream_steps"]) == set(expected_streams), "gradient.stream_keys")
    for stream, expected in expected_streams.items():
        actual = gm["stream_steps"][stream]
        _check(
            isinstance(actual, list)
            and all(type(i) is int for i in actual)
            and actual == expected,
            "gradient." + stream + ".steps",
            "missing, duplicate, reordered, or impossible captured step",
        )
    ga = x["gradient_archive"]
    _check(
        ga["stream_steps"] == expected_streams and ga["verified_readback"] is True,
        "archive.wrapper_streams",
    )
    _check(
        ga["path"] == context["gradient_archive_path"]
        and ga["sha256"] == context["gradient_archive_sha256"],
        "archive.wrapper_identity",
    )
    _check(
        x["acceptance_ledger"]["path"] == context["acceptance_ledger_path"]
        and x["acceptance_ledger"]["sha256"] == context["acceptance_ledger_sha256"],
        "acceptance.wrapper_identity",
    )
    _check(
        gm["parameter_order"] == list(PARAMETERS)
        and gm["head_parameter_order"] == list(HEADS),
        "gradient.parameter_order",
    )
    shapes = dict(
        zip(PARAMETERS, ((32, 256), (32,), (actions, 32), (actions,), (1, 32), (1,)))
    )
    expected_arrays = {}
    for stream, indices in expected_streams.items():
        expected_arrays["steps." + stream] = ([len(indices)], "<i8", 8 * len(indices))
        for name in PARAMETERS if stream == "primary" else HEADS:
            shape = [len(indices), *shapes[name]]
            dtype = "<f8" if stream == "direction" else "<f4"
            size = math.prod(shape) * (8 if stream == "direction" else 4)
            expected_arrays[stream + "." + name] = (shape, dtype, size)
    _check(set(gm["arrays"]) == set(expected_arrays), "gradient.array_keys")
    for key, (shape, dtype, size) in expected_arrays.items():
        spec = gm["arrays"][key]
        _check(
            set(spec) == {"shape", "dtype", "bytes", "sha256"}
            and spec["shape"] == shape
            and spec["dtype"] == dtype
            and spec["bytes"] == size,
            "gradient.array." + key,
        )
        _sha(spec["sha256"], "gradient.array." + key + ".sha256")
    _check(
        ga["raw_array_bytes"] == sum(v[2] for v in expected_arrays.values()),
        "archive.raw_array_bytes",
    )
    accepted = sum(int(r["accepted"]) for r in ledger)
    effective = sum(
        int(r["accepted"] and r["effective_changed_parameters"] > 0) for r in ledger
    )
    byte_changed = sum(
        int(r["accepted"] and not r["candidate_bytes_equal_baseline"]) for r in ledger
    )
    roundtrips = sum(int(s["candidate"]) for s in stages)
    extras = 2 * len(expected_streams.get("base", []))
    totals = {
        "primary_backward_calls": STEPS,
        "primary_optimizer_updates": STEPS,
        "training_update_forward_rows": n * STEPS,
        "monitoring_forward_rows": n * 7,
        "extra_head_gradient_calls": extras,
        "guard_loss_forward_rows": n * (len(ledger) + roundtrips),
        "hidden_feature_rows": n * sum(int(s["hidden"]) for s in stages),
        "candidate_roundtrips": roundtrips,
        "model_deserializations": roundtrips,
        "model_serializations": 2 + 2 * len(ledger) + 2 * roundtrips,
        "manual_corrections_accepted": accepted,
        "manual_corrections_effective": effective,
        "manual_corrections_byte_changed": byte_changed,
    }
    _check(x["execution_counts"] == gm["counts"], "execution_counts.cross_record")
    for record in (x["execution_counts"], gm["counts"]):
        _check(set(record) <= COUNT_KEYS, "execution_counts.keys")
        for key, value in record.items():
            _integer(value, "execution_counts." + key)
        for key, value in totals.items():
            _check(
                record.get(key, 0) == value,
                "execution_counts." + key,
                "ledger/stream accounting mismatch",
            )
    top = {
        "extra_head_gradient_calls": extras,
        "total_autograd_backward_calls": STEPS + extras,
        "manual_corrections_accepted": accepted,
        "manual_corrections_effective": effective,
        "manual_corrections_byte_changed": byte_changed,
        "training_update_forward_rows": n * STEPS,
    }
    for key, value in top.items():
        _check(_integer(x[key], "fit." + key) == value, "fit." + key)
    _check(
        sum(s["extra_head_gradient_calls"] for s in steps) == extras,
        "step.extra_call_total",
    )
    summary = {
        "attempts": len(ledger),
        "accepted": accepted,
        "rejected": len(ledger) - accepted,
        "reasons": dict(Counter(r["reason"] for r in ledger)),
    }
    _check(x["acceptance_summary"] == summary, "acceptance.summary")
    return {
        "status": "reconciled",
        "mode": mode,
        "primary_named_step_tensors": STEPS * len(PARAMETERS),
        "stream_steps": expected_streams,
        "stream_counts": {k: len(v) for k, v in expected_streams.items()},
        "extra_head_gradient_calls": extras,
        "total_autograd_backward_calls": STEPS + extras,
        "acceptance_summary": summary,
        "execution_counts": totals,
        "raw_array_bytes": ga["raw_array_bytes"],
        "archive_sha256": ga["sha256"],
        "source_identities": sources,
        "inputs_bound": True,
        "final_model_bound": True,
        "mass_diagnostic_float64_tolerance": float(mass_tolerance),
        "scope": "recorded execution and independently supplied context; no retraining or performance credit",
    }
