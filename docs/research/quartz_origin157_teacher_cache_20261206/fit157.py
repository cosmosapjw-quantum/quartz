"""Origin157 original-gradient SGD: retained P/Q and cached-autograd PC correction.

The root module owns the loss, data, model format and experimental protocol.
No fitting occurs on import. R06/R07 describe an exact-real affine path; the
actual serialized float32 training losses independently gate every correction.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import os
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

STEPS = 48
LR = 0.08
GAMMA = 0.05
PARAMETER_NAMES = (
    "hidden.weight",
    "hidden.bias",
    "policy.weight",
    "policy.bias",
    "value.weight",
    "value.bias",
)
HEAD_NAMES = ("policy.weight", "policy.bias")
MANIFEST_KEY = "manifest_utf8"
PARENT_FIT156_SHA256 = (
    "96e5ae8d31ff58cb54f10fd561d6c7edfd4d6d9b8bd50620df4010eda064b2b3"
)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("xb") as stream:
        stream.write(
            json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode()
            + b"\n"
        )
    os.replace(temporary, path)


def _array_spec(array):
    array = np.ascontiguousarray(array)
    return {
        "shape": list(array.shape),
        "dtype": array.dtype.str,
        "sha256": _digest(array.tobytes()),
        "bytes": array.nbytes,
    }


def _source_identity(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": _digest(path.read_bytes())}


def _model_bytes(api, net, actions, counts):
    counts["model_serializations"] += 1
    return api.L.bytes_net(net, actions)


class GradientCapture:
    """One fit's actual tensors; independent streams retain failure prefixes."""

    def __init__(self, net, mode):
        shapes = {name: tuple(p.shape) for name, p in net.named_parameters()}
        self.specs = {"primary": (PARAMETER_NAMES, "<f4")}
        if mode in ("P", "PC", "Q"):
            self.specs.update(
                base=(HEAD_NAMES, "<f4"),
                hinge=(HEAD_NAMES, "<f4"),
                direction=(HEAD_NAMES, "<f8"),
            )
        self.shapes = shapes
        self.steps = {stream: [] for stream in self.specs}
        self.values = {
            stream: {name: [] for name in names}
            for stream, (names, _) in self.specs.items()
        }

    def add(self, stream, step, tensors):
        names, dtype = self.specs[stream]
        if len(tensors) != len(names) or (
            self.steps[stream] and step <= self.steps[stream][-1]
        ):
            raise ValueError("invalid original-gradient stream step")
        copied = []
        for name, tensor in zip(names, tensors):
            source = (
                tensor.detach().cpu().numpy()
                if hasattr(tensor, "detach")
                else np.asarray(tensor)
            )
            if source.dtype != np.dtype(dtype) or source.shape != self.shapes[name]:
                raise ValueError("gradient dtype or shape changed: " + name)
            copied.append(np.array(source, copy=True, order="C"))
        for name, value in zip(names, copied):
            self.values[stream][name].append(value)
        self.steps[stream].append(int(step))

    def arrays(self):
        result = {}
        for stream, (names, dtype) in self.specs.items():
            result["steps." + stream] = np.asarray(self.steps[stream], dtype="<i8")
            for name in names:
                values = self.values[stream][name]
                result[stream + "." + name] = (
                    np.stack(values)
                    if values
                    else np.empty((0,) + self.shapes[name], dtype=dtype)
                )
        return result


def verify_archive(path):
    """Read every unpickled array and verify its declared raw-byte identity."""
    with np.load(path, allow_pickle=False) as archive:
        encoded = archive[MANIFEST_KEY]
        if encoded.dtype != np.dtype("uint8") or encoded.ndim != 1:
            raise ValueError("invalid archive manifest encoding")
        manifest = json.loads(encoded.tobytes())
        if manifest.get("schema") != "origin157_original_gradients/v1":
            raise ValueError("unknown gradient archive schema")
        if set(archive.files) != set(manifest["arrays"]) | {MANIFEST_KEY}:
            raise ValueError("gradient archive key mismatch")
        for key, expected in manifest["arrays"].items():
            array = archive[key]
            if array.dtype.hasobject or _array_spec(array) != expected:
                raise ValueError("gradient archive tensor mismatch: " + key)
        for stream, steps in manifest["stream_steps"].items():
            if archive["steps." + stream].tolist() != steps:
                raise ValueError("gradient step identity mismatch")
            names = PARAMETER_NAMES if stream == "primary" else HEAD_NAMES
            for name in names:
                if archive[stream + "." + name].shape[0] != len(steps):
                    raise ValueError("gradient capture prefix length mismatch")
    return manifest


def _write_archive(path, capture, metadata):
    path = Path(path)
    if path.exists():
        raise FileExistsError("gradient archive already exists: " + str(path))
    arrays = capture.arrays()
    manifest = {
        **metadata,
        "schema": "origin157_original_gradients/v1",
        "parameter_order": list(PARAMETER_NAMES),
        "head_parameter_order": list(HEAD_NAMES),
        "stream_steps": capture.steps,
        "arrays": {key: _array_spec(value) for key, value in arrays.items()},
    }
    encoded = np.frombuffer(_canonical(manifest), dtype=np.uint8)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, **arrays, **{MANIFEST_KEY: encoded})
    # Verify the temporary container before exposing its completed name.
    if verify_archive(temporary) != manifest:
        raise ValueError("gradient manifest roundtrip mismatch")
    os.replace(temporary, path)
    if verify_archive(path) != manifest:
        raise ValueError("gradient archive final readback mismatch")
    return {
        "path": str(path.resolve()),
        "sha256": _digest(path.read_bytes()),
        "bytes": path.stat().st_size,
        "raw_array_bytes": sum(a.nbytes for a in arrays.values()),
        "verified_readback": True,
        "stream_steps": copy.deepcopy(capture.steps),
    }


def _envelope(intercept, direction):
    maximum = float(np.max(intercept))
    active = intercept == maximum
    slope = float(np.max(direction[active]))
    faster = direction > slope
    if not bool(np.any(faster)):
        return maximum, slope, math.inf, int(active.sum())
    numerator = maximum - intercept[faster]
    denominator = direction[faster] - slope
    crossings = numerator / denominator
    if not bool(np.isfinite(crossings).all()) or bool((crossings <= 0).any()):
        raise ArithmeticError("nonfinite_or_nonpositive_envelope_event")
    return maximum, slope, float(np.min(crossings)), int(active.sum())


def line_guard(logits, direction, policy, mask, gap, best):
    """Finite implementation of the actual-mass legal-support affine guard.

    This is not interval arithmetic. A successful guard still requires the
    independent serialized float32 observed-loss checks in _correction.
    """
    result = {
        "analytic_accepted": False,
        "reason": None,
        "a": None,
        "b": None,
        "Ldir": None,
        "tau": None,
        "tau_unbounded": False,
        "step_size": None,
    }
    try:
        z, u, p, q = (
            np.asarray(a, dtype=np.float64) for a in (logits, direction, policy, gap)
        )
        legal, good = np.asarray(mask), np.asarray(best)
        if (
            z.ndim != 2
            or not len(z)
            or not (
                z.shape == u.shape == p.shape == q.shape == legal.shape == good.shape
            )
        ):
            raise ValueError("invalid_affine_shapes")
        if legal.dtype != np.dtype(bool) or good.dtype != np.dtype(bool):
            raise ValueError("invalid_affine_masks")
        if not all(bool(np.isfinite(a).all()) for a in (z, u, p, q)):
            raise ArithmeticError("nonfinite_affine_inputs")
        if bool((p < 0).any()) or bool((p[~legal] != 0).any()):
            raise ValueError("invalid_stored_targets")
        if (
            not bool(legal.any(1).all())
            or not bool(good.any(1).all())
            or bool((good & ~legal).any())
        ):
            raise ValueError("empty_or_incompatible_affine_support")
        slopes, curvatures, hinge_slopes = [], [], []
        tau = math.inf
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            for zi, ui, pi, qi, mi, bi in zip(z, u, p, q, legal, good):
                zl, ul, pl = zi[mi], ui[mi], pi[mi]
                mass = float(pl.sum())
                weights = np.exp(zl - zl.max())
                weights /= weights.sum()
                slopes.append(float(mass * np.dot(weights, ul) - np.dot(pl, ul)))
                curvatures.append(float(mass * (ul.max() - ul.min()) ** 2 / 4.0))
                upper = _envelope(qi[mi] + zl, ul)
                lower = _envelope(zi[bi], ui[bi])
                hinge_slopes.append(upper[1] - lower[1])
                tau = min(tau, upper[2], lower[2])
            a = float(np.mean(slopes))
            b = float(np.mean(hinge_slopes))
            curvature = float(np.mean(curvatures))
        if not all(math.isfinite(v) for v in (a, b, curvature)):
            raise ArithmeticError("nonfinite_guard_scalar")
        result.update(
            a=a,
            b=b,
            Ldir=curvature,
            tau=None if math.isinf(tau) else tau,
            tau_unbounded=math.isinf(tau),
        )
        if not a < 0:
            result["reason"] = "nonnegative_ce_slope"
        elif not b < 0:
            result["reason"] = "nonnegative_hinge_right_derivative"
        elif not curvature > 0:
            result["reason"] = "zero_directional_curvature"
        else:
            step = min(LR, 0.9 * tau, -a / curvature)
            if not math.isfinite(step) or step <= 0:
                raise ArithmeticError("nonfinite_or_nonpositive_step")
            result.update(
                analytic_accepted=True,
                reason="analytic_segment_accepted",
                step_size=step,
            )
    except (ArithmeticError, FloatingPointError, ValueError) as error:
        result["reason"] = str(error)
    return result


def _roundtrip_candidate(api, candidate, actions, path, counts):
    torch = api.L.torch_runtime()
    payload = _model_bytes(api, candidate, actions, counts)
    path = Path(path)
    with path.open("xb") as stream:
        stream.write(payload)
    state = torch.get_rng_state().clone()
    try:
        counts["model_deserializations"] += 1
        loaded = api.L.load_net(path, actions)
    finally:
        torch.set_rng_state(state)
    actual = _model_bytes(api, loaded, actions, counts)
    if actual != payload or path.read_bytes() != payload:
        raise ValueError("candidate_serialization_changed_bytes")
    counts["candidate_roundtrips"] += 1
    path.unlink()
    return loaded, payload


def _loss_values(parts):
    values = {
        "base": float(parts[0].detach()),
        "ce": float(parts[1].detach()),
        "mse": float(parts[2].detach()),
        "hinge": float(parts[3].detach()),
    }
    # Nonfinite observations must not make the rejection/failure ledger itself
    # impossible to serialize. The caller records a classified rejection.
    return {
        name: value if math.isfinite(value) else None for name, value in values.items()
    }


def _finite_mask_inactive(torch, logits, mask, best):
    if not bool(torch.isfinite(logits).all()):
        return False
    legal_max = logits.masked_fill(~mask, -math.inf).max(1).values.double()
    best_max = logits.masked_fill(~best, -math.inf).max(1).values.double()
    return bool((best_max > -1e9).all()) and bool(
        (torch.exp(-1e9 - legal_max) == 0).all()
    )


def _correction(api, net, data, gaps, capture, step, artifact_dir, counts, ledger):
    torch = api.L.torch_runtime()
    named = dict(net.named_parameters())
    actions = net.policy.out_features
    snapshot = {name: p.detach().clone() for name, p in named.items()}
    baseline_bytes = _model_bytes(api, net, actions, counts)
    row = {
        "step": step,
        "accepted": False,
        "reason": None,
        "baseline_sha256": _digest(baseline_bytes),
        "candidate_sha256": None,
        "before": None,
        "after": None,
        "gamma": GAMMA,
        "sigma": 0.5,
        "beta": None,
        "base_gradient_l2": None,
        "hinge_gradient_l2": None,
        "gradient_inner_product": None,
        "nonpolicy_bytes_equal": True,
        "serialization_bytes_equal": False,
        "effective_changed_parameters": 0,
        "candidate_bytes_equal_baseline": None,
        "baseline_mask_sentinel_inactive": None,
        "candidate_mask_sentinel_inactive": None,
        "affine_base_logit_rounding_max_abs": None,
        "fallback_bytes_equal": None,
    }
    # Append before any fallible gradient/serialization work so failures retain
    # the actual attempted step's audit prefix as well as its tensors.
    ledger.append(row)
    counts["correction_attempts"] += 1
    c0 = time.process_time_ns()
    try:
        counts["guard_loss_forward_rows"] += len(data[0])
        counts["correction_hidden_forward_rows"] += len(data[0])
        counts["correction_value_forward_rows"] += len(data[0])
        parts = api.loss_parts(net, data, gaps, 0.0)
        row["before"] = _loss_values(parts)
        if any(value is None for value in row["before"].values()):
            row["reason"] = "nonfinite_observed_baseline_loss"
            return row
        heads = tuple(named[name] for name in HEAD_NAMES)
        counts["extra_head_gradient_calls"] += 1
        gbase = torch.autograd.grad(parts[0], heads, retain_graph=True)
        capture.add("base", step, gbase)
        counts["extra_head_gradient_calls"] += 1
        ghinge = torch.autograd.grad(parts[3], heads)
        capture.add("hinge", step, ghinge)
        if not all(bool(torch.isfinite(g).all()) for g in (*gbase, *ghinge)):
            row["reason"] = "nonfinite_extra_gradient"
            return row
        gb = tuple(g.detach().double() for g in gbase)
        gh = tuple(g.detach().double() for g in ghinge)
        norm2 = sum(float(g.square().sum()) for g in gb)
        hn2 = sum(float(g.square().sum()) for g in gh)
        dot = sum(float((a * b).sum()) for a, b in zip(gb, gh))
        if not all(math.isfinite(v) for v in (norm2, hn2, dot)):
            row["reason"] = "nonfinite_projection_scalar"
            return row
        row.update(
            base_gradient_l2=math.sqrt(norm2),
            hinge_gradient_l2=math.sqrt(hn2),
            gradient_inner_product=dot,
        )
        if norm2 <= 0:
            row["reason"] = "zero_base_head_gradient"
            return row
        beta = max(0.0, GAMMA - dot / norm2)
        if not math.isfinite(beta):
            row["reason"] = "nonfinite_projection_beta"
            return row
        row["beta"] = beta
        direction = tuple(-h - beta * g for g, h in zip(gb, gh))
        capture.add("direction", step, direction)
        if not all(bool(torch.isfinite(d).all()) for d in direction):
            row["reason"] = "nonfinite_head_direction"
            return row
        with torch.no_grad():
            counts["hidden_feature_rows"] += len(data[0])
            counts["affine_stage_reached"] += 1
            counts["correction_hidden_forward_rows"] += len(data[0])
            hidden = torch.relu(net.hidden(data[0])).double()
            z = (
                hidden @ net.policy.weight.detach().double().T
                + net.policy.bias.detach().double()
            )
            u = hidden @ direction[0].T + direction[1]
            forward_z = parts[4].detach()
            if not all(
                bool(torch.isfinite(value).all()) for value in (z, u, forward_z)
            ):
                row["reason"] = "nonfinite_forward_or_affine_logits"
                return row
            # The ideal affine path uses the actual frozen float32 hidden
            # features and stored head parameters, with float64 arithmetic.
            rounding = float((z - forward_z.double()).abs().max())
            if not math.isfinite(rounding):
                row["reason"] = "nonfinite_affine_rounding_diagnostic"
                return row
            row["affine_base_logit_rounding_max_abs"] = rounding
            mask = data[1]
            row["baseline_mask_sentinel_inactive"] = _finite_mask_inactive(
                torch, forward_z, mask, gaps["best"]
            )
            if not row["baseline_mask_sentinel_inactive"]:
                row["reason"] = "finite_mask_sentinel_not_inactive"
                return row
        guard = line_guard(
            z.numpy(),
            u.numpy(),
            data[2].detach().double().numpy(),
            mask.numpy(),
            gaps["gap"].double().numpy(),
            gaps["best"].numpy(),
        )
        row.update(guard)
        if not guard["analytic_accepted"]:
            return row
        candidate = copy.deepcopy(net)
        with torch.no_grad():
            for name, delta in zip(HEAD_NAMES, direction):
                candidate_param = dict(candidate.named_parameters())[name]
                candidate_param.copy_(
                    (snapshot[name].double() + guard["step_size"] * delta).float()
                )
        if not all(bool(torch.isfinite(p).all()) for p in candidate.parameters()):
            row["reason"] = "nonfinite_float32_candidate"
            return row
        for name, p in candidate.named_parameters():
            if (
                name not in HEAD_NAMES
                and p.detach().numpy().tobytes() != snapshot[name].numpy().tobytes()
            ):
                row["nonpolicy_bytes_equal"] = False
                row["reason"] = "nonpolicy_candidate_changed"
                return row
        loaded, payload = _roundtrip_candidate(
            api,
            candidate,
            actions,
            Path(artifact_dir) / f"candidate_step_{step:02d}.bin",
            counts,
        )
        row.update(
            candidate_sha256=_digest(payload),
            serialization_bytes_equal=True,
            candidate_bytes_equal_baseline=payload == baseline_bytes,
        )
        with torch.no_grad():
            counts["guard_loss_forward_rows"] += len(data[0])
            counts["candidate_guard_stage_reached"] += 1
            counts["correction_hidden_forward_rows"] += len(data[0])
            counts["correction_value_forward_rows"] += len(data[0])
            try:
                after = api.loss_parts(loaded, data, gaps, 0.0)
            except (AssertionError, ArithmeticError) as error:
                row.update(
                    reason="candidate_loss_evaluation_failed",
                    candidate_loss_error=str(error),
                )
                return row
            row["after"] = _loss_values(after)
            row["candidate_mask_sentinel_inactive"] = _finite_mask_inactive(
                torch, after[4].detach(), mask, gaps["best"]
            )
        if any(value is None for value in row["after"].values()):
            row["reason"] = "nonfinite_observed_candidate_loss"
        elif not row["candidate_mask_sentinel_inactive"]:
            row["reason"] = "candidate_finite_mask_sentinel_not_inactive"
        elif row["after"]["mse"] != row["before"]["mse"]:
            row["reason"] = "observed_value_mse_changed"
        elif row["after"]["base"] > row["before"]["base"]:
            row["reason"] = "observed_base_increased"
        elif row["after"]["hinge"] > row["before"]["hinge"]:
            row["reason"] = "observed_hinge_increased"
        else:
            with torch.no_grad():
                for name, p in loaded.named_parameters():
                    named[name].copy_(p)
            if _model_bytes(api, net, actions, counts) != payload:
                raise ValueError("accepted_model_copy_changed_bytes")
            changed = sum(
                int((named[name].detach() != before).sum())
                for name, before in snapshot.items()
            )
            row.update(
                accepted=True,
                reason="accepted_byte_identical"
                if payload == baseline_bytes
                else "accepted",
                effective_changed_parameters=changed,
            )
            counts["manual_corrections_accepted"] += 1
            counts["manual_corrections_effective"] += int(changed > 0)
            counts["manual_corrections_byte_changed"] += int(payload != baseline_bytes)
        return row
    except BaseException as error:
        row.update(
            reason="correction_exception",
            exception_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        if not row["accepted"]:
            with torch.no_grad():
                for name, p in named.items():
                    p.copy_(snapshot[name])
            row["fallback_bytes_equal"] = (
                _model_bytes(api, net, actions, counts) == baseline_bytes
            )
            if not row["fallback_bytes_equal"]:
                raise ValueError("P fallback did not restore every parameter byte")
        row["cpu_ns"] = time.process_time_ns() - c0


def _head_pullbacks(torch, hidden, logits, data, gaps, *, sentinel=-1e9):
    """Actual finite-mask Jacobian, including constant sentinel max branches.

    Uses the rounded hinge expression in the same order as the authoritative
    objective. This algebraic float32 path is not asserted bit-identical to
    autograd's separately ordered softmax backward reduction.
    """
    _, mask, policy, _ = data
    n = len(hidden)
    if n <= 0 or hidden.ndim != 2 or logits.shape != mask.shape:
        raise ValueError("invalid cached head shapes")
    with torch.no_grad():
        masked_logits = logits.masked_fill(~mask, sentinel)
        mass = policy.sum(1, keepdim=True)
        residual_base = (
            (mass * torch.softmax(masked_logits, 1) - policy) / n
        ).masked_fill(~mask, 0.0)
        best = gaps["best"]
        best_selected = logits.masked_fill(~best, sentinel).max(1)
        expression = (gaps["gap"] + logits - best_selected.values[:, None]).masked_fill(
            ~mask, sentinel
        )
        hinge_selected = expression.max(1)
        i, j = hinge_selected.indices[:, None], best_selected.indices[:, None]
        legal_i = mask.gather(1, i).to(logits.dtype)
        best_j = best.gather(1, j).to(logits.dtype)
        residual_hinge = torch.zeros_like(logits)
        residual_hinge.scatter_add_(1, i, legal_i / n)
        residual_hinge.scatter_add_(1, j, -(legal_i * best_j) / n)
        base = (residual_base.T @ hidden, residual_base.sum(0))
        hinge = (residual_hinge.T @ hidden, residual_hinge.sum(0))
        selection = {
            "hinge_indices": i.flatten().tolist(),
            "best_indices": j.flatten().tolist(),
            "hinge_selected_legal": legal_i.bool().flatten().tolist(),
            "best_selected_supported": best_j.bool().flatten().tolist(),
            "general_mask_jacobian": True,
        }
    return base, hinge, selection


def _cached_snapshot(api, net, data, gaps, counts):
    """One current post-base snapshot; no state is retained across SGD updates."""
    torch = api.L.torch_runtime()
    with torch.no_grad():
        counts["cached_hidden_rows"] += len(data[0])
        counts["correction_hidden_forward_rows"] += len(data[0])
        hidden = torch.relu(net.hidden(data[0]))
        counts["cached_policy_rows"] += len(data[0])
        logits = net.policy(hidden)
        counts["cached_value_rows"] += len(data[0])
        counts["correction_value_forward_rows"] += len(data[0])
        value = torch.tanh(net.value(hidden)).squeeze(-1)
        parts = api.loss_parts_from_outputs(logits, value, data, gaps, 0.0)
    return hidden, value, parts


def _cached_guard_parts(api, loaded, hidden, value, data, gaps, counts):
    """Use saved head on the identical hidden snapshot and unchanged value."""
    torch = api.L.torch_runtime()
    with torch.no_grad():
        counts["candidate_cached_guard_rows"] += len(data[0])
        counts["candidate_guard_stage_reached"] += 1
        counts["cached_avoided_hidden_rows"] += len(data[0])
        counts["cached_avoided_value_rows"] += len(data[0])
        counts["cached_policy_rows"] += len(data[0])
        logits = loaded.policy(hidden)
        return api.loss_parts_from_outputs(logits, value, data, gaps, 0.0)


def _correction_cached(
    api, net, data, gaps, capture, step, artifact_dir, counts, ledger
):
    torch = api.L.torch_runtime()
    named = dict(net.named_parameters())
    actions = net.policy.out_features
    snapshot = {name: p.detach().clone() for name, p in named.items()}
    baseline_bytes = _model_bytes(api, net, actions, counts)
    row = {
        "step": step,
        "accepted": False,
        "reason": None,
        "baseline_sha256": _digest(baseline_bytes),
        "candidate_sha256": None,
        "before": None,
        "after": None,
        "gamma": GAMMA,
        "sigma": 0.5,
        "beta": None,
        "base_gradient_l2": None,
        "hinge_gradient_l2": None,
        "gradient_inner_product": None,
        "nonpolicy_bytes_equal": True,
        "serialization_bytes_equal": False,
        "effective_changed_parameters": 0,
        "candidate_bytes_equal_baseline": None,
        "baseline_mask_sentinel_inactive": None,
        "candidate_mask_sentinel_inactive": None,
        "affine_base_logit_rounding_max_abs": None,
        "fallback_bytes_equal": None,
    }
    # Append before any fallible gradient/serialization work so failures retain
    # the actual attempted step's audit prefix as well as its tensors.
    ledger.append(row)
    counts["correction_attempts"] += 1
    c0 = time.process_time_ns()
    try:
        cached_hidden, cached_value, parts = _cached_snapshot(
            api, net, data, gaps, counts
        )
        row["head_gradient_provider"] = "algebraic_before_update"
        row["hidden_snapshot_sha256"] = _digest(
            cached_hidden.detach().numpy().tobytes()
        )
        row["loaded_nonpolicy_bytes_equal"] = None
        row["before"] = _loss_values(parts)
        if any(value is None for value in row["before"].values()):
            row["reason"] = "nonfinite_observed_baseline_loss"
            return row
        gbase, ghinge, selection = _head_pullbacks(
            torch, cached_hidden, parts[4], data, gaps
        )
        counts["algebraic_head_pulls"] += 2
        row["selected_jacobian"] = selection
        capture.add("base", step, gbase)
        capture.add("hinge", step, ghinge)
        if not all(bool(torch.isfinite(g).all()) for g in (*gbase, *ghinge)):
            row["reason"] = "nonfinite_extra_gradient"
            return row
        gb = tuple(g.detach().double() for g in gbase)
        gh = tuple(g.detach().double() for g in ghinge)
        norm2 = sum(float(g.square().sum()) for g in gb)
        hn2 = sum(float(g.square().sum()) for g in gh)
        dot = sum(float((a * b).sum()) for a, b in zip(gb, gh))
        if not all(math.isfinite(v) for v in (norm2, hn2, dot)):
            row["reason"] = "nonfinite_projection_scalar"
            return row
        row.update(
            base_gradient_l2=math.sqrt(norm2),
            hinge_gradient_l2=math.sqrt(hn2),
            gradient_inner_product=dot,
        )
        if norm2 <= 0:
            row["reason"] = "zero_base_head_gradient"
            return row
        beta = max(0.0, GAMMA - dot / norm2)
        if not math.isfinite(beta):
            row["reason"] = "nonfinite_projection_beta"
            return row
        row["beta"] = beta
        direction = tuple(-h - beta * g for g, h in zip(gb, gh))
        capture.add("direction", step, direction)
        if not all(bool(torch.isfinite(d).all()) for d in direction):
            row["reason"] = "nonfinite_head_direction"
            return row
        with torch.no_grad():
            counts["affine_stage_reached"] += 1
            counts["cached_avoided_hidden_rows"] += len(data[0])
            hidden = cached_hidden.double()
            z = (
                hidden @ net.policy.weight.detach().double().T
                + net.policy.bias.detach().double()
            )
            u = hidden @ direction[0].T + direction[1]
            forward_z = parts[4].detach()
            if not all(
                bool(torch.isfinite(value).all()) for value in (z, u, forward_z)
            ):
                row["reason"] = "nonfinite_forward_or_affine_logits"
                return row
            # The ideal affine path uses the actual frozen float32 hidden
            # features and stored head parameters, with float64 arithmetic.
            rounding = float((z - forward_z.double()).abs().max())
            if not math.isfinite(rounding):
                row["reason"] = "nonfinite_affine_rounding_diagnostic"
                return row
            row["affine_base_logit_rounding_max_abs"] = rounding
            mask = data[1]
            row["baseline_mask_sentinel_inactive"] = _finite_mask_inactive(
                torch, forward_z, mask, gaps["best"]
            )
            if not row["baseline_mask_sentinel_inactive"]:
                row["reason"] = "finite_mask_sentinel_not_inactive"
                return row
        guard = line_guard(
            z.numpy(),
            u.numpy(),
            data[2].detach().double().numpy(),
            mask.numpy(),
            gaps["gap"].double().numpy(),
            gaps["best"].numpy(),
        )
        row.update(guard)
        if not guard["analytic_accepted"]:
            return row
        candidate = copy.deepcopy(net)
        with torch.no_grad():
            for name, delta in zip(HEAD_NAMES, direction):
                candidate_param = dict(candidate.named_parameters())[name]
                candidate_param.copy_(
                    (snapshot[name].double() + guard["step_size"] * delta).float()
                )
        if not all(bool(torch.isfinite(p).all()) for p in candidate.parameters()):
            row["reason"] = "nonfinite_float32_candidate"
            return row
        for name, p in candidate.named_parameters():
            if (
                name not in HEAD_NAMES
                and p.detach().numpy().tobytes() != snapshot[name].numpy().tobytes()
            ):
                row["nonpolicy_bytes_equal"] = False
                row["reason"] = "nonpolicy_candidate_changed"
                return row
        loaded, payload = _roundtrip_candidate(
            api,
            candidate,
            actions,
            Path(artifact_dir) / f"candidate_step_{step:02d}.bin",
            counts,
        )
        row.update(
            candidate_sha256=_digest(payload),
            serialization_bytes_equal=True,
            candidate_bytes_equal_baseline=payload == baseline_bytes,
        )
        row["loaded_nonpolicy_bytes_equal"] = all(
            p.detach().numpy().tobytes() == snapshot[name].numpy().tobytes()
            for name, p in loaded.named_parameters()
            if name not in HEAD_NAMES
        )
        if not row["loaded_nonpolicy_bytes_equal"]:
            row["reason"] = "loaded_nonpolicy_candidate_changed"
            return row
        with torch.no_grad():
            try:
                after = _cached_guard_parts(
                    api, loaded, cached_hidden, cached_value, data, gaps, counts
                )
            except (AssertionError, ArithmeticError) as error:
                row.update(
                    reason="candidate_loss_evaluation_failed",
                    candidate_loss_error=str(error),
                )
                return row
            row["after"] = _loss_values(after)
            row["candidate_mask_sentinel_inactive"] = _finite_mask_inactive(
                torch, after[4].detach(), mask, gaps["best"]
            )
        if any(value is None for value in row["after"].values()):
            row["reason"] = "nonfinite_observed_candidate_loss"
        elif not row["candidate_mask_sentinel_inactive"]:
            row["reason"] = "candidate_finite_mask_sentinel_not_inactive"
        elif row["after"]["mse"] != row["before"]["mse"]:
            row["reason"] = "observed_value_mse_changed"
        elif row["after"]["base"] > row["before"]["base"]:
            row["reason"] = "observed_base_increased"
        elif row["after"]["hinge"] > row["before"]["hinge"]:
            row["reason"] = "observed_hinge_increased"
        else:
            with torch.no_grad():
                for name, p in loaded.named_parameters():
                    named[name].copy_(p)
            if _model_bytes(api, net, actions, counts) != payload:
                raise ValueError("accepted_model_copy_changed_bytes")
            changed = sum(
                int((named[name].detach() != before).sum())
                for name, before in snapshot.items()
            )
            row.update(
                accepted=True,
                reason="accepted_byte_identical"
                if payload == baseline_bytes
                else "accepted",
                effective_changed_parameters=changed,
            )
            counts["manual_corrections_accepted"] += 1
            counts["manual_corrections_effective"] += int(changed > 0)
            counts["manual_corrections_byte_changed"] += int(payload != baseline_bytes)
        return row
    except BaseException as error:
        row.update(
            reason="correction_exception",
            exception_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        if not row["accepted"]:
            with torch.no_grad():
                for name, p in named.items():
                    p.copy_(snapshot[name])
            row["fallback_bytes_equal"] = (
                _model_bytes(api, net, actions, counts) == baseline_bytes
            )
            if not row["fallback_bytes_equal"]:
                raise ValueError("Q fallback did not restore every parameter byte")
        row["cpu_ns"] = time.process_time_ns() - c0


def _cached_autograd_snapshot(api, net, data, gaps, counts):
    """Fresh post-base H/value cache, original head/loss autograd computation.

    Hidden/value alone run under no_grad; the policy and unchanged loss retain
    their graph. No snapshot survives this correction invocation. Native raw-byte
    parity with P is tested separately from this mathematical substitution.
    """
    torch = api.L.torch_runtime()
    with torch.no_grad():
        counts["cached_hidden_rows"] += len(data[0])
        counts["correction_hidden_forward_rows"] += len(data[0])
        hidden = torch.relu(net.hidden(data[0]))
        counts["cached_value_rows"] += len(data[0])
        counts["correction_value_forward_rows"] += len(data[0])
        value = torch.tanh(net.value(hidden)).squeeze(-1)
    counts["cached_policy_rows"] += len(data[0])
    logits = net.policy(hidden)
    parts = api.loss_parts_from_outputs(logits, value, data, gaps, 0.0)
    return hidden, value, parts


def _correction_cached_autograd(
    api, net, data, gaps, capture, step, artifact_dir, counts, ledger
):
    torch = api.L.torch_runtime()
    named = dict(net.named_parameters())
    actions = net.policy.out_features
    snapshot = {name: p.detach().clone() for name, p in named.items()}
    baseline_bytes = _model_bytes(api, net, actions, counts)
    row = {
        "step": step,
        "accepted": False,
        "reason": None,
        "baseline_sha256": _digest(baseline_bytes),
        "candidate_sha256": None,
        "before": None,
        "after": None,
        "gamma": GAMMA,
        "sigma": 0.5,
        "beta": None,
        "base_gradient_l2": None,
        "hinge_gradient_l2": None,
        "gradient_inner_product": None,
        "nonpolicy_bytes_equal": True,
        "serialization_bytes_equal": False,
        "effective_changed_parameters": 0,
        "candidate_bytes_equal_baseline": None,
        "baseline_mask_sentinel_inactive": None,
        "candidate_mask_sentinel_inactive": None,
        "affine_base_logit_rounding_max_abs": None,
        "fallback_bytes_equal": None,
    }
    # Append before any fallible gradient/serialization work so failures retain
    # the actual attempted step's audit prefix as well as its tensors.
    ledger.append(row)
    counts["correction_attempts"] += 1
    c0 = time.process_time_ns()
    try:
        cached_hidden, cached_value, parts = _cached_autograd_snapshot(
            api, net, data, gaps, counts
        )
        row["head_gradient_provider"] = "cached_autograd_before_update"
        row["hidden_snapshot_sha256"] = _digest(
            cached_hidden.detach().numpy().tobytes()
        )
        row["loaded_nonpolicy_bytes_equal"] = None
        row["before"] = _loss_values(parts)
        if any(value is None for value in row["before"].values()):
            row["reason"] = "nonfinite_observed_baseline_loss"
            return row
        heads = tuple(named[name] for name in HEAD_NAMES)
        counts["extra_head_gradient_calls"] += 1
        gbase = torch.autograd.grad(parts[0], heads, retain_graph=True)
        capture.add("base", step, gbase)
        counts["extra_head_gradient_calls"] += 1
        ghinge = torch.autograd.grad(parts[3], heads)
        capture.add("hinge", step, ghinge)
        if not all(bool(torch.isfinite(g).all()) for g in (*gbase, *ghinge)):
            row["reason"] = "nonfinite_extra_gradient"
            return row
        gb = tuple(g.detach().double() for g in gbase)
        gh = tuple(g.detach().double() for g in ghinge)
        norm2 = sum(float(g.square().sum()) for g in gb)
        hn2 = sum(float(g.square().sum()) for g in gh)
        dot = sum(float((a * b).sum()) for a, b in zip(gb, gh))
        if not all(math.isfinite(v) for v in (norm2, hn2, dot)):
            row["reason"] = "nonfinite_projection_scalar"
            return row
        row.update(
            base_gradient_l2=math.sqrt(norm2),
            hinge_gradient_l2=math.sqrt(hn2),
            gradient_inner_product=dot,
        )
        if norm2 <= 0:
            row["reason"] = "zero_base_head_gradient"
            return row
        beta = max(0.0, GAMMA - dot / norm2)
        if not math.isfinite(beta):
            row["reason"] = "nonfinite_projection_beta"
            return row
        row["beta"] = beta
        direction = tuple(-h - beta * g for g, h in zip(gb, gh))
        capture.add("direction", step, direction)
        if not all(bool(torch.isfinite(d).all()) for d in direction):
            row["reason"] = "nonfinite_head_direction"
            return row
        with torch.no_grad():
            counts["affine_stage_reached"] += 1
            counts["cached_avoided_hidden_rows"] += len(data[0])
            hidden = cached_hidden.double()
            z = (
                hidden @ net.policy.weight.detach().double().T
                + net.policy.bias.detach().double()
            )
            u = hidden @ direction[0].T + direction[1]
            forward_z = parts[4].detach()
            if not all(
                bool(torch.isfinite(value).all()) for value in (z, u, forward_z)
            ):
                row["reason"] = "nonfinite_forward_or_affine_logits"
                return row
            # The ideal affine path uses the actual frozen float32 hidden
            # features and stored head parameters, with float64 arithmetic.
            rounding = float((z - forward_z.double()).abs().max())
            if not math.isfinite(rounding):
                row["reason"] = "nonfinite_affine_rounding_diagnostic"
                return row
            row["affine_base_logit_rounding_max_abs"] = rounding
            mask = data[1]
            row["baseline_mask_sentinel_inactive"] = _finite_mask_inactive(
                torch, forward_z, mask, gaps["best"]
            )
            if not row["baseline_mask_sentinel_inactive"]:
                row["reason"] = "finite_mask_sentinel_not_inactive"
                return row
        guard = line_guard(
            z.numpy(),
            u.numpy(),
            data[2].detach().double().numpy(),
            mask.numpy(),
            gaps["gap"].double().numpy(),
            gaps["best"].numpy(),
        )
        row.update(guard)
        if not guard["analytic_accepted"]:
            return row
        candidate = copy.deepcopy(net)
        with torch.no_grad():
            for name, delta in zip(HEAD_NAMES, direction):
                candidate_param = dict(candidate.named_parameters())[name]
                candidate_param.copy_(
                    (snapshot[name].double() + guard["step_size"] * delta).float()
                )
        if not all(bool(torch.isfinite(p).all()) for p in candidate.parameters()):
            row["reason"] = "nonfinite_float32_candidate"
            return row
        for name, p in candidate.named_parameters():
            if (
                name not in HEAD_NAMES
                and p.detach().numpy().tobytes() != snapshot[name].numpy().tobytes()
            ):
                row["nonpolicy_bytes_equal"] = False
                row["reason"] = "nonpolicy_candidate_changed"
                return row
        loaded, payload = _roundtrip_candidate(
            api,
            candidate,
            actions,
            Path(artifact_dir) / f"candidate_step_{step:02d}.bin",
            counts,
        )
        row.update(
            candidate_sha256=_digest(payload),
            serialization_bytes_equal=True,
            candidate_bytes_equal_baseline=payload == baseline_bytes,
        )
        row["loaded_nonpolicy_bytes_equal"] = all(
            p.detach().numpy().tobytes() == snapshot[name].numpy().tobytes()
            for name, p in loaded.named_parameters()
            if name not in HEAD_NAMES
        )
        if not row["loaded_nonpolicy_bytes_equal"]:
            row["reason"] = "loaded_nonpolicy_candidate_changed"
            return row
        with torch.no_grad():
            try:
                after = _cached_guard_parts(
                    api, loaded, cached_hidden, cached_value, data, gaps, counts
                )
            except (AssertionError, ArithmeticError) as error:
                row.update(
                    reason="candidate_loss_evaluation_failed",
                    candidate_loss_error=str(error),
                )
                return row
            row["after"] = _loss_values(after)
            row["candidate_mask_sentinel_inactive"] = _finite_mask_inactive(
                torch, after[4].detach(), mask, gaps["best"]
            )
        if any(value is None for value in row["after"].values()):
            row["reason"] = "nonfinite_observed_candidate_loss"
        elif not row["candidate_mask_sentinel_inactive"]:
            row["reason"] = "candidate_finite_mask_sentinel_not_inactive"
        elif row["after"]["mse"] != row["before"]["mse"]:
            row["reason"] = "observed_value_mse_changed"
        elif row["after"]["base"] > row["before"]["base"]:
            row["reason"] = "observed_base_increased"
        elif row["after"]["hinge"] > row["before"]["hinge"]:
            row["reason"] = "observed_hinge_increased"
        else:
            with torch.no_grad():
                for name, p in loaded.named_parameters():
                    named[name].copy_(p)
            if _model_bytes(api, net, actions, counts) != payload:
                raise ValueError("accepted_model_copy_changed_bytes")
            changed = sum(
                int((named[name].detach() != before).sum())
                for name, before in snapshot.items()
            )
            row.update(
                accepted=True,
                reason="accepted_byte_identical"
                if payload == baseline_bytes
                else "accepted",
                effective_changed_parameters=changed,
            )
            counts["manual_corrections_accepted"] += 1
            counts["manual_corrections_effective"] += int(changed > 0)
            counts["manual_corrections_byte_changed"] += int(payload != baseline_bytes)
        return row
    except BaseException as error:
        row.update(
            reason="correction_exception",
            exception_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        if not row["accepted"]:
            with torch.no_grad():
                for name, p in named.items():
                    p.copy_(snapshot[name])
            row["fallback_bytes_equal"] = (
                _model_bytes(api, net, actions, counts) == baseline_bytes
            )
            if not row["fallback_bytes_equal"]:
                raise ValueError("PC fallback did not restore every parameter byte")
        row["cpu_ns"] = time.process_time_ns() - c0


def _validate_inputs(api, net, data, gaps):
    torch = api.L.torch_runtime()
    named = list(net.named_parameters())
    if tuple(name for name, _ in named) != PARAMETER_NAMES:
        raise ValueError("unexpected SmallNet parameter names/order")
    actions = net.policy.out_features
    shapes = ((32, 256), (32,), (actions, 32), (actions,), (1, 32), (1,))
    for (_, param), shape in zip(named, shapes):
        if (
            tuple(param.shape) != shape
            or param.dtype != torch.float32
            or param.device.type != "cpu"
        ):
            raise ValueError("unexpected SmallNet parameter contract")
        if not bool(torch.isfinite(param).all()):
            raise ValueError("nonfinite initial parameters")
    x, mask, policy, value = data
    n = len(x)
    if (
        n <= 0
        or x.shape != (n, 256)
        or mask.shape != (n, actions)
        or policy.shape != mask.shape
        or value.shape != (n,)
    ):
        raise ValueError("invalid training tensor shapes")
    tensors = {
        "x": x,
        "mask": mask,
        "policy": policy,
        "value": value,
        "gap": gaps["gap"],
        "best": gaps["best"],
        "gap_mask": gaps["mask"],
        "floor": gaps["floor"],
    }
    for name, tensor in tensors.items():
        expected = torch.bool if name in ("mask", "best", "gap_mask") else torch.float32
        if (
            tensor.device.type != "cpu"
            or tensor.dtype != expected
            or not bool(torch.isfinite(tensor).all())
        ):
            raise ValueError("invalid training tensor dtype/finite contract: " + name)
    if not torch.equal(mask, gaps["mask"]) or not bool(mask.any(1).all()):
        raise ValueError("mismatched or empty legal mask")
    if gaps["best"].shape != mask.shape or gaps["gap"].shape != mask.shape:
        raise ValueError("invalid reference gap shape")
    if not bool(gaps["best"].any(1).all()) or bool((gaps["best"] & ~mask).any()):
        raise ValueError("invalid reference best support")
    if bool((policy < 0).any()) or bool((policy[~mask] != 0).any()):
        raise ValueError("invalid target support or sign")
    masses = policy.double().sum(1)
    normalization = {
        "minimum_mass": float(masses.min()),
        "maximum_mass": float(masses.max()),
        "max_absolute_error": float((masses - 1).abs().max()),
        "mean_absolute_error": float((masses - 1).abs().mean()),
        "guard_target_renormalization": False,
    }
    identities = {
        name: _array_spec(tensor.detach().numpy()) for name, tensor in tensors.items()
    }
    identities["reference_proxies_sha256"] = _digest(_canonical(gaps["proxies"]))
    return actions, identities, normalization


def actual_fit(net, data, gaps, mode, artifact_dir, *, api=None):
    """Execute one prospectively fixed fit and save its original tensors."""
    api = importlib.import_module("research157") if api is None else api
    torch = api.L.torch_runtime()
    if mode not in ("F", "M", "G", "T", "B", "D", "P", "PC", "Q"):
        raise ValueError("unknown fit mode")
    directory = Path(artifact_dir).resolve()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError("existing fit artifacts retained: " + str(directory))
    directory.mkdir(parents=True, exist_ok=True)
    c0, w0 = time.process_time_ns(), time.perf_counter_ns()
    counts = Counter()
    sources = {
        "fit_module": _source_identity(__file__),
        "research_api": _source_identity(api.__file__),
        "model_helper": _source_identity(api.L.__file__),
    }
    capture = GradientCapture(net, mode)
    steps, curve, ledger = [], [], []
    metadata = {
        "mode": mode,
        "provenance": "original_execution_before_update",
        "gradient_point": "after actual backward, before ordinary SGD update",
        "extra_gradient_point": "current arm theta_B after ordinary base SGD",
        "head_gradient_provider": "algebraic_before_update"
        if mode == "Q"
        else "cached_autograd_before_update"
        if mode == "PC"
        else "autograd_before_update"
        if mode == "P"
        else "none",
        "source_identities": sources,
        "parent_fit156_sha256": PARENT_FIT156_SHA256,
        "optimizer": "torch.optim.SGD",
        "lr": LR,
        "planned_updates": STEPS,
        "gap_lambda": 0.25 if mode == "D" else 0.0,
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
    }
    archive = None
    actions = net.policy.out_features
    try:
        actions, inputs, normalization = _validate_inputs(api, net, data, gaps)
        initial = {name: p.detach().clone() for name, p in net.named_parameters()}
        metadata.update(
            input_tensors=inputs,
            target_normalization=normalization,
            initial_model_sha256=_digest(_model_bytes(api, net, actions, counts)),
        )
        optimizer = torch.optim.SGD(net.parameters(), lr=LR)
        counts["monitoring_forward_rows"] += len(data[0])
        curve.append({"step": 0, **api.measure(net, data, gaps)})
        for step in range(1, STEPS + 1):
            start = time.process_time_ns()
            optimizer.zero_grad(set_to_none=True)
            counts["training_update_forward_rows"] += len(data[0])
            loss = api.loss_parts(net, data, gaps, metadata["gap_lambda"])[0]
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite ordinary objective")
            counts["primary_backward_calls"] += 1
            loss.backward()
            gradients = tuple(p.grad for p in net.parameters())
            if any(g is None for g in gradients):
                raise ValueError("ordinary backward omitted a parameter gradient")
            capture.add("primary", step, gradients)
            if not all(bool(torch.isfinite(g).all()) for g in gradients):
                raise ValueError("nonfinite ordinary gradient")
            norm = math.sqrt(
                sum(float(g.detach().double().square().sum()) for g in gradients)
            )
            row = {
                "step": step,
                "objective": float(loss.detach()),
                "gradient_l2": norm,
                "backward_passes": 1,
                "optimizer_updates": 0,
                "extra_head_gradient_calls": 0,
                "manual_correction_accepted": False,
            }
            steps.append(row)
            optimizer.step()
            counts["primary_optimizer_updates"] += 1
            row["optimizer_updates"] = 1
            if not all(bool(torch.isfinite(p).all()) for p in net.parameters()):
                raise ValueError("nonfinite ordinary SGD parameter")
            if mode in ("P", "PC", "Q"):
                extra_before = counts["extra_head_gradient_calls"]
                correct = (
                    _correction_cached
                    if mode == "Q"
                    else _correction_cached_autograd
                    if mode == "PC"
                    else _correction
                )
                attempt = correct(
                    api, net, data, gaps, capture, step, directory, counts, ledger
                )
                row["extra_head_gradient_calls"] = (
                    counts["extra_head_gradient_calls"] - extra_before
                )
                row["manual_correction_accepted"] = attempt["accepted"]
            row["cpu_ns"] = time.process_time_ns() - start
            if step % 8 == 0:
                counts["monitoring_forward_rows"] += len(data[0])
                curve.append({"step": step, **api.measure(net, data, gaps)})
        for identity in sources.values():
            if _source_identity(identity["path"]) != identity:
                raise ValueError("fit source changed during original execution")
        final_bytes = _model_bytes(api, net, actions, counts)
        metadata.update(
            status="completed",
            final_model_sha256=_digest(final_bytes),
            counts=dict(counts),
            ordinary_updates=counts["primary_optimizer_updates"],
        )
        _save_json(
            directory / "acceptance.json",
            {
                "schema": "origin157_P_acceptance/v1",
                "mode": mode,
                "comparator": "current_arm_post_base_SGD_theta_B",
                "heldout_used": False,
                "attempts": ledger,
            },
        )
        archive = _write_archive(directory / "gradients.npz", capture, metadata)
        delta = [
            (p.detach() - initial[name]).double() for name, p in net.named_parameters()
        ]
        result = {
            "status": "completed",
            "updates": STEPS,
            "lr": LR,
            "optimizer": "torch.optim.SGD",
            "gap_lambda": metadata["gap_lambda"],
            "curve": curve,
            "step_receipts": steps,
            "changed_parameters": sum(int((d != 0).sum()) for d in delta),
            "parameter_delta_l2": math.sqrt(
                sum(float(d.square().sum()) for d in delta)
            ),
            # Legacy field is explicitly the primary call count.
            "backward_passes": counts["primary_backward_calls"],
            "backward_passes_scope": "ordinary_full_network_primary_calls",
            "optimizer_updates": counts["primary_optimizer_updates"],
            "primary_optimizer_updates": counts["primary_optimizer_updates"],
            "extra_head_gradient_calls": counts["extra_head_gradient_calls"],
            "algebraic_head_pulls": counts["algebraic_head_pulls"],
            "head_gradient_provider": metadata["head_gradient_provider"],
            "total_autograd_backward_calls": counts["primary_backward_calls"]
            + counts["extra_head_gradient_calls"],
            "manual_corrections_accepted": counts["manual_corrections_accepted"],
            "manual_corrections_effective": counts["manual_corrections_effective"],
            "manual_corrections_byte_changed": counts[
                "manual_corrections_byte_changed"
            ],
            "training_update_forward_rows": counts["training_update_forward_rows"],
            "execution_counts": dict(counts),
            "target_normalization": normalization,
            "gradient_archive": archive,
            "source_identities": sources,
            "initial_model_sha256": metadata["initial_model_sha256"],
            "final_model_sha256": metadata["final_model_sha256"],
            "acceptance_ledger": {
                "path": str(directory / "acceptance.json"),
                "sha256": _digest((directory / "acceptance.json").read_bytes()),
            },
            "acceptance_summary": {
                "attempts": len(ledger),
                "accepted": sum(int(r["accepted"]) for r in ledger),
                "rejected": sum(int(not r["accepted"]) for r in ledger),
                "reasons": dict(Counter(r["reason"] for r in ledger)),
            },
            "cpu_ns_before_receipt": time.process_time_ns() - c0,
            "wall_ns_before_receipt": time.perf_counter_ns() - w0,
        }
        _save_json(directory / "receipt.json", result)
        # Include archive compression/readback and the local receipt write.
        result.update(
            train_cpu_ns=time.process_time_ns() - c0,
            train_wall_ns=time.perf_counter_ns() - w0,
        )
        return result
    except BaseException as error:
        failure = {
            "status": "failed",
            "mode": mode,
            "exception_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "counts": dict(counts),
            "stream_steps": capture.steps,
            "step_receipts": steps,
            "curve": curve,
            "acceptance_prefix": ledger,
            "source_identities": sources,
            "completed_archive": archive,
            "train_cpu_ns_before_failure_save": time.process_time_ns() - c0,
        }
        try:
            payload = _model_bytes(api, net, actions, counts)
            failure["current_model_sha256"] = _digest(payload)
            with (directory / "failure_model.bin").open("xb") as stream:
                stream.write(payload)
            metadata.update(
                status="failed", failure_type=type(error).__name__, counts=dict(counts)
            )
            failure["failure_archive"] = _write_archive(
                directory / "failure_gradients.npz", capture, metadata
            )
        except BaseException as artifact_error:
            failure["artifact_error"] = {
                "type": type(artifact_error).__name__,
                "message": str(artifact_error),
            }
        try:
            _save_json(directory / "failure.json", failure)
        except BaseException as save_error:
            error.add_note("Failure receipt could not be saved: " + str(save_error))
        raise
