"""Origin158 ordinary full-network SGD with original pre-update gradients."""

from __future__ import annotations

import hashlib
import math
import os
import time
import traceback
from pathlib import Path

for _thread_environment in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_environment] = "1"
import numpy as np

from engine_io158 import canonical, identity, sha, write

STEPS = 48
LR = 0.08
NAMES = (
    "hidden.weight",
    "hidden.bias",
    "policy.weight",
    "policy.bias",
    "value.weight",
    "value.bias",
)


def array_identity(array):
    array = np.ascontiguousarray(array)
    return dict(
        shape=list(array.shape),
        dtype=array.dtype.str,
        bytes=array.nbytes,
        sha256=hashlib.sha256(array.tobytes()).hexdigest(),
    )


def save_arrays(path, arrays, metadata):
    path = Path(path)
    if path.exists():
        raise FileExistsError("immutable original array archive exists: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        metadata, arrays={key: array_identity(value) for key, value in arrays.items()}
    )
    encoded = np.frombuffer(canonical(manifest), dtype=np.uint8)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("xb") as stream:
        np.savez_compressed(stream, **arrays, manifest_utf8=encoded)
        stream.flush()
        os.fsync(stream.fileno())
    verify_arrays(temporary, manifest)
    os.replace(temporary, path)
    return dict(
        **identity(path),
        raw_array_bytes=sum(v.nbytes for v in arrays.values()),
        verified_readback=True,
        manifest=manifest,
    )


def verify_arrays(path, expected=None):
    import json

    with np.load(path, allow_pickle=False) as archive:
        encoded = archive["manifest_utf8"]
        if encoded.dtype != np.uint8 or encoded.ndim != 1:
            raise ValueError("invalid array archive manifest")
        manifest = json.loads(encoded.tobytes())
        if expected is not None and manifest != expected:
            raise ValueError("array archive metadata changed")
        if set(archive.files) != set(manifest["arrays"]) | {"manifest_utf8"}:
            raise ValueError("array archive key mismatch")
        for name, spec in manifest["arrays"].items():
            value = archive[name]
            if value.dtype.hasobject or array_identity(value) != spec:
                raise ValueError("array archive original bytes mismatch: " + name)
    return manifest


def actual_fit(net, data, gaps, label, directory, *, api):
    if label not in ("F", "M", "J"):
        raise ValueError("unregistered origin158 full-network fit")
    torch = api.L.torch_runtime()
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("prior fit prefix retained: " + str(directory))
    directory.mkdir(parents=True, exist_ok=True)
    named = tuple(net.named_parameters())
    if tuple(name for name, _ in named) != NAMES:
        raise ValueError("unexpected original parameter order")
    x, mask, policy, value = data
    actions = net.policy.out_features
    if (
        len(x) != 32
        or x.shape != (32, 256)
        or mask.shape != (32, actions)
        or policy.shape != mask.shape
    ):
        raise ValueError("full-network training tensor shape changed")
    if (
        mask.dtype != torch.bool
        or not torch.equal(mask, gaps["mask"])
        or not bool(mask.any(1).all())
    ):
        raise ValueError("full-network legal mask changed")
    if any(p.dtype != torch.float32 or p.device.type != "cpu" for _, p in named):
        raise ValueError("full-network dtype/device changed")
    if any(
        t.dtype != torch.float32 or not bool(torch.isfinite(t).all())
        for t in (x, policy, value)
    ):
        raise ValueError("nonfinite or wrong-dtype training target")
    if (
        bool((policy < 0).any())
        or bool((policy[~mask] != 0).any())
        or bool((value.abs() > 1.00001).any())
    ):
        raise ValueError("training target support/value violated")
    mass = policy.double().sum(1)
    if not bool((mass - 1).abs().le(2e-5).all()):
        raise ValueError("stored mixed target mass violated")
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    initial = {name: p.detach().clone() for name, p in named}
    initial_bytes = api.L.bytes_net(net, actions)
    gradients = {name: [] for name in NAMES}
    rows, curve = [], []
    sources = {
        "fit": identity(__file__),
        "api": identity(api.__file__),
        "model_helper": identity(api.L.__file__),
    }
    metadata = dict(
        schema="origin158_original_gradients/v1",
        label=label,
        parameter_order=list(NAMES),
        initial_model_sha256=hashlib.sha256(initial_bytes).hexdigest(),
        optimizer="torch.optim.SGD",
        lr=LR,
        planned_updates=STEPS,
        loss="mean(CE_actual_stored_policy + MSE_actual_stored_value)",
        gradient_point="actual backward, before ordinary SGD update",
        source_identities=sources,
        torch_version=torch.__version__,
        input_tensors={
            name: array_identity(t.detach().numpy())
            for name, t in zip(("x", "mask", "policy", "value"), data)
        },
        threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
    )
    archive = None
    try:
        optimizer = torch.optim.SGD(net.parameters(), lr=LR)
        curve.append(dict(step=0, **api.measure(net, data, gaps)))
        for step in range(1, STEPS + 1):
            begin = time.process_time_ns()
            optimizer.zero_grad(set_to_none=True)
            loss = api.loss_parts(net, data, gaps, 0.0)[0]
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite actual objective")
            loss.backward()
            norm2 = 0.0
            for name, parameter in named:
                gradient = parameter.grad
                if gradient is None or not bool(torch.isfinite(gradient).all()):
                    raise ValueError("missing/nonfinite actual gradient: " + name)
                gradients[name].append(
                    np.array(gradient.detach().numpy(), copy=True, order="C")
                )
                norm2 += float(gradient.detach().double().square().sum())
            row = dict(
                step=step,
                objective=float(loss.detach()),
                gradient_l2=math.sqrt(norm2),
                backward_passes=1,
                optimizer_updates=0,
            )
            rows.append(row)
            optimizer.step()
            row["optimizer_updates"] = 1
            if not all(bool(torch.isfinite(p).all()) for _, p in named):
                raise ValueError("nonfinite updated parameter")
            row["cpu_ns"] = time.process_time_ns() - begin
            if step % 8 == 0:
                curve.append(dict(step=step, **api.measure(net, data, gaps)))
        for source in sources.values():
            if sha(source["path"]) != source["sha256"]:
                raise ValueError("producer changed during actual training")
        final_bytes = api.L.bytes_net(net, actions)
        metadata.update(
            status="completed",
            completed_updates=STEPS,
            final_model_sha256=hashlib.sha256(final_bytes).hexdigest(),
        )
        arrays = {
            "primary." + name: np.stack(values) for name, values in gradients.items()
        }
        arrays["steps"] = np.arange(1, STEPS + 1, dtype="<i8")
        archive = save_arrays(directory / "gradients.npz", arrays, metadata)
        changes = [(p.detach() - initial[name]).double() for name, p in named]
        result = dict(
            status="completed",
            label=label,
            updates=STEPS,
            optimizer="torch.optim.SGD",
            lr=LR,
            selection="fixed_final48",
            curve=curve,
            step_receipts=rows,
            changed_parameters=sum(int((v != 0).sum()) for v in changes),
            parameter_delta_l2=math.sqrt(sum(float(v.square().sum()) for v in changes)),
            backward_passes=STEPS,
            optimizer_updates=STEPS,
            primary_optimizer_updates=STEPS,
            extra_head_gradient_calls=0,
            training_update_forward_rows=STEPS * len(x),
            gradient_archive={k: v for k, v in archive.items() if k != "manifest"},
            source_identities=sources,
            initial_model_sha256=metadata["initial_model_sha256"],
            final_model_sha256=metadata["final_model_sha256"],
            stored_target_mass=dict(
                minimum=float(mass.min()),
                maximum=float(mass.max()),
                max_absolute_error=float((mass - 1).abs().max()),
            ),
            fit_only_cpu_ns_before_receipt=time.process_time_ns() - cpu0,
            fit_only_wall_ns_before_receipt=time.perf_counter_ns() - wall0,
        )
        write(directory / "receipt.json", result, immutable=True)
        result.update(
            train_cpu_ns=time.process_time_ns() - cpu0,
            train_wall_ns=time.perf_counter_ns() - wall0,
            cost_scope="fit only including original gradient compression/readback; acquisition/selector/export/inference separate",
        )
        return result
    except BaseException as error:
        arrays = {
            "primary." + name: np.stack(values)
            if values
            else np.empty((0,) + tuple(initial[name].shape), dtype="<f4")
            for name, values in gradients.items()
        }
        failure_archive = None
        if archive is None:
            failure_archive = save_arrays(
                directory / "failure_gradients.npz",
                arrays,
                dict(metadata, status="failed", error=repr(error)),
            )
        (directory / "failure_model.bin").write_bytes(api.L.bytes_net(net, actions))
        write(
            directory / "failure.json",
            dict(
                status="failed",
                error=repr(error),
                traceback=traceback.format_exc(),
                steps=rows,
                curve=curve,
                source_identities=sources,
                gradient_archive=failure_archive,
                fit_only_cpu_ns=time.process_time_ns() - cpu0,
            ),
            immutable=True,
        )
        raise
