#!/usr/bin/env python3
"""Recover gradient artifacts by exact, separately priced replay of frozen154 fits.

Original gradients were not saved contemporaneously. These are reconstructed
tensors with exact per-step loss/norm and final model-byte checks, never new
independent fits or additional performance evidence. Primary inputs are read-only.
"""

from pathlib import Path
import argparse, hashlib, json, math, os, platform, struct, sys, time, traceback, zipfile

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin154_cpu_memory_run_20261205"
OUT = RUN / "gradient_replay154"
EXPECTED_PLAN_SHA = "4fb60f8a5ca5298233ba8d9627fb818c9f6c9470c9a5e7735673eedaf133ab44"
PARAMETER_NAMES = (
    "hidden.weight",
    "hidden.bias",
    "policy.weight",
    "policy.bias",
    "value.weight",
    "value.bias",
)


class ReplayMismatch(RuntimeError):
    pass


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".partial")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, p)


def exact_scalar(actual, expected, label):
    if (
        not math.isfinite(actual)
        or not math.isfinite(expected)
        or struct.pack("<d", actual) != struct.pack("<d", expected)
    ):
        raise ReplayMismatch(
            f"{label}: actual={actual!r}, expected={expected!r}; exact scalar equality required"
        )


def write_archive(path, arrays, metadata):
    """Lossless named float32 arrays; deterministic ZIP headers and no pickle."""
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    meta = dict(metadata)
    meta["parameters"] = [
        {
            "name": name,
            "array_key": name,
            "dtype": array.dtype.str,
            "array_shape": list(array.shape),
            "parameter_shape": list(array.shape[1:]),
            "step_axis": 0,
            "array_order": "C",
            "raw_bytes": array.nbytes,
            "raw_sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
        }
        for name, array in arrays.items()
    ]
    payload = {
        **arrays,
        "__metadata_json__": np.frombuffer(
            json.dumps(
                meta, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode(),
            dtype=np.uint8,
        ),
    }
    try:
        with zipfile.ZipFile(
            tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True
        ) as archive:
            for name, array in payload.items():
                info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                with archive.open(info, "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, array, allow_pickle=False)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            os.replace(tmp, path.with_name(path.name + ".failed_incomplete"))
        raise
    validate_archive(path, meta)
    return {
        "path": str(path),
        "sha256": sha(path),
        "bytes": path.stat().st_size,
        "raw_gradient_bytes": sum(a.nbytes for a in arrays.values()),
        "metadata": meta,
    }


def validate_archive(path, expected_metadata=None):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["__metadata_json__"].tobytes().decode())
        if expected_metadata is not None:
            assert metadata == expected_metadata, "archive metadata changed"
        assert set(archive.files) == {
            "__metadata_json__",
            *(p["array_key"] for p in metadata["parameters"]),
        }
        for p in metadata["parameters"]:
            array = archive[p["array_key"]]
            assert array.dtype.str == p["dtype"] == "<f4"
            assert list(array.shape) == p["array_shape"]
            assert (
                array.flags.c_contiguous
                and array.shape[0] == metadata["captured_steps"]
            )
            assert (
                hashlib.sha256(array.tobytes(order="C")).hexdigest() == p["raw_sha256"]
            )
    return metadata


def study():
    """Read frozen source identity without starting Torch, search, or fitting."""
    plan_path = D / "PLAN154.json"
    plan = read(plan_path)
    assert sha(plan_path) == EXPECTED_PLAN_SHA, "primary plan changed"
    assert sha(D / "research154.py") == plan["driver_sha256"], "primary driver changed"
    helper = (
        ROOT / "docs/research/quartz_origin152_adaptive_memory_20261204/learning152.py"
    )
    assert sha(helper) == plan["helper_sha256"], "helper changed"
    assert len(plan["lanes"]) == 23 and plan["seeds"] == [1545101, 1545103]
    assert plan["student_labels"] == ["F", "M", "G", "D"]
    assert plan["training"]["fits"] == 184 and plan["training"]["updates"] == 48
    return plan


def paths(lane, seed, label):
    base = RUN / "learning154/models" / lane / str(seed)
    return {
        "initial_model": base / "init.bin",
        "final_model": base / (label + ".bin"),
        "original_fit": base / (label + ".fit.json"),
        "teachers": RUN / "learning154/teachers" / (lane + ".json"),
    }


def estimate():
    plan = study()
    rows = []
    for lane in plan["lanes"]:
        for seed in plan["seeds"]:
            for label in plan["student_labels"]:
                p = paths(lane, seed, label)
                fit = read(p["original_fit"])
                assert (
                    fit["lane"],
                    fit["seed"],
                    fit["arm"],
                    fit["updates"],
                    fit["status"],
                ) == (lane, seed, label, 48, "completed")
                assert fit["plan_sha256"] == EXPECTED_PLAN_SHA
                rows.append(
                    {
                        "lane": lane,
                        "seed": seed,
                        "label": label,
                        "model_payload_bytes": p["final_model"].stat().st_size - 20,
                        "raw_gradient_bytes": (p["final_model"].stat().st_size - 20)
                        * 48,
                    }
                )
    result = {
        "schema": "origin154_gradient_replay_estimate/v1",
        "fits": len(rows),
        "raw_gradient_bytes": sum(r["raw_gradient_bytes"] for r in rows),
        "max_per_fit_raw_gradient_bytes": max(r["raw_gradient_bytes"] for r in rows),
        "compression_ratio": "unmeasured; budget raw bytes plus archive/metadata overhead",
        "stored_dtype": "float32 little endian",
        "steps_per_fit": 48,
        "parameters_per_fit": 6,
        "rows": rows,
        "no_training_executed": True,
        "plan_sha256": EXPECTED_PLAN_SHA,
        "script_sha256": sha(__file__),
    }
    return result


def input_manifest(plan):
    items = {
        "plan": D / "PLAN154.json",
        "primary_driver": D / "research154.py",
        "common": D / "common154.py",
        "helper": ROOT
        / "docs/research/quartz_origin152_adaptive_memory_20261204/learning152.py",
        "panel": RUN / "learning154/PANEL154.json",
        "scoring": D / "NUMERICS154.md",
    }
    result = {k: {"path": str(p), "sha256": sha(p)} for k, p in items.items()}
    assert result["panel"]["sha256"] == plan["panel_sha256"]
    assert result["scoring"]["sha256"] == plan["scoring_sha256"]
    return result


def replay_fit(R, lane, seed, label, data, gaps, teacher_sha, common):
    import numpy as np

    torch = R.L.torch_runtime()
    source = paths(lane, seed, label)
    fit = read(source["original_fit"])
    target = OUT / lane / str(seed) / label
    receipt = target / "receipt.json"
    initial_sha = sha(source["initial_model"])
    final_sha = sha(source["final_model"])
    fit_sha = sha(source["original_fit"])
    inputs = {
        "initial_model_sha256": initial_sha,
        "final_model_sha256": final_sha,
        "original_fit_sha256": fit_sha,
        "teacher_sha256": teacher_sha,
        **common,
    }
    assert fit["initial_sha256"] == initial_sha and fit["final_sha256"] == final_sha
    assert (
        fit["teacher_sha256"] == teacher_sha and fit["plan_sha256"] == EXPECTED_PLAN_SHA
    )
    assert (
        fit["optimizer"] == "torch.optim.SGD"
        and fit["lr"] == 0.08
        and fit["updates"] == 48
    )
    assert (
        fit["threads"] == torch.get_num_threads() == 1
        and fit["torch_version"] == torch.__version__
    )
    lam = 0.25 if label == "D" else 0.0
    assert fit["gap_lambda"] == lam
    assert len(fit["step_receipts"]) == 48 and [
        s["step"] for s in fit["step_receipts"]
    ] == list(range(1, 49))
    if receipt.exists():
        old = read(receipt)
        assert old["status"] == "completed", (
            "failed replay retained; inspect before starting a new attempt"
        )
        assert old["inputs"] == inputs and old["script_sha256"] == sha(__file__)
        assert sha(old["archive"]["path"]) == old["archive"]["sha256"]
        validate_archive(old["archive"]["path"], old["archive"]["metadata"])
        return old, True
    assert not target.exists(), (
        "incomplete replay directory retained; explicit inspection required"
    )
    target.mkdir(parents=True)
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    captured = 0
    updates = 0
    steps = []
    curve = []
    archive = None
    net = None
    arrays = {}
    metadata = {
        "schema": "origin154_named_gradients/v1",
        "lane": lane,
        "seed": seed,
        "label": label,
        "steps": list(range(1, 49)),
        "captured_steps": 48,
        "gradient_point": "after backward, before SGD update",
        "parameter_order": list(PARAMETER_NAMES),
        "input_order": "frozen panel train-root order",
        "optimizer": "torch.optim.SGD",
        "lr": 0.08,
        "gap_lambda": lam,
        "inputs": inputs,
        "script_sha256": sha(__file__),
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "provenance": "deterministic reconstruction; gradients were not contemporaneously saved",
        "independent_fit_credit": False,
        "performance_credit": False,
    }
    result = {
        "schema": "origin154_gradient_replay_fit/v1",
        "lane": lane,
        "seed": seed,
        "label": label,
        "status": "running",
        "inputs": inputs,
        "script_sha256": sha(__file__),
        "source_paths": {k: str(v) for k, v in source.items()},
        "reconstruction_only": True,
        "new_primary_fits": 0,
        "new_independent_evidence": False,
    }
    try:
        torch.manual_seed(seed)
        actions = R.L.model_identity(source["initial_model"])["n_actions"]
        net = R.L.load_net(source["initial_model"], actions)
        assert R.L.bytes_net(net, actions) == source["initial_model"].read_bytes()
        named = list(net.named_parameters())
        assert tuple(n for n, _ in named) == PARAMETER_NAMES
        assert [id(p) for _, p in named] == [id(p) for p in R.L.weights(net)]
        assert all(
            p.device.type == "cpu" and p.dtype == torch.float32 for _, p in named
        )
        arrays = {n: np.empty((48,) + tuple(p.shape), dtype="<f4") for n, p in named}
        optimizer = torch.optim.SGD(net.parameters(), lr=0.08)
        curve.append({"step": 0, **R.measure(net, data, gaps)})
        for index, old in enumerate(fit["step_receipts"]):
            optimizer.zero_grad(set_to_none=True)
            loss, _, _, _, _ = R.loss_parts(net, data, gaps, lam)
            loss.backward()
            assert all(
                p.grad is not None and bool(torch.isfinite(p.grad).all())
                for _, p in named
            )
            norm = math.sqrt(
                sum(float(p.grad.detach().double().square().sum()) for _, p in named)
            )
            value = float(loss.detach())
            for n, p in named:
                arrays[n][index] = p.grad.detach().numpy()
            captured = index + 1
            row = {
                "step": captured,
                "objective": value,
                "gradient_l2": norm,
                "original_objective": old["objective"],
                "original_gradient_l2": old["gradient_l2"],
            }
            steps.append(row)
            exact_scalar(
                value,
                old["objective"],
                f"{lane}/{seed}/{label}/step{captured}/objective",
            )
            exact_scalar(
                norm,
                old["gradient_l2"],
                f"{lane}/{seed}/{label}/step{captured}/gradient_l2",
            )
            assert old["backward_passes"] == old["optimizer_updates"] == 1
            optimizer.step()
            updates += 1
            assert all(bool(torch.isfinite(p).all()) for _, p in named)
            if updates % 8 == 0:
                curve.append({"step": updates, **R.measure(net, data, gaps)})
        actual = R.L.bytes_net(net, actions)
        rebuilt_sha = hashlib.sha256(actual).hexdigest()
        assert rebuilt_sha == final_sha == fit["final_sha256"], (
            "exact final model SHA mismatch"
        )
        assert actual == source["final_model"].read_bytes(), (
            "exact final model bytes mismatch"
        )
        assert curve == fit["curve"], "original full measured curve mismatch"
        for k, digest in (
            ("initial_model", initial_sha),
            ("final_model", final_sha),
            ("original_fit", fit_sha),
        ):
            assert sha(source[k]) == digest, ("primary input mutated during replay", k)
        metadata.update(
            status="completed",
            final_model_sha256=rebuilt_sha,
            exact_original_step_scalar_matches=48,
            exact_original_curve_match=True,
            exact_final_model_bytes=True,
        )
        archive = write_archive(target / "gradients.npz", arrays, metadata)
        result.update(
            status="completed",
            archive=archive,
            steps=steps,
            curve=curve,
            captured_steps=captured,
            replay_optimizer_updates=updates,
            replayed_final_sha256=rebuilt_sha,
            exact_original_step_scalar_matches=48,
            exact_original_curve_match=True,
            exact_final_model_bytes=True,
            original_inputs_unchanged=True,
        )
    except Exception as error:
        failure = {
            "classification": "exact_replay_mismatch_or_recovery_implementation",
            "error": repr(error),
            "traceback": traceback.format_exc(),
            "captured_steps": captured,
            "updates_completed": updates,
        }
        if arrays:
            failed_meta = {
                **metadata,
                "status": "failed",
                "captured_steps": captured,
                "steps": list(range(1, captured + 1)),
                "failure": {
                    "classification": failure["classification"],
                    "error": repr(error),
                },
            }
            archive = write_archive(
                target / "gradients.failed.npz",
                {n: a[:captured].copy() for n, a in arrays.items()},
                failed_meta,
            )
        if net is not None:
            model_bytes = R.L.bytes_net(net, actions)
            p = target / "replay_state_at_failure.bin"
            p.write_bytes(model_bytes)
            failure["state_model_sha256"] = sha(p)
        result.update(
            status="failed", failure=failure, archive=archive, steps=steps, curve=curve
        )
        result.update(
            replay_cpu_ns=time.process_time_ns() - c0,
            replay_wall_ns=time.perf_counter_ns() - w0,
        )
        save(receipt, result)
        raise
    result.update(
        replay_cpu_ns=time.process_time_ns() - c0,
        replay_wall_ns=time.perf_counter_ns() - w0,
    )
    save(receipt, result)
    return result, False


def run():
    start_cpu = time.process_time_ns()
    start_wall = time.perf_counter_ns()
    plan = study()
    expected = estimate()
    common_inputs = input_manifest(plan)
    import research154 as R

    torch = R.L.torch_runtime()
    assert torch.__version__ == "2.11.0+cpu" and torch.get_num_threads() == 1
    common = {
        "plan_sha256": EXPECTED_PLAN_SHA,
        "primary_driver_sha256": plan["driver_sha256"],
        "helper_sha256": plan["helper_sha256"],
        "panel_sha256": plan["panel_sha256"],
        "common_source_sha256": common_inputs["common"]["sha256"],
        "numerics_sha256": plan["scoring_sha256"],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "ESTIMATE154.json", expected)
    records = []
    lane_costs = []
    failure = None
    try:
        for lane in plan["lanes"]:
            c0 = time.process_time_ns()
            w0 = time.perf_counter_ns()
            tp = RUN / "learning154/teachers" / (lane + ".json")
            teacher_sha = sha(tp)
            teacher = read(tp)
            assert teacher["plan_sha256"] == EXPECTED_PLAN_SHA
            actions = teacher["teacher_model"]["n_actions"]
            rows = teacher["queries"]
            refs = {q["root_id"]: q for q in rows if q["arm"] == "reference"}
            index = {(q["root_id"], q["arm"]): q for q in rows}
            ordered = R.roots(lane, "train")
            assert len(ordered) == 32
            gaps = R.gap_tensors([refs[r["id"]]["proxy"] for r in ordered], actions)
            data = {
                label: R.L.tensors(
                    [
                        index[r["id"], "G" if label == "D" else label]["target"]
                        for r in ordered
                    ],
                    actions,
                )
                for label in plan["student_labels"]
            }
            lane_costs.append(
                {
                    "lane": lane,
                    "teacher_sha256": teacher_sha,
                    "prepare_cpu_ns": time.process_time_ns() - c0,
                    "prepare_wall_ns": time.perf_counter_ns() - w0,
                }
            )
            for seed in plan["seeds"]:
                for label in plan["student_labels"]:
                    record, reused = replay_fit(
                        R, lane, seed, label, data[label], gaps, teacher_sha, common
                    )
                    receipt = OUT / lane / str(seed) / label / "receipt.json"
                    records.append(
                        {
                            "lane": lane,
                            "seed": seed,
                            "label": label,
                            "receipt": str(receipt),
                            "receipt_sha256": sha(receipt),
                            "archive_sha256": record["archive"]["sha256"],
                            "archive_bytes": record["archive"]["bytes"],
                            "raw_gradient_bytes": record["archive"][
                                "raw_gradient_bytes"
                            ],
                            "reused": reused,
                        }
                    )
                    print(
                        "GRADIENT_REPLAY154",
                        lane,
                        seed,
                        label,
                        "reused" if reused else "completed",
                        flush=True,
                    )
            assert sha(tp) == teacher_sha, "teacher input mutated during replay"
        assert len(records) == 184
        assert (
            sum(r["raw_gradient_bytes"] for r in records)
            == expected["raw_gradient_bytes"]
        )
        for item in common_inputs.values():
            assert sha(item["path"]) == item["sha256"], "frozen common input mutated"
    except Exception as error:
        failure = {
            "classification": "exact_replay_or_artifact_failure",
            "error": repr(error),
            "traceback": traceback.format_exc(),
        }
    result = {
        "schema": "origin154_gradient_replay_campaign/v1",
        "status": "completed" if failure is None else "failed",
        "failure": failure,
        "fits_reconstructed": len(records),
        "required_fits": 184,
        "steps_per_fit": 48,
        "full_named_gradient_tensors": len(records) * 48 * 6,
        "backward_passes_reconstructed": len(records) * 48,
        "new_primary_fits": 0,
        "new_performance_evidence": False,
        "provenance": "reconstruction after contemporaneous gradient storage omission; exact original scalars/curve and final bytes checked",
        "inputs": common_inputs,
        "script_sha256": sha(__file__),
        "torch_version": torch.__version__,
        "numpy_version": __import__("numpy").__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "records": records,
        "lane_preparation": lane_costs,
        "compressed_gradient_archive_bytes": sum(x["archive_bytes"] for x in records),
        "raw_gradient_bytes": sum(x["raw_gradient_bytes"] for x in records),
        "run_body_cpu_ns": time.process_time_ns() - start_cpu,
        "run_body_wall_ns": time.perf_counter_ns() - start_wall,
        "cpu_scope": "this invocation main body through summary preparation; complete process wait4 cost is separate",
        "original_timing_not_replayed": "replay durations are new resource costs and never replace original training times",
    }
    save(OUT / "SUMMARY154.json", result)
    if failure is not None:
        raise RuntimeError(failure["error"])
    print(
        "GRADIENT_REPLAY154_COMPLETE",
        json.dumps(
            {
                k: result[k]
                for k in (
                    "fits_reconstructed",
                    "raw_gradient_bytes",
                    "compressed_gradient_archive_bytes",
                    "run_body_cpu_ns",
                    "run_body_wall_ns",
                )
            }
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("estimate", "run", "verify"))
    parser.add_argument("--archive")
    args = parser.parse_args()
    if args.mode == "estimate":
        print(json.dumps(estimate(), sort_keys=True, indent=2))
    elif args.mode == "verify":
        assert args.archive
        print(json.dumps(validate_archive(args.archive), sort_keys=True, indent=2))
    else:
        run()
