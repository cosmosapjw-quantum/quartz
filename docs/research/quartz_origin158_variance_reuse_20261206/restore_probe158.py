#!/usr/bin/env python3
"""Backup-only Origin158 delivery probe, not a new scientific experiment.

CLI: restore_probe158.py RESTORED_REPO RAW158 PARENT157_BASE PARENT157_RAW
     [--output RESTORE/probeout]

The caller restores and CAS-verifies the declared files. This probe never follows
historical absolute scientific paths stored inside receipts. Runtime CPython,
NumPy, Torch and system libraries are reused; scientific sources, states, models,
gradient arrays and native executables come from the four restored roots only.
Existing outputs are refused. The research158 driver is not imported, no primary
scientific entrypoint is invoked or edited, and replay/probe measurements carry
no new performance/harness credit. fit158 is imported only for array verification.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import struct
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"

DOC158 = "docs/research/quartz_origin158_variance_reuse_20261206"
RELOCATION = "docs/research/quartz_consolidation_20261205"
MODEL_HELPER = "docs/research/quartz_origin152_adaptive_memory_20261204/learning152.py"
CORRECTED_BINARY_SHA = (
    "9847d014a312a264a34ffe0aa5b070a48ed1cca755bfa12415f762a32e543066"
)
LANES = ("gomoku7", "go5_cn")
SEED = 1585101
ARM = "cv_adaptive1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def member(root, relative, *, directory=False):
    """Resolve a literal relative member; do not follow a scientific symlink."""
    name = PurePosixPath(relative)
    require(
        isinstance(relative, str)
        and relative
        and "\\" not in relative
        and not name.is_absolute()
        and str(name) == relative
        and not any(part in (".", "..") for part in name.parts),
        "invalid restored member: " + str(relative),
    )
    path = Path(root)
    for part in name.parts:
        path = path / part
        require(not path.is_symlink(), "restored member is a symlink: " + str(path))
    require(
        path.is_dir() if directory else path.is_file(),
        "missing restored member: " + str(path),
    )
    require(
        path.resolve(strict=True).is_relative_to(Path(root).resolve(strict=True)),
        "restored member leaves its declared root",
    )
    return path


def read(path):
    return json.loads(Path(path).read_text())


def verify_record(record, restored_path):
    """Verify bytes at the supplied restored path, never at record['path']."""
    actual = identity(restored_path)
    require(
        actual["sha256"] == record["sha256"],
        "restored SHA mismatch: " + str(restored_path),
    )
    if "bytes" in record:
        require(
            actual["bytes"] == record["bytes"],
            "restored size mismatch: " + str(restored_path),
        )
    return actual


def source_pin(engine_plan, relative, restored_path):
    matches = [
        digest
        for path, digest in engine_plan["producer_identities"].items()
        if PurePosixPath(path).as_posix().endswith("/" + relative)
    ]
    require(len(matches) == 1, "source pin is missing or ambiguous: " + relative)
    return verify_record({"sha256": matches[0]}, restored_path)


def inspect_head_input(path):
    with Path(path).open("rb") as stream:
        header = stream.read(72)
    require(
        len(header) == 72 and header[:8] == b"QHEAD158",
        "invalid native head input header",
    )
    n, d, actions, seed = struct.unpack("<QQQQ", header[8:40])
    require(
        n == 32 and d == 33 and 0 < actions <= 65536 and seed == SEED,
        "unexpected restored head geometry or seed",
    )
    expected_bytes = 72 + 8 * (n * d + n * actions + actions * d) + n * actions
    require(
        Path(path).stat().st_size == expected_bytes, "native head input size differs"
    )
    return {"n": n, "d": d, "a": actions, "seed": seed, "input_id": header[40:72].hex()}


def validate_head_receipt(
    receipt, lane, header, input_identity, weights_identity, plan_sha
):
    expected = {
        "mode": "fixed",
        "window": 0,
        "input_key": f"{lane}/{SEED}",
        "arm": ARM,
        "updates": 96,
        "budget": 0.0,
    }
    require(
        receipt["schema"] == "origin158_head_invocation/v1"
        and receipt["status"] == "completed"
        and receipt["cell"] == expected,
        "backed head receipt is not the declared fixed96/window0 cell",
    )
    require(
        receipt["plan_sha256"] == plan_sha
        and receipt["input_sha256"] == input_identity["sha256"],
        "backed head plan/input identity differs",
    )
    require(
        receipt["weights"]["sha256"] == weights_identity["sha256"]
        and receipt["weights"]["bytes"] == weights_identity["bytes"]
        and weights_identity["bytes"] == 8 * header["a"] * header["d"],
        "backed final weights do not match their receipt/geometry",
    )
    native = receipt["native"]
    require(
        native["input_id"] == header["input_id"]
        and native["arm"] == ARM
        and native["updates"] == 96
        and native["stop_reason"] == "fixed_count"
        and native["requested_cpu_seconds"] == 0.0,
        "backed native summary is not the deterministic fixed96 trajectory",
    )


def actual_executable(pid, expected):
    observed = Path(os.readlink(f"/proc/{pid}/exe")).resolve(strict=True)
    require(
        observed == Path(expected).resolve(strict=True),
        "actual /proc executable differs",
    )
    return str(observed)


def replay_head(binary, source, expected_weights, header, output, repo):
    prefix = output / "head" / source.parent.parent.name / ARM
    prefix.parent.mkdir(parents=True, exist_ok=True)
    stdout_path, stderr_path = (
        Path(str(prefix) + ".stdout"),
        Path(str(prefix) + ".stderr"),
    )
    command = [str(binary), str(source), ARM, "96", "0", str(prefix)]
    started = time.perf_counter_ns()
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        process = subprocess.Popen(
            command, cwd=repo, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr
        )
        try:
            launched = actual_executable(process.pid, binary)
            code = process.wait(timeout=120)
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
    require(code == 0, "restored native head replay exited nonzero")
    weights, summary_path = (
        Path(str(prefix) + ".weights.bin"),
        Path(str(prefix) + ".summary.json"),
    )
    summary = read(summary_path)
    require(
        summary["input_id"] == header["input_id"]
        and summary["arm"] == ARM
        and summary["updates"] == 96
        and summary["stop_reason"] == "fixed_count",
        "restored head replay changed the declared trajectory",
    )
    require(
        weights.read_bytes() == expected_weights.read_bytes(),
        "restored fixed96 final weight bytes differ",
    )
    return {
        "input": identity(source),
        "expected_weights": identity(expected_weights),
        "replayed_weights": identity(weights),
        "exact_final_weight_bytes": True,
        "exit_code": code,
        "actual_executable": launched,
        "command": command,
        "wall_ns": time.perf_counter_ns() - started,
        "summary": identity(summary_path),
        "trace": identity(Path(str(prefix) + ".trace.jsonl")),
        "stdout": identity(stdout_path),
        "stderr": identity(stderr_path),
        "performance_evidence": False,
    }


def validate_gradient_archive(
    fit_module, archive_path, fit_receipt, stream_receipt, model_path, lane, sources
):
    import numpy as np

    fit, stream = read(fit_receipt), read(stream_receipt)
    archive = verify_record(fit["gradient_archive"], archive_path)
    verify_record(stream["gradient_archive"], archive_path)
    manifest = fit_module.verify_arrays(archive_path)
    final = sha(model_path)
    require(
        fit["schema"] == "origin158_fit/v1"
        and fit["lane"] == lane
        and fit["seed"] == SEED
        and fit["arm"] == "J"
        and fit["status"] == "completed"
        and fit["updates"] == 48,
        "restored J fit receipt has another identity/status",
    )
    require(
        manifest["schema"] == "origin158_original_gradients/v1"
        and manifest["label"] == "J"
        and manifest["status"] == "completed"
        and manifest["planned_updates"] == 48
        and manifest["completed_updates"] == 48
        and stream["updates"] == 48
        and stream["status"] == "completed"
        and stream["label"] == "J",
        "restored gradient archive is not the completed original48 J stream",
    )
    require(
        fit["final_sha256"]
        == fit["final_model_sha256"]
        == stream["final_model_sha256"]
        == manifest["final_model_sha256"]
        == final,
        "gradient stream and restored final model differ",
    )
    require(
        fit["initial_sha256"]
        == fit["initial_model_sha256"]
        == stream["initial_model_sha256"]
        == manifest["initial_model_sha256"],
        "gradient initial-model identities differ",
    )
    require(
        manifest["parameter_order"] == list(fit_module.NAMES),
        "gradient parameter order differs",
    )
    for key, restored in sources.items():
        for owner in (fit, stream, manifest):
            verify_record(owner["source_identities"][key], restored)
    raw = model_path.read_bytes()
    require(raw[:8] == b"QZ139MLP" and len(raw) >= 20, "restored model header differs")
    dimension, hidden, actions = struct.unpack("<III", raw[8:20])
    require((dimension, hidden) == (256, 32), "restored full-network geometry differs")
    shapes = ((32, 256), (32,), (actions, 32), (actions,), (1, 32), (1,))
    expected_names = {"primary." + name for name in fit_module.NAMES} | {"steps"}
    require(
        set(manifest["arrays"]) == expected_names,
        "original gradient array roster differs",
    )
    with np.load(archive_path, allow_pickle=False) as arrays:
        require(
            arrays["steps"].dtype == np.dtype("<i8")
            and np.array_equal(arrays["steps"], np.arange(1, 49, dtype="<i8")),
            "original gradient step labels differ",
        )
        for name, shape in zip(fit_module.NAMES, shapes):
            value = arrays["primary." + name]
            require(
                value.shape == (48,) + shape
                and value.dtype == np.dtype("<f4")
                and bool(np.isfinite(value).all()),
                "original gradient shape/dtype/finite check failed: " + name,
            )
    return {
        "lane": lane,
        "label": "J",
        "seed": SEED,
        "archive": archive,
        "fit_receipt": identity(fit_receipt),
        "stream_receipt": identity(stream_receipt),
        "updates": 48,
        "original_parameter_blocks": 6,
        "final_model_sha256": final,
        "array_manifest_verified": True,
        "new_gradient_computations": 0,
    }


def load_restored_context(repo, data, output, corrected_binary):
    require(
        not any(
            name in sys.modules
            for name in ("consolidation_runtime156", "fit158", "engine_io158")
        ),
        "restore probe requires a fresh interpreter",
    )
    relocation_dir = member(repo, RELOCATION, directory=True)
    sys.path.insert(0, str(relocation_dir))
    relocation = importlib.import_module("consolidation_runtime156")
    require(
        Path(relocation.__file__).resolve()
        == member(repo, RELOCATION + "/consolidation_runtime156.py"),
        "relocation helper import came from outside the restored repo",
    )
    inherited = relocation.load_context(repo, data, output / "inherited_context")
    # The original156 guard has run against its restored data. New probes bind
    # the independently pinned corrected157 executable, without changing files.
    inherited.BINARY = corrected_binary
    inherited.L.BINARY = corrected_binary
    defaults = list(inherited.L.Native.__init__.__defaults__)
    require(len(defaults) == 3, "inherited native signature changed")
    defaults[0] = corrected_binary
    inherited.L.Native.__init__.__defaults__ = tuple(defaults)
    docs = member(repo, DOC158, directory=True)
    sys.path.insert(0, str(docs))
    fit = importlib.import_module("fit158")
    for name in ("fit158", "engine_io158"):
        require(
            Path(sys.modules[name].__file__).resolve()
            == member(repo, DOC158 + "/" + name + ".py"),
            "restored verifier dependency came from another source",
        )
    return inherited, fit


def native_inference(inherited, binary, model_path, root, lane, label, output):
    helper = inherited.L
    model = helper.model_identity(model_path)
    net = helper.load_net(model_path, model["n_actions"])
    log = output / "native" / f"{lane}-{label}.jsonl"
    native = inherited.Native(log, timeout=30)
    try:
        launched = actual_executable(native.p.pid, binary)
        state = native.open(
            lane, root["history"], root["initial_options"], features=True
        )
        helper.same_state(state, root["state"])
        answer = native.search(
            "cpu_fresh156",
            model_path,
            1,
            helper.stable_seed("restore158-inference", lane, SEED, label),
            resource="fixed_logical",
            logical_limit=1,
            physical_cap=128,
            binding_scope="model",
        )
        require(
            answer["iterations"] == 1
            and answer["root_evaluator_calls"] == 1
            and answer["client_model_identity"]["sha256"] == model["sha256"],
            "restored native inference did not consume the declared model",
        )
        inference = helper.check_inference(net, state, answer)
        require(
            inference["absolute_tolerance"] == 2e-5
            and inference["root_source"] == "physical_root_forward",
            "restored native inference contract differs",
        )
        for key in ("policy_max_abs_error", "value_abs_error"):
            require(
                math.isfinite(inference[key]) and 0 <= inference[key] <= 2e-5,
                "restored inference exceeds its finite tolerance",
            )
    finally:
        lifetime = native.close()
    require(lifetime["exit_code"] == 0, "restored native inference exited nonzero")
    response_path = output / "native" / f"{lane}-{label}.answer.json"
    response_path.write_text(
        json.dumps(answer, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    return {
        "lane": lane,
        "seed": SEED,
        "model_kind": label,
        "model": model,
        "root_id": root["id"],
        "actual_executable": launched,
        "inference": inference,
        "lifetime": lifetime,
        "answer": identity(response_path),
        "protocol_log": identity(log),
        "stderr": identity(native.stderr_path),
        "performance_evidence": False,
    }


def run_probe(repo, raw, parent_base, parent_raw, output, report):
    docs = member(repo, DOC158, directory=True)
    require(
        sha(__file__) == sha(member(repo, DOC158 + "/restore_probe158.py")),
        "probe bytes differ from the restored published source",
    )
    engine_plan_path, head_plan_path = (
        member(docs, "ENGINE_PLAN158.json"),
        member(docs, "HEAD_PLAN158.json"),
    )
    engine_plan, head_plan = read(engine_plan_path), read(head_plan_path)
    pins = [
        identity(engine_plan_path),
        identity(head_plan_path),
        identity(member(repo, DOC158 + "/restore_probe158.py")),
    ]
    sources = {
        "fit": member(docs, "fit158.py"),
        "api": member(docs, "research158.py"),
        "model_helper": member(repo, MODEL_HELPER),
    }
    for relative in (
        DOC158 + "/fit158.py",
        DOC158 + "/engine_io158.py",
        DOC158 + "/research158.py",
        MODEL_HELPER,
        RELOCATION + "/consolidation_runtime156.py",
    ):
        pins.append(source_pin(engine_plan, relative, member(repo, relative)))
    for relative, expected in head_plan["sources"].items():
        pins.append(verify_record({"sha256": expected}, member(docs, relative)))
    binary = member(raw, "head158/bin/head158")
    pins.append(verify_record(head_plan["binary"], binary))
    require(
        os.access(binary, os.X_OK), "restored head executable has no execute permission"
    )
    integrations = member(parent_raw, "integration157", directory=True)
    matches = []
    for candidate in integrations.glob("*/mcts_demo157"):
        # Validate every path component before opening candidate bytes.
        checked = member(parent_raw, str(candidate.relative_to(parent_raw)))
        if sha(checked) == CORRECTED_BINARY_SHA:
            matches.append(checked)
    require(
        len(matches) == 1, "corrected157 restored executable is missing or ambiguous"
    )
    corrected = member(parent_raw, str(matches[0].relative_to(parent_raw)))
    require(
        os.access(corrected, os.X_OK), "restored corrected engine is not executable"
    )
    pins.append(identity(corrected))
    panel_path = member(raw, "learning158/PANEL158.json")
    panel = read(panel_path)
    require(
        panel["schema"] == "origin158_fresh_panel/v1"
        and panel["plan_sha256"] == sha(engine_plan_path),
        "restored158 root panel is bound to another producer plan",
    )
    pins.append(identity(panel_path))
    data = member(parent_base, "active156/data", directory=True)
    inherited, fit = load_restored_context(repo, data, output, corrected)
    report["inherited_guard"] = {
        "ran_against_restored156_data": True,
        "data": str(data),
        "corrected157_binary": identity(corrected),
        "old_engine_fixtures_rerun": False,
    }
    for lane in LANES:
        root = panel["lanes"][lane]["splits"]["calibration"][0]
        require(
            not root["state"]["terminal"]
            and root["keys"] == inherited.L.root_keys(root["state"]),
            "restored calibration root state/key binding differs",
        )
        input_path = member(raw, f"head158/inputs/{lane}/{SEED}/input.bin")
        expected = member(raw, f"head158/runs/fixed/0/{lane}/{SEED}/{ARM}.weights.bin")
        receipt_path = member(
            raw, f"head158/runs/fixed/0/{lane}/{SEED}/{ARM}.receipt.json"
        )
        header = inspect_head_input(input_path)
        input_identity, expected_identity = identity(input_path), identity(expected)
        validate_head_receipt(
            read(receipt_path),
            lane,
            header,
            input_identity,
            expected_identity,
            sha(head_plan_path),
        )
        pins.extend((input_identity, expected_identity, identity(receipt_path)))
        report["head_replays"].append(
            replay_head(binary, input_path, expected, header, output, repo)
        )
        model_j = member(raw, f"learning158/models/{lane}/{SEED}/J.bin")
        archive = member(raw, f"learning158/gradients/{lane}/{SEED}/J/gradients.npz")
        fit_receipt = member(raw, f"learning158/models/{lane}/{SEED}/J.fit.json")
        stream_receipt = member(
            raw, f"learning158/gradients/{lane}/{SEED}/J/receipt.json"
        )
        require(
            read(fit_receipt)["plan_sha256"] == sha(engine_plan_path),
            "restored J model has another engine plan",
        )
        report["gradient_archives"].append(
            validate_gradient_archive(
                fit, archive, fit_receipt, stream_receipt, model_j, lane, sources
            )
        )
        pins.extend(
            identity(path) for path in (model_j, archive, fit_receipt, stream_receipt)
        )
        models = [("J", model_j)] + [
            (
                "head_" + mode,
                member(raw, f"head_deploy158/models/{mode}/{lane}/{SEED}/{ARM}.bin"),
            )
            for mode in ("fixed", "cpu")
        ]
        for label, path in models:
            pins.append(identity(path))
            report["native_inference"].append(
                native_inference(inherited, corrected, path, root, lane, label, output)
            )
    for pin in pins:
        verify_record(pin, pin["path"])
    require(
        len(report["head_replays"]) == 2
        and len(report["gradient_archives"]) == 2
        and len(report["native_inference"]) == 6,
        "backup-only probe coverage differs",
    )
    report["source_and_input_identities"] = sorted(
        {p["path"]: p for p in pins}.values(), key=lambda p: p["path"]
    )
    report["inputs_unchanged_after_probe"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("restored_repo", type=Path)
    parser.add_argument("raw158", type=Path)
    parser.add_argument("parent157_base", type=Path)
    parser.add_argument("parent157_raw", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    roots = [
        p.resolve(strict=True)
        for p in (
            args.restored_repo,
            args.raw158,
            args.parent157_base,
            args.parent157_raw,
        )
    ]
    require(
        all(p.is_dir() for p in roots), "all four restored roots must be directories"
    )
    output = (args.output or roots[1].parent / "probeout").resolve()
    require(
        not any(output.is_relative_to(p) for p in roots),
        "probe output must be separate from restored input roots",
    )
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "origin158_backup_only_probe/v1",
        "status": "running",
        "scientific_input_roots": dict(
            zip(
                ("repo158", "raw158", "parent157_base", "parent157_raw"),
                map(str, roots),
            )
        ),
        "output": str(output),
        "probe_source": identity(__file__),
        "runtime_dependency": {
            "python": sys.executable,
            "version": sys.version,
            "scope": "installed interpreter, NumPy, Torch and system libraries; scientific inputs restored only",
        },
        "head_replays": [],
        "gradient_archives": [],
        "native_inference": [],
        "new_scientific_training_runs": 0,
        "new_scientific_games": 0,
        "performance_claim": False,
        "new_harness_credit": 0,
        "original_P2_promoted": False,
    }
    started = time.perf_counter_ns()
    try:
        with (
            (output / "probe.stdout.log").open("x") as log,
            contextlib.redirect_stdout(log),
        ):
            run_probe(*roots, output, report)
        report["status"] = "passed_scoped_restore_checks"
        code = 0
    except BaseException as error:
        report.update(
            status="failed",
            error={"type": type(error).__name__, "message": str(error)},
            traceback=traceback.format_exc(),
        )
        code = 1
    report["wall_ns"] = time.perf_counter_ns() - started
    destination = output / "RESTORE_PROBE158.json"
    with destination.open("x") as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {**report, "receipt": identity(destination)},
            sort_keys=True,
            allow_nan=False,
        )
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
