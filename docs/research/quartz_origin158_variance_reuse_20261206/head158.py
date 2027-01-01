#!/usr/bin/env python3
"""Source-bound preparation, serial timing and analysis for the native head study."""

from pathlib import Path
import gzip
import hashlib
import json
import os
import platform
import resource
import statistics
import struct
import subprocess
import sys
import time

for _thread_environment in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_environment] = "1"
import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin158_variance_reuse_run_20261206"
OUT = RUN / "head158"
CONTRACT = D / "HEAD_CONTRACT158.json"
PLAN = D / "HEAD_PLAN158.json"
BINARY = OUT / "bin/head158"
SOURCE_NAMES = [
    "head158.py",
    "head_verify158.py",
    "native_head158/Cargo.toml",
    "native_head158/Cargo.lock",
    "native_head158/src/main.rs",
    "HEAD_CONTRACT158.json",
    "HEAD_CONTRACT158.md",
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def identity(path):
    path = Path(path)
    return dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)


def children_cpu():
    x = resource.getrusage(resource.RUSAGE_CHILDREN)
    return x.ru_utime + x.ru_stime


def seal(path):
    """Close-before-seal caller contract; delete only independently verified bytes."""
    path = Path(path)
    destination = Path(str(path) + ".gz")
    assert not destination.exists()
    digest = sha(path)
    size = path.stat().st_size
    with path.open("rb") as src, destination.open("xb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as dst:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(chunk)
    h = hashlib.sha256()
    restored = 0
    with gzip.open(destination, "rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
            restored += len(chunk)
    assert (h.hexdigest(), restored) == (digest, size)
    result = dict(
        **identity(destination),
        uncompressed_sha256=digest,
        uncompressed_bytes=size,
        independent_readback=True,
    )
    path.unlink()
    return result


def verify_plan():
    p = read(PLAN)
    for name, digest in p["sources"].items():
        assert sha(D / name) == digest, ("changed head producer", name)
    assert sha(BINARY) == p["binary"]["sha256"]
    return p


def freeze():
    assert read(D / "RELEASE158.json")["head_contract_sha256"] == sha(CONTRACT)
    value = dict(
        schema="origin158_native_head_plan/v1",
        contract=identity(CONTRACT),
        release=identity(D / "RELEASE158.json"),
        binary=identity(BINARY),
        sources={name: sha(D / name) for name in SOURCE_NAMES},
        source_contract="all code and contract bytes frozen before campaign inputs/timing",
        runtime=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            platform=platform.platform(),
        ),
        study=read(CONTRACT),
        build=identity(OUT / "BUILD158.json"),
    )
    if PLAN.exists():
        assert read(PLAN) == value
    else:
        write(PLAN, value)
    print("HEAD_PLAN158", sha(PLAN), flush=True)


def pack_input(path, arrays, seed, input_id):
    h = np.asarray(arrays["H_train"], dtype="<f8", order="C")
    q = np.asarray(arrays["Q_train"], dtype="<f8", order="C")
    mask = np.asarray(arrays["mask_train"], dtype="u1", order="C")
    w = np.asarray(arrays["W0"], dtype="<f8", order="C")
    n, d = h.shape
    a = q.shape[1]
    assert q.shape == mask.shape == (n, a) and w.shape == (a, d)
    assert np.isfinite(h).all() and np.isfinite(q).all() and np.isfinite(w).all()
    assert (q >= 0).all() and not np.any(q[mask == 0]) and np.all(mask.sum(1) > 0)
    value = b"QHEAD158" + struct.pack("<QQQQ", n, d, a, seed) + bytes.fromhex(input_id)
    value += h.tobytes() + q.tobytes() + mask.tobytes() + w.tobytes()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == value
    else:
        path.write_bytes(value)
    return identity(path)


def prepare():
    plan = verify_plan()
    target = OUT / "INPUTS158.json"
    if target.exists():
        old = read(target)
        assert old["plan_sha256"] == sha(PLAN)
        for row in old["inputs"]:
            assert sha(row["binary_input"]["path"]) == row["binary_input"]["sha256"]
            assert sha(row["npz"]["path"]) == row["npz"]["sha256"]
            assert sha(row["meta"]["path"]) == row["meta"]["sha256"]
        print("HEAD_INPUTS_REUSED", len(old["inputs"]), flush=True)
        return old
    cpu0, wall0 = time.process_time(), time.perf_counter()
    paths = sorted((RUN / "learning158/head_inputs").glob("*/*/input.npz"))
    assert len(paths) == 69, ("head input count", len(paths))
    inputs = []
    checked = {}

    def verify_record(item):
        p = Path(item["path"])
        key = (str(p), p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns)
        if key not in checked:
            checked[key] = sha(p)
        assert checked[key] == item["sha256"]
        assert p.stat().st_size == item["bytes"]

    for path in paths:
        meta_path = path.with_name("meta.json")
        meta = read(meta_path)
        assert meta["schema"] == "origin158_frozen_head_input/v1"
        assert meta["seed"] in plan["study"]["initial_seeds"]
        verify_record(meta["npz"])
        assert Path(meta["npz"]["path"]) == path
        for k in [
            "initial_model",
            "engine_plan",
            "engine_inputs",
            "mixture",
            "teacher",
            "panel",
            "binary",
        ]:
            verify_record(meta[k])
        for source, digest in meta["sources"].items():
            p = Path(source)
            verify_record(dict(path=source, sha256=digest, bytes=p.stat().st_size))
        with np.load(path, allow_pickle=False) as z:
            assert set(z.files) == set(meta["arrays"]) | {"manifest_utf8"}
            embedded = z["manifest_utf8"]
            assert embedded.dtype == np.uint8 and embedded.ndim == 1
            assert json.loads(embedded.tobytes())["arrays"] == meta["arrays"]
            arrays = {
                k: np.ascontiguousarray(z[k]) for k in z.files if k != "manifest_utf8"
            }
        assert set(arrays) == set(meta["arrays"])
        for k, value in arrays.items():
            manifest = meta["arrays"][k]
            assert list(value.shape) == manifest["shape"]
            assert value.dtype.str == manifest["dtype"]
            assert value.nbytes == manifest["bytes"]
            assert hashlib.sha256(value.tobytes()).hexdigest() == manifest["sha256"]
        for split, expected in [("train", 32), ("calibration", 8), ("test", 8)]:
            h, q, m, mass = (
                arrays[k + "_" + split] for k in ["H", "Q", "mask", "mass"]
            )
            assert h.shape == (expected, 33) and q.shape == m.shape
            assert q.shape[0] == expected and np.array_equal(q.sum(1), mass)
            assert h.dtype.str == q.dtype.str == mass.dtype.str == "<f8"
            assert m.dtype.str == "|b1" and (q >= 0).all() and not np.any(q[~m])
            assert np.all(h[:, -1] == 1)
        key = meta["lane"] + "/" + str(meta["seed"])
        binary = pack_input(
            OUT / "inputs" / key / "input.bin",
            arrays,
            meta["seed"],
            meta["npz"]["sha256"],
        )
        inputs.append(
            dict(
                key=key,
                lane=meta["lane"],
                family=meta["family"],
                seed=meta["seed"],
                npz=identity(path),
                meta=identity(meta_path),
                binary_input=binary,
                engine_plan=meta["engine_plan"],
                mixture=meta["mixture"],
                initial_model=meta["initial_model"],
                root_ids=meta["root_ids"],
            )
        )
    assert len({x["key"] for x in inputs}) == 69
    assert (
        len({x["lane"] for x in inputs}) == 23
        and len({x["family"] for x in inputs}) == 6
    )
    value = dict(
        schema="origin158_native_head_inputs/v1",
        plan_sha256=sha(PLAN),
        inputs=inputs,
        cpu_seconds=time.process_time() - cpu0,
        wall_seconds=time.perf_counter() - wall0,
        scope="input readback/identity validation and binary serialization; common feature export separate",
    )
    write(target, value)
    print("HEAD_INPUTS158", len(inputs), sha(target), flush=True)
    return value


def schedule(inputs, mode, budgets=None):
    c = read(CONTRACT)
    arms = c["arms"]
    cells = []
    for window in range(c["timing_windows"]):
        offset = window * 23 % len(inputs)
        order = inputs[offset:] + inputs[:offset]
        for index, item in enumerate(order):
            shift = (index + window) % len(arms)
            ao = arms[shift:] + arms[:shift]
            if window % 2:
                ao = list(reversed(ao))
            for arm in ao:
                cells.append(
                    dict(
                        mode=mode,
                        window=window,
                        input_key=item["key"],
                        arm=arm,
                        updates=c["fixed_updates"]
                        if mode == "fixed"
                        else c["cpu_update_cap"],
                        budget=0.0 if mode == "fixed" else budgets[item["key"]],
                    )
                )
    return cells


def invoke(cell, item):
    assert sha(item["binary_input"]["path"]) == item["binary_input"]["sha256"], (
        "changed native input before launch"
    )
    prefix = (
        OUT / "runs" / cell["mode"] / str(cell["window"]) / item["key"] / cell["arm"]
    )
    receipt = Path(str(prefix) + ".receipt.json")
    if receipt.exists():
        old = read(receipt)
        assert old["status"] == "completed" and old["cell"] == cell
        assert old["plan_sha256"] == sha(PLAN)
        assert old["input_sha256"] == item["binary_input"]["sha256"]
        for k in ["weights", "trace", "summary"]:
            assert sha(old[k]["path"]) == old[k]["sha256"]
        return old
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if Path(str(prefix) + ".summary.json").exists():
        raise RuntimeError("unresolved previous invocation prefix: " + str(prefix))
    command = [
        str(BINARY),
        item["binary_input"]["path"],
        cell["arm"],
        str(cell["updates"]),
        format(cell["budget"], ".17g"),
        str(prefix),
    ]
    c0, w0 = children_cpu(), time.perf_counter()
    with (
        Path(str(prefix) + ".stdout").open("xb") as stdout,
        Path(str(prefix) + ".stderr").open("xb") as stderr,
    ):
        result = subprocess.run(
            command, stdout=stdout, stderr=stderr, timeout=120, check=False
        )
    whole_cpu, whole_wall = children_cpu() - c0, time.perf_counter() - w0
    base = dict(
        schema="origin158_head_invocation/v1",
        cell=cell,
        command=command,
        plan_sha256=sha(PLAN),
        input_sha256=item["binary_input"]["sha256"],
        whole_child_cpu_seconds=whole_cpu,
        whole_child_wall_seconds=whole_wall,
        CPU_scope="waited child user+system; includes loader, input, setup, training and final output",
        driver_scope="preparation, hashing, compression and independent loss evaluation separate in whole campaign receipt",
        returncode=result.returncode,
    )
    if result.returncode:
        write(receipt, dict(base, status="failed_implementation"))
        raise RuntimeError("native invocation failed: " + str(prefix))
    summary = read(str(prefix) + ".summary.json")
    assert (
        summary["input_id"] == item["npz"]["sha256"] and summary["arm"] == cell["arm"]
    )
    assert (
        summary["max_reuse_unselected_forward_calls"] == 0
        and summary["max_fused_selected_calls"] == 0
    )
    if cell["mode"] == "fixed":
        assert (
            summary["updates"] == cell["updates"]
            and summary["stop_reason"] == "fixed_count"
        )
    elif summary["updates"] < cell["updates"]:
        assert summary["stop_reason"] == "cpu_budget"
    packed = seal(str(prefix) + ".trace.jsonl")
    base.update(
        status="completed",
        native=summary,
        weights=identity(str(prefix) + ".weights.bin"),
        trace=packed,
        summary=identity(str(prefix) + ".summary.json"),
        actual_cpu_minus_requested=whole_cpu - cell["budget"]
        if cell["budget"]
        else None,
    )
    write(receipt, base)
    return base


def experiment(mode):
    verify_plan()
    inputs = read(OUT / "INPUTS158.json")["inputs"]
    budgets = read(OUT / "CPU_BUDGETS158.json")["budgets"] if mode == "cpu" else None
    jobs = schedule(inputs, mode, budgets)
    sp = OUT / ("SCHEDULE_" + mode + "158.json")
    specification = dict(
        schema="origin158_counterbalanced_schedule/v1",
        plan_sha256=sha(PLAN),
        inputs_sha256=sha(OUT / "INPUTS158.json"),
        jobs=jobs,
    )
    if sp.exists():
        assert read(sp) == specification
    else:
        write(sp, specification)
    result_path = OUT / (mode.upper() + "_TIMING158.json")
    if result_path.exists():
        result = read(result_path)
        assert result["schedule_sha256"] == sha(sp)
        for cell in result["invocations"]:
            assert sha(cell["path"]) == cell["sha256"]
        print("HEAD_TIMING_REUSED", mode, len(result["invocations"]), flush=True)
        return
    cpu0, child0, wall0 = time.process_time(), children_cpu(), time.perf_counter()
    lookup = {x["key"]: x for x in inputs}
    refs = []
    for j, cell in enumerate(jobs):
        item = lookup[cell["input_key"]]
        invoke(cell, item)
        path = (
            OUT
            / "runs"
            / mode
            / str(cell["window"])
            / item["key"]
            / (cell["arm"] + ".receipt.json")
        )
        refs.append(identity(path))
        if (j + 1) % 69 == 0:
            print("HEAD_PROGRESS158", mode, j + 1, len(jobs), flush=True)
    value = dict(
        schema="origin158_timing_window_set/v1",
        status="completed",
        mode=mode,
        plan_sha256=sha(PLAN),
        schedule_sha256=sha(sp),
        invocations=refs,
        whole_runner_and_child_cpu_seconds=time.process_time()
        - cpu0
        + children_cpu()
        - child0,
        whole_wall_seconds=time.perf_counter() - wall0,
        scope="includes driver, invocation, hashing, gzip/readback; final receipt tail excluded",
        timing_context="serial counterbalanced; root coordinated no other Origin158 scientific workload",
    )
    write(result_path, value)
    if mode == "fixed":
        observations = [read(x["path"]) for x in refs]
        bykey = {
            k: [
                x["whole_child_cpu_seconds"]
                for x in observations
                if x["cell"]["input_key"] == k and x["cell"]["arm"] == "uniform4"
            ]
            for k in lookup
        }
        assert all(len(v) == 3 for v in bykey.values())
        bv = dict(
            schema="origin158_cpu_calibration/v1",
            fixed_timing=identity(result_path),
            calibration="uniform4 whole-child CPU only; no heldout outcome evaluated",
            observations=bykey,
            budgets={k: max(0.02, statistics.median(v)) for k, v in bykey.items()},
        )
        destination = OUT / "CPU_BUDGETS158.json"
        if destination.exists():
            assert read(destination) == bv
        else:
            write(destination, bv)
    print("HEAD_TIMING_DONE158", mode, len(refs), flush=True)


def loss(h, q, mask, w):
    logits = h @ w.T
    mx = np.max(np.where(mask, logits, -np.inf), axis=1)
    logz = mx + np.log(
        np.sum(
            np.where(mask, np.exp(np.where(mask, logits - mx[:, None], -np.inf)), 0),
            axis=1,
        )
    )
    rows = q.sum(1) * logz - np.sum(q * logits, axis=1)
    assert np.isfinite(rows).all()
    return float(rows.mean())


def aggregate(rows, field):
    lanes = {}
    families = {}
    for lane in sorted({r["lane"] for r in rows}):
        subset = [r for r in rows if r["lane"] == lane]
        assert len(subset) == 9
        values = [r[field] for r in subset]
        lanes[lane] = float(np.mean(values))
        family = subset[0]["family"]
        families.setdefault(family, []).append(lanes[lane])
    assert len(lanes) == 23 and len(families) == 6
    means = {k: float(np.mean(v)) for k, v in sorted(families.items())}
    return dict(
        value=float(np.mean(list(means.values()))),
        family_means=means,
        lane_means=lanes,
        estimator="three paired windows per seed; three seeds per lane; equal lanes within family; equal six families",
        independence_claim=False,
    )


def analyze():
    verify_plan()
    output = D / "HEAD_ANALYSIS158.json"
    assert not output.exists(), (
        "retain first analysis; changes need an explicit correction"
    )
    cpu0, wall0 = time.process_time(), time.perf_counter()
    im = read(OUT / "INPUTS158.json")
    inputs = {x["key"]: x for x in im["inputs"]}
    arrays = {
        k: dict(np.load(v["npz"]["path"], allow_pickle=False))
        for k, v in inputs.items()
    }
    receipts = []
    for mode in ["fixed", "cpu"]:
        timing = read(OUT / (mode.upper() + "_TIMING158.json"))
        for ref in timing["invocations"]:
            assert sha(ref["path"]) == ref["sha256"]
            r = read(ref["path"])
            r["receipt"] = ref
            key = r["cell"]["input_key"]
            data = arrays[key]
            w = np.fromfile(r["weights"]["path"], dtype="<f8").reshape(data["W0"].shape)
            assert sha(r["weights"]["path"]) == r["weights"]["sha256"]
            r["losses"] = {
                s: loss(data["H_" + s], data["Q_" + s], data["mask_" + s], w)
                for s in ["train", "calibration", "test"]
            }
            receipts.append(r)
    lookup = {
        (
            r["cell"]["mode"],
            r["cell"]["window"],
            r["cell"]["input_key"],
            r["cell"]["arm"],
        ): r
        for r in receipts
    }
    assert len(lookup) == 69 * 8 * 3 * 2
    exact_fixed = []
    for key in inputs:
        for arm in read(CONTRACT)["arms"]:
            hashes = {
                lookup["fixed", window, key, arm]["weights"]["sha256"]
                for window in range(3)
            }
            assert len(hashes) == 1, (
                "fixed deterministic trajectory changed",
                key,
                arm,
            )
            exact_fixed.append(
                dict(input_key=key, arm=arm, weights_sha256=next(iter(hashes)))
            )
    comparisons = []
    for mode in ["fixed", "cpu"]:
        for arm in read(CONTRACT)["arms"]:
            if arm == "uniform4":
                continue
            rows = []
            for key, item in inputs.items():
                for window in range(3):
                    a, b = (
                        lookup[mode, window, key, arm],
                        lookup[mode, window, key, "uniform4"],
                    )
                    ratio = a["whole_child_cpu_seconds"] / b["whole_child_cpu_seconds"]
                    rows.append(
                        dict(
                            input_key=key,
                            lane=item["lane"],
                            family=item["family"],
                            seed=item["seed"],
                            window=window,
                            cpu_ratio=ratio,
                            cpu_saving=1 - ratio,
                            test_ce_gain=b["losses"]["test"] - a["losses"]["test"],
                            candidate_cpu_seconds=a["whole_child_cpu_seconds"],
                            baseline_cpu_seconds=b["whole_child_cpu_seconds"],
                            relative_test_ce_gain=(
                                b["losses"]["test"] - a["losses"]["test"]
                            )
                            / b["losses"]["test"],
                            candidate_updates=a["native"]["updates"],
                            baseline_updates=b["native"]["updates"],
                            candidate_receipt=a["receipt"],
                            baseline_receipt=b["receipt"],
                            candidate_weights=a["weights"],
                            baseline_weights=b["weights"],
                            candidate_test_ce=a["losses"]["test"],
                            baseline_test_ce=b["losses"]["test"],
                            actual_cpu_minus_requested=a["actual_cpu_minus_requested"],
                        )
                    )
            comparisons.append(
                dict(
                    mode=mode,
                    candidate=arm,
                    baseline="uniform4",
                    paired_rows=rows,
                    cpu_saving=aggregate(rows, "cpu_saving"),
                    cpu_ratio=aggregate(rows, "cpu_ratio"),
                    test_ce_gain=aggregate(rows, "test_ce_gain"),
                    relative_test_ce_gain=aggregate(rows, "relative_test_ce_gain"),
                )
            )
    value = dict(
        schema="origin158_native_head_analysis/v1",
        status="empirically_observed",
        plan=identity(PLAN),
        input_manifest=identity(OUT / "INPUTS158.json"),
        fixed_timing=identity(OUT / "FIXED_TIMING158.json"),
        cpu_timing=identity(OUT / "CPU_TIMING158.json"),
        budgets=identity(OUT / "CPU_BUDGETS158.json"),
        comparisons=comparisons,
        fixed_bit_identity=exact_fixed,
        invocations=len(receipts),
        fixed_unique_trajectories=len(exact_fixed),
        input_bundles=len(inputs),
        primary="cv_adaptive1 versus uniform4; fixed-update and CPU-limited kept separate",
        loss_scope="policy-only CE: train against frozen J; calibration/test against named128 reference; full-network transfer and MCTS strength separate",
        counts_summary={
            mode: {
                k: sum(r["native"][k] for r in receipts if r["cell"]["mode"] == mode)
                for k in [
                    "updates",
                    "forwards",
                    "snapshot_rows",
                    "selected_rows",
                    "refreshes",
                    "fused_updates",
                ]
            }
            for mode in ["fixed", "cpu"]
        },
        observations=[
            dict(
                cell=r["cell"],
                losses=r["losses"],
                native=r["native"],
                whole_child_cpu_seconds=r["whole_child_cpu_seconds"],
                receipt=r["receipt"],
                weights=r["weights"],
            )
            for r in receipts
        ],
        analysis_cpu_seconds=time.process_time() - cpu0,
        analysis_wall_seconds=time.perf_counter() - wall0,
    )
    write(output, value)
    print(
        "HEAD_ANALYSIS158",
        json.dumps(
            [
                dict(
                    mode=x["mode"],
                    cpu_saving=x["cpu_saving"]["value"],
                    test_ce_gain=x["test_ce_gain"]["value"],
                )
                for x in comparisons
                if x["candidate"] == "cv_adaptive1"
            ]
        ),
        flush=True,
    )


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "freeze":
        freeze()
    elif command == "prepare":
        prepare()
    elif command in ["fixed", "cpu"]:
        experiment(command)
    elif command == "analyze":
        analyze()
    else:
        raise ValueError(command)
