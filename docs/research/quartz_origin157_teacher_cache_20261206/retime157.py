#!/usr/bin/env python3
"""Single-worker exact P/PC/Q cost repetition; original 414 fits stay immutable."""

import time

PROCESS_C0, PROCESS_W0 = time.process_time_ns(), time.perf_counter_ns()
from pathlib import Path
import argparse, collections, copy, datetime, hashlib, itertools, json, os
import resource, subprocess, sys, traceback
import numpy as np
import research157 as api
from common157 import D, ROOT, RUN, read, write, sha
from fit157 import actual_fit, verify_archive, MANIFEST_KEY

OUT = RUN / "retiming157"
LABELS = ("P", "PC", "Q")
ORDERS = tuple(itertools.permutations(LABELS))


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def once(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise RuntimeError("immutable retiming receipt differs: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(
            json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )


def jobs():
    rows = []
    for lane_index, lane in enumerate(api.lanes()):
        for seed_index, seed in enumerate(api.SEEDS):
            block = lane_index * len(api.SEEDS) + seed_index
            order = ORDERS[block % len(ORDERS)]
            for position, label in enumerate(order):
                rows.append(
                    dict(
                        lane=lane,
                        seed=seed,
                        label=label,
                        block=block,
                        position=position,
                        order=list(order),
                    )
                )
    assert (
        len(rows) == 207
        and len({(r["lane"], r["seed"], r["label"]) for r in rows}) == 207
    )
    return rows


def verify_locks(locks):
    for path, digest in locks.items():
        assert Path(path).is_file() and sha(path) == digest, (
            "retiming frozen input changed",
            path,
        )


def prepare():
    api.guard()
    path = OUT / "PLAN157.json"
    if path.exists():
        value = read(path)
        verify_locks(value["locks"])
        return value
    files = [
        Path(__file__),
        Path(api.__file__),
        D / "fit157.py",
        D / "common157.py",
        api.PLAN,
        api.CONTRACT,
        Path(api.R0.__file__),
        Path(api.L.__file__),
        api.OUT / "PANEL157.json",
    ]
    for lane in api.lanes():
        files.append(api.OUT / "teachers" / f"{lane}.json")
        for seed in api.SEEDS:
            files.append(api.model(lane, seed, "init"))
            for label in LABELS:
                model = api.model(lane, seed, label)
                receipt = model.with_suffix(".fit.json")
                fit = read(receipt)
                assert (
                    fit["schema"] == "origin157_fit/v1"
                    and fit["status"] == "completed"
                    and fit["updates"] == 48
                )
                assert (
                    fit["lane"] == lane
                    and fit["seed"] == seed
                    and fit["arm"] == label
                    and fit["teacher"] == "G"
                )
                assert fit["final_sha256"] == sha(model) and fit[
                    "initial_sha256"
                ] == sha(api.model(lane, seed, "init"))
                assert fit["plan_sha256"] == sha(api.PLAN) and fit[
                    "teacher_sha256"
                ] == sha(api.OUT / "teachers" / f"{lane}.json")
                files += [
                    model,
                    receipt,
                    Path(fit["gradient_archive"]["path"]),
                    Path(fit["acceptance_ledger"]["path"]),
                ]
    value = dict(
        schema="origin157_retiming_plan/v1",
        created_utc=utc(),
        jobs=jobs(),
        planned=207,
        workers=1,
        reason="External adapter self-check overlapped the original primary fit cost window; repeat P/PC/Q for uncontaminated paired cost.",
        original_fits_immutable=True,
        updates_per_fit=48,
        optimizer="same frozen fit157.actual_fit",
        labels=list(LABELS),
        orders=[list(order) for order in ORDERS],
        initial="Load exact original serialized initial bytes; no new initialization",
        data="Same frozen G teacher raw targets and train reference gaps; no heldout selection",
        locks={str(p): sha(p) for p in files},
    )
    once(path, value)
    return value


def compare_gradients(new_path, old_path):
    new_manifest, old_manifest = verify_archive(new_path), verify_archive(old_path)
    assert new_manifest == old_manifest, "retiming gradient manifest differs"
    with (
        np.load(new_path, allow_pickle=False) as a,
        np.load(old_path, allow_pickle=False) as b,
    ):
        assert set(a.files) == set(b.files)
        for key in a.files:
            assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
            assert a[key].tobytes(order="C") == b[key].tobytes(order="C"), (
                "retiming gradient array differs",
                key,
            )
    return dict(
        gradient_array_bytes_equal=True,
        gradient_manifest_equal=True,
        gradient_archive_bytes_equal=Path(new_path).read_bytes()
        == Path(old_path).read_bytes(),
        gradient_archive_sha256=sha(new_path),
        original_gradient_archive_sha256=sha(old_path),
        arrays=len(new_manifest["arrays"]),
        stream_steps=new_manifest["stream_steps"],
    )


def guard_semantics(path):
    value = read(path)
    return {
        **value,
        "attempts": [
            {k: v for k, v in row.items() if k != "cpu_ns"} for row in value["attempts"]
        ],
    }


def worker():
    plan = read(OUT / "PLAN157.json")
    verify_locks(plan["locks"])
    api.guard()
    assert plan["jobs"] == jobs()
    torch = api.L.torch_runtime()
    # Force lazy optimizer-module import before any compared fit. No update or
    # gradient is performed; setup remains in the whole-worker cost ledger.
    first = plan["jobs"][0]
    first_actions = read(api.OUT / "teachers" / f"{first['lane']}.json")[
        "teacher_model"
    ]["n_actions"]
    warm_net = api.L.load_net(
        api.model(first["lane"], first["seed"], "init"), first_actions
    )
    torch.optim.SGD(warm_net.parameters(), lr=0.08)
    del warm_net
    datasets = {}
    rows = []
    start_utc = utc()
    for job in plan["jobs"]:
        lane, seed, label = job["lane"], job["seed"], job["label"]
        if lane not in datasets:
            teachers = read(api.OUT / "teachers" / f"{lane}.json")
            actions = teachers["teacher_model"]["n_actions"]
            queries = teachers["queries"]
            refs = {q["root_id"]: q for q in queries if q["arm"] == "reference"}
            index = {(q["root_id"], q["arm"]): q for q in queries}
            ordered = api.roots(lane, "train")
            data = api.L.tensors(
                [index[r["id"], "G"]["target"] for r in ordered], actions
            )
            gaps = api.gap_tensors([refs[r["id"]]["proxy"] for r in ordered], actions)
            datasets[lane] = (actions, data, gaps)
        actions, data, gaps = datasets[lane]
        path = OUT / "cells" / lane / str(seed) / (label + ".json")
        assert not path.exists(), (
            "retiming must be a complete single-worker repetition, not a resumed timing mixture"
        )
        initial_path = api.model(lane, seed, "init")
        net = api.L.load_net(initial_path, actions)
        assert api.L.bytes_net(net, actions) == initial_path.read_bytes(), (
            "retiming initial byte identity"
        )
        original_path = api.model(lane, seed, label)
        original_receipt = original_path.with_suffix(".fit.json")
        original = read(original_receipt)
        before = utc()
        c0, w0 = time.process_time_ns(), time.perf_counter_ns()
        training = actual_fit(
            net,
            data,
            gaps,
            label,
            OUT / "gradients" / lane / str(seed) / label,
            api=api,
        )
        fit_call_cpu_ns = time.process_time_ns() - c0
        fit_call_wall_ns = time.perf_counter_ns() - w0
        after = utc()
        assert training["status"] == "completed" and training["updates"] == 48
        final = api.L.bytes_net(net, actions)
        assert final == original_path.read_bytes(), "retiming final model bytes differ"
        target = OUT / "models" / lane / str(seed) / (label + ".bin")
        identity = api.L.write_model(target, net, actions)
        assert identity["sha256"] == original["final_sha256"]
        gradients = compare_gradients(
            training["gradient_archive"]["path"], original["gradient_archive"]["path"]
        )
        guard_equal = guard_semantics(
            training["acceptance_ledger"]["path"]
        ) == guard_semantics(original["acceptance_ledger"]["path"])
        assert guard_equal, "retiming acceptance/rollback semantics differ"
        assert training["execution_counts"] == original["execution_counts"], (
            "retiming branch counts differ"
        )
        record = dict(
            schema="origin157_retiming_cell/v1",
            **job,
            plan_sha256=sha(OUT / "PLAN157.json"),
            status="completed",
            before_utc=before,
            after_utc=after,
            updates=48,
            train_cpu_ns=training["train_cpu_ns"],
            train_wall_ns=training["train_wall_ns"],
            fit_call_cpu_ns=fit_call_cpu_ns,
            fit_call_wall_ns=fit_call_wall_ns,
            original_train_cpu_ns=original["train_cpu_ns"],
            original_train_wall_ns=original["train_wall_ns"],
            original_fit_path=str(original_receipt),
            original_fit_sha256=sha(original_receipt),
            original_model_path=str(original_path),
            original_model_sha256=sha(original_path),
            initial_model_path=str(initial_path),
            initial_model_sha256=sha(initial_path),
            model_path=str(target),
            model_sha256=sha(target),
            final_model_bytes_equal=True,
            guard_semantics_equal=True,
            execution_counts_equal=True,
            gradient_comparison=gradients,
            **{
                k: v
                for k, v in gradients.items()
                if k not in ("arrays", "stream_steps")
            },
            training=training,
        )
        once(path, record)
        rows.append(
            {
                k: record[k]
                for k in (
                    "lane",
                    "seed",
                    "label",
                    "block",
                    "position",
                    "order",
                    "train_cpu_ns",
                    "train_wall_ns",
                    "original_train_cpu_ns",
                    "original_train_wall_ns",
                    "final_model_bytes_equal",
                    "gradient_array_bytes_equal",
                    "gradient_manifest_equal",
                    "gradient_archive_bytes_equal",
                    "guard_semantics_equal",
                    "execution_counts_equal",
                    "original_fit_path",
                    "original_fit_sha256",
                    "original_gradient_archive_sha256",
                    "gradient_archive_sha256",
                )
            }
            | dict(path=str(path), sha256=sha(path))
        )
        print("RETIME157", lane, seed, label, training["train_cpu_ns"], flush=True)
    verify_locks(plan["locks"])
    result = dict(
        schema="origin157_retiming_worker_summary/v1",
        planned=207,
        executed=len(rows),
        complete=len(rows) == 207,
        started_utc=start_utc,
        completed_utc=utc(),
        plan_sha256=sha(OUT / "PLAN157.json"),
        workers=1,
        rows=rows,
        process_cpu_ns_before_summary=time.process_time_ns() - PROCESS_C0,
        wall_ns_before_summary=time.perf_counter_ns() - PROCESS_W0,
        by_label={
            label: dict(
                N=sum(r["label"] == label for r in rows),
                train_cpu_ns=sum(
                    r["train_cpu_ns"] for r in rows if r["label"] == label
                ),
                train_wall_ns=sum(
                    r["train_wall_ns"] for r in rows if r["label"] == label
                ),
            )
            for label in LABELS
        },
        original_scope="207 exact repetitions only; original414 fits retain their original outcomes and costs",
        comparison_scope="Use paired within-lane/seed train_cpu_ns; whole-worker costs include setup, identity verification, and artifact I/O",
    )
    once(OUT / "WORKER_SUMMARY157.json", result)
    return result


def run():
    plan = prepare()
    assert (
        not (OUT / "WORKER_SUMMARY157.json").exists()
        and not (OUT / "RUN_COST157.json").exists()
    ), "completed retiming is immutable"
    assert not list((OUT / "cells").glob("*/*/*.json")), (
        "partial retiming retained; do not silently mix timing windows"
    )
    started = utc()
    w0 = time.perf_counter_ns()
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    print("RETIME157_START", started, sha(OUT / "PLAN157.json"), flush=True)
    with (OUT / "WORKER157.log").open("x") as log:
        child = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "worker"],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        pid, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
    wall = time.perf_counter_ns() - w0
    cost = dict(
        schema="origin157_retiming_process_cost/v1",
        started_utc=started,
        completed_utc=utc(),
        pid=pid,
        exit_code=child.returncode,
        worker_cpu_ns=round((usage.ru_utime + usage.ru_stime) * 1e9),
        worker_wall_ns=wall,
        worker_peak_rss_kib=usage.ru_maxrss,
        coordinator_cpu_ns_before_receipt=time.process_time_ns() - PROCESS_C0,
        allin_cpu_ns_before_receipt=round((usage.ru_utime + usage.ru_stime) * 1e9)
        + time.process_time_ns()
        - PROCESS_C0,
        allin_wall_ns_before_receipt=time.perf_counter_ns() - PROCESS_W0,
        workers=1,
        plan_sha256=sha(OUT / "PLAN157.json"),
        worker_log_sha256=sha(OUT / "WORKER157.log"),
        scope="Exact wait4 child lifetime plus coordinator process CPU; includes imports, setup, fitting, serialization, comparisons and writes before this final receipt. Nested train costs are not added.",
    )
    once(OUT / "RUN_COST157.json", cost)
    if child.returncode != 0:
        once(
            OUT / "FAILED157.json",
            dict(
                schema="origin157_retiming_failure/v1",
                complete=False,
                cost=cost,
                retained_completed_cells=len(list((OUT / "cells").glob("*/*/*.json"))),
                reason="worker nonzero; original fits untouched",
            ),
        )
        raise SystemExit(child.returncode)
    result = read(OUT / "WORKER_SUMMARY157.json")
    result.update(
        schema="origin157_retiming_summary/v1",
        whole_process=cost,
        worker_summary_sha256=sha(OUT / "WORKER_SUMMARY157.json"),
        process_cost_sha256=sha(OUT / "RUN_COST157.json"),
    )
    once(OUT / "SUMMARY157.json", result)
    print(
        "RETIME157_COMPLETE",
        json.dumps(
            dict(
                executed=result["executed"],
                complete=result["complete"],
                whole_process=cost,
            ),
            sort_keys=True,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "worker"))
    args = parser.parse_args()
    if args.command == "worker":
        worker()
    else:
        run()


if __name__ == "__main__":
    main()
