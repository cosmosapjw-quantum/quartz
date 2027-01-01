"""Fresh-interpreter native/binding/trace/P-Q restore probes for Origin156.

Imports are redirected in memory before research156 import. Git source bytes and
checkpoint RUN inputs are never rewritten. Generated fixture copies and fits are
written only to the fresh output directory and receive no campaign credit.
"""

from pathlib import Path
import argparse, copy, hashlib, importlib, json, math, os, shutil, sys, time, traceback

DOCS = Path("docs/research/quartz_origin156_amortized_memory_20261205")
RUN_NAME = "quartz_origin156_amortized_memory_run_20261205"
ARMS = (
    "cpu_fresh156",
    "cpu_memory156",
    "cpu_gate156",
    "cpu_trace156",
    "cpu_trace_blind156",
    "cpu_gate_memory156",
    "cpu_gate_bypass156",
    "cpu_trace_memory156",
    "cpu_trace_bypass156",
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    if path.exists() or temporary.exists():
        raise FileExistsError("restore probe evidence already exists: " + str(path))
    with temporary.open("x") as stream:
        stream.write(
            json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
    os.replace(temporary, path)


def contained(path, root):
    path = Path(path)
    root = Path(root).resolve(strict=True)
    assert (
        path.is_file()
        and not path.is_symlink()
        and path.resolve(strict=True).is_relative_to(root)
    ), str(path)
    return path


def load_context(root, run, output):
    """Fresh process only; default152 binary is redirected as well as156."""
    root = Path(root).resolve(strict=True)
    run = Path(run).resolve(strict=True)
    output = Path(output).resolve()
    assert run == root.parent / RUN_NAME
    assert not any(
        name in sys.modules
        for name in ("common156", "research156", "learning152", "fit156")
    )
    docs = root / DOCS
    assert docs.is_dir()
    for name in ("common156.py", "research156.py", "fit156.py", "restore_probe156.py"):
        contained(docs / name, root)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(docs))
    common = importlib.import_module("common156")
    assert Path(common.__file__).resolve() == (docs / "common156.py").resolve()
    common.D = docs
    common.ROOT = root
    common.RUN = run
    # Parent provenance is represented by copied records only. No parent worktree
    # path is used by these probes, even if a later helper accidentally requests it.
    common.PARENT = root
    common.PD = run / "frozen_provenance155"
    common.PRUN = run / "frozen_provenance155"
    common.PY = Path(sys.executable).parent.resolve() / Path(sys.executable).name
    R = importlib.import_module("research156")
    assert (
        R.ROOT == root
        and R.RUN == run
        and R.D == docs
        and R.BINARY == run / "mcts_demo156"
    )
    assert (
        Path(R.L.__file__).resolve()
        == (
            root
            / "docs/research/quartz_origin152_adaptive_memory_20261204/learning152.py"
        ).resolve()
    )
    L = R.L
    L.ROOT = root
    L.RUN = run
    L.OUT = output / "inherited152"
    L.BINARY = R.BINARY
    L.ENV = common.env()
    for key in list(L.ENV):
        if key in ("PYTHONHOME", "PYTHONPATH") or key.startswith(
            ("QUARTZ153_", "QUARTZ155_")
        ):
            L.ENV.pop(key)
    L.ENV.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    defaults = list(L.Native.__init__.__defaults__)
    assert len(defaults) == 3
    defaults[0] = R.BINARY
    L.Native.__init__.__defaults__ = tuple(defaults)
    assert L.Native.__init__.__defaults__[0] == R.BINARY
    return R


def source_identities(R):
    root = R.ROOT
    files = [
        Path(R.__file__),
        Path(R.L.__file__),
        R.D / "common156.py",
        R.D / "fit156.py",
        R.D / "gate156.py",
        R.D / "restore_probe156.py",
    ]
    return {str(p.relative_to(root)): sha(contained(p, root)) for p in files}


def check_gate_score(R, search):
    ctl = search["controller156"]
    if not ctl["controller_applicable"]:
        return None
    artifact = R.gate_path156(search["arm"])
    gate = read(artifact)
    x = ctl["feature_vector_used"]
    assert len(gate["w1"]) == len(gate["b1"]) == len(gate["w2"])
    assert all(len(row) == len(x) for row in gate["w1"])
    assert (
        sum(len(row) for row in gate["w1"]) + len(gate["b1"]) + len(gate["w2"]) + 1
        == 113
    )
    expected = (
        sum(
            w * math.tanh(sum(a * b for a, b in zip(row, x)) + bias)
            for w, row, bias in zip(gate["w2"], gate["w1"], gate["b1"])
        )
        + gate["b2"]
    )
    assert abs(ctl["learned_score_ms"] - expected) <= 1e-10 + 1e-10 * abs(expected)
    assert ctl["gate_artifact_load_cpu_ns"] == 0 and ctl["gate_bound"] is True
    if search["arm"] == "cpu_trace_blind156":
        assert x[-2:] == [0.0, 0.0] and ctl["trace_updated"] is True
    return dict(
        gate_sha256=sha(artifact),
        score_native=ctl["learned_score_ms"],
        score_recomputed=expected,
        same_observed_inputs_only=True,
        full_timed_trajectory_equivalence_claimed=False,
    )


def bounded(n, arm, model, seed, **options):
    opts = dict(
        iters=4,
        seed=seed,
        resource="fixed_logical",
        logical_limit=4,
        physical_cap=128,
        cpu_budget_ns=10**12,
        include_scores=True,
    )
    opts.update(options)
    return n.search(arm, model, **opts)


def lane_arm_probe(R, output):
    lanes = R.lanes()
    assert len(lanes) == len(set(lanes)) == 23
    rows = []
    lifetimes = []
    torch = R.L.torch_runtime()
    for lane in lanes:
        fixture = R.roots(lane, "calibration")[0]
        model = contained(R.frozen_model(lane), R.RUN)
        network = R.L.load_net(model)
        n = R.Native(output / "lane_logs" / f"{lane}.jsonl")
        try:
            for index, arm in enumerate(ARMS):
                n.open(
                    lane, fixture["history"], fixture["initial_options"], features=True
                )
                R.L.same_state(n.state, fixture["state"])
                result = bounded(n, arm, model, R.seed("restore-lane-arm", lane, index))
                assert (
                    result["iterations"] == 4
                    and result["model_load_policy"] == "bound_immutable_snapshot156"
                )
                assert result["model_load_cpu_ns"] == result["model_load_wall_ns"] == 0
                ctl = result["controller156"]
                assert ctl["controller_query_index"] == 0 and ctl["model_bound"] is True
                assert (
                    ctl["trace_before"] == [0.0, 0.0] and ctl["trace_event_index"] == 0
                )
                if arm in R.TRACE_ARMS:
                    assert ctl["trace_updated"] and ctl["trace_next_event_index"] == 1
                else:
                    assert (
                        not ctl["trace_updated"] and ctl["trace_next_event_index"] == 0
                    )
                score = check_gate_score(R, result)
                inference = R.L.check_inference(network, n.state, result)
                rows.append(
                    dict(
                        lane=lane,
                        arm=arm,
                        iterations=result["iterations"],
                        evaluator_calls=result["evaluator_calls"],
                        model_digest=result["model_digest"],
                        binding_id=ctl["binding_id"],
                        binding_scope=ctl["binding_scope"],
                        trace_after=ctl["trace_after"],
                        cpu_used_at_stop_ns=result["cpu_used_at_stop_ns"],
                        gate_pointwise_check=score,
                        inference=inference,
                    )
                )
        finally:
            life = n.close()
            lifetimes.append(dict(lane=lane, **life))
        assert life["exit_code"] == 0
        print(
            json.dumps(
                {
                    "restore_probe_progress": "lane_arms",
                    "lane": lane,
                    "queries": len(rows),
                }
            ),
            flush=True,
        )
    assert len(rows) == 23 * 9
    return dict(
        status="implementation_verified",
        lane_count=23,
        arm_count=9,
        query_count=len(rows),
        lanes=lanes,
        arms=list(ARMS),
        rows=rows,
        native_lifetimes=lifetimes,
        gate_score_scope="Same observed inputs only; measured-time feedback does not imply equal full trajectories.",
    )


def expect_native_failure(R, n, payload):
    before = len(n.operations)
    try:
        n.request(payload)
    except R.L.ContractError:
        assert (
            len(n.operations) == before + 1
            and n.operations[-1]["response"].get("ok") is False
        )
        return n.operations[-1]["response"]
    raise AssertionError("invalid native request was accepted")


def binding_probe(R, output):
    inputs = output / "binding_inputs"
    inputs.mkdir()
    model = inputs / "mutable_model.bin"
    gate = inputs / "mutable_trace.json"
    shutil.copyfile(R.frozen_model("tictactoe"), model)
    shutil.copyfile(R.gate_path156("cpu_trace156"), gate)
    original_model = model.read_bytes()
    original_gate = gate.read_bytes()
    n = R.Native(output / "binding.jsonl")
    failures = []
    rows = []
    try:
        # Empty tic-tac-toe guarantees that one legal step remains nonterminal,
        # so the trace-carry assertion below is always actually exercised.
        n.open("tictactoe", features=True)
        bind = n.bind156(model, gate, "model_gate")
        first = bounded(n, "cpu_trace_memory156", model, 1569901, gate_path=gate)
        rows.append(first)
        old_handle = bind["binding_id"]
        old_digest = first["model_digest"]
        old_gate = first["controller156"]["gate_artifact_digest"]
        # Only disposable copies are mutated. Published restored files remain unchanged.
        model.write_bytes(b"invalid disposable model")
        gate.unlink()
        second = bounded(n, "cpu_trace_memory156", model, 1569902, gate_path=gate)
        rows.append(second)
        assert (
            second["model_digest"] == old_digest
            and second["controller156"]["gate_artifact_digest"] == old_gate
        )
        assert second["controller156"]["binding_id"] == old_handle
        assert not n.state["terminal"]
        action = second["chosen"]["move_id"]
        trace = second["controller156"]["trace_after"]
        n.step(action, features=True)
        assert not n.state["terminal"]
        advanced = bounded(n, "cpu_trace_memory156", model, 1569903, gate_path=gate)
        rows.append(advanced)
        assert advanced["controller156"]["trace_before"] == trace
        # Use the current state version. Failed bind/preflight must not consume
        # the successful query ordinal, handle, or pair-trace event.
        ordinal = n.controller_query_index
        before_trace = list(n._binding["trace"])
        before_event = n._binding["trace_index"]
        before_id = n._binding["id"]
        missing = inputs / "__absent_model__.bin"
        failures.append(
            expect_native_failure(
                R,
                n,
                dict(
                    cmd="bind156",
                    session_id=n.state["session_id"],
                    state_version=n.state["state_version"],
                    scope="model_gate",
                    model_path=str(missing),
                    gate_path=str(gate),
                ),
            )
        )
        payload = dict(
            cmd="search",
            session_id=n.state["session_id"],
            state_version=n.state["state_version"],
            arm="cpu_trace_memory156",
            binding_id=before_id,
            iters=128,
            logical_limit=4,
            cpu_budget_ns=10**12,
            seed=1569905,
        )
        for key, value in (
            ("cpu_budget_ns", 0),
            ("binding_id", 999999),
            ("trace_state", [1.0, 1.0]),
            ("memory_admit", True),
        ):
            failures.append(expect_native_failure(R, n, {**payload, key: value}))
        after = bounded(n, "cpu_trace_memory156", model, 1569906, gate_path=gate)
        rows.append(after)
        ctl = after["controller156"]
        assert (
            ctl["controller_query_index"] == ordinal and ctl["binding_id"] == before_id
        )
        assert (
            ctl["trace_before"] == before_trace
            and ctl["trace_event_index"] == before_event
        )
        model.write_bytes(original_model)
        gate.write_bytes(original_gate)
        rebind = n.bind156(model, gate, "model_gate")
        assert (
            rebind["binding_id"] != before_id
            and rebind["query_index156"] == n.controller_query_index
        )
        assert rebind["trace_state"] == [0.0, 0.0] and rebind["trace_event_index"] == 0
        rows.append(bounded(n, "cpu_trace156", model, 1569907, gate_path=gate))
        assert rows[-1]["controller156"]["trace_before"] == [0.0, 0.0]
        old = rows[-1]["model_digest"]
        changed = bounded(n, "cpu_memory156", R.epoch_model("tictactoe"), 1569908)
        rows.append(changed)
        assert (
            changed["model_digest"] != old
            and changed["memory"]["stale_evaluator_hits"] == 0
        )
        assert changed["root_evaluator_calls"] == 1
        # Explicit static-gate partial binding scopes preserve the evaluator/
        # controller state distinction. The temporal gate requires model_gate.
        scopes = []
        for scope in ("model", "gate", "model_gate"):
            n.open("tictactoe", features=True)
            r = bounded(
                n,
                "cpu_gate156",
                R.frozen_model("tictactoe"),
                1569909,
                binding_scope=scope,
            )
            rows.append(r)
            c = r["controller156"]
            assert c["model_bound"] == (scope in ("model", "model_gate"))
            assert c["gate_bound"] == (scope in ("gate", "model_gate"))
            if c["gate_bound"]:
                assert c["gate_artifact_load_cpu_ns"] == 0
            if c["model_bound"]:
                assert r["model_load_cpu_ns"] == r["model_load_wall_ns"] == 0
            scopes.append(
                dict(
                    scope=scope,
                    model_bound=c["model_bound"],
                    gate_bound=c["gate_bound"],
                )
            )
        n.open("tictactoe", features=True)
        tiny = bounded(
            n, "cpu_trace156", R.frozen_model("tictactoe"), 1569910, cpu_budget_ns=1
        )
        rows.append(tiny)
        assert (
            tiny["stop_reason"] == "cpu_budget_root_minimum"
            and tiny["iterations"] == 0
            and tiny["evaluator_calls"] == 1
        )
        n.open("tictactoe", [0, 3, 1, 4, 2], features=True)
        assert n.state["terminal"]
        skipped = n.bind156(
            inputs / "__missing_terminal_model__",
            inputs / "__missing_terminal_gate__",
            "model_gate",
        )
        assert skipped["status"] == "skipped_terminal"
        for ordinal, arm in enumerate(ARMS):
            terminal = bounded(
                n,
                arm,
                inputs / "__missing_terminal_model__",
                1569911,
                gate_path=inputs / "__missing_terminal_gate__",
                cpu_budget_ns=1,
            )
            rows.append(terminal)
            c = terminal["controller156"]
            assert c["controller_query_index"] == ordinal
            assert (
                terminal["model_load_policy"] == "skipped_terminal"
                and terminal["evaluator_calls"] == 0
            )
            assert (
                c["memory_admit"] is None
                and not c["trace_updated"]
                and c["trace_event_index"] == 0
            )
        successes = [
            q
            for q in n.operations
            if q["request"]["cmd"] == "search" and q["response"].get("ok")
        ]
        assert len(successes) == len(rows)
    finally:
        life = n.close()
    assert life["exit_code"] == 0
    return dict(
        status="implementation_verified",
        returncode=life["exit_code"],
        native_lifetime=life,
        mechanical_search_requests=len(rows),
        failed_native_requests=len(failures),
        failure_receipts=failures,
        immutable_bytes_survive_disposable_path_change=True,
        ordinary_step_preserves_trace=True,
        ordinary_step_trace_checks=1,
        failed_bind_and_preflight_atomic=True,
        rebind_resets_trace_preserves_ordinal=True,
        evaluator_epoch_separate_from_controller_trace=True,
        partial_binding_scopes=scopes,
        tiny_CPU_root_minimum_verified=True,
        terminal_skips_model_gate_handle_and_trace=True,
        disposable_input_paths=[str(model), str(gate)],
        rows=[
            dict(
                arm=r["arm"],
                iterations=r["iterations"],
                evaluator_calls=r["evaluator_calls"],
                model_digest=r.get("model_digest"),
                controller156=r["controller156"],
            )
            for r in rows
        ],
    )


def fit_probe(R, output):
    import fit156 as F

    lane = "tictactoe"
    seed = 1565101
    actions = 9
    teachers_path = contained(R.OUT / "teachers" / f"{lane}.json", R.RUN)
    teachers = read(teachers_path)
    assert teachers["plan_sha256"] == sha(R.PLAN)
    roots = R.roots(lane, "train")
    assert len(roots) == 16
    queries = teachers["queries"]
    index = {(q["root_id"], q["arm"]): q for q in queries}
    references = {q["root_id"]: q for q in queries if q["arm"] == "reference"}
    data = R.L.tensors([index[root["id"], "G"]["target"] for root in roots], actions)
    gaps = R.gap_tensors([references[root["id"]]["proxy"] for root in roots], actions)
    init = contained(R.model(lane, seed, "init"), R.RUN)
    initial_digest = sha(init)
    rows = []
    for mode in ("P", "Q"):
        network = R.L.load_net(init, actions)
        fitdir = output / "fits" / mode
        fit = R.actual_fit(network, data, gaps, mode, fitdir)
        assert (
            fit["status"] == "completed"
            and fit["updates"] == fit["primary_optimizer_updates"] == 48
        )
        assert (
            fit["changed_parameters"] > 0
            and fit["initial_model_sha256"] == initial_digest
        )
        assert fit["source_identities"]["research_api"]["path"] == str(
            Path(R.__file__).resolve()
        )
        assert fit["source_identities"]["model_helper"]["path"] == str(
            Path(R.L.__file__).resolve()
        )
        ledger = read(fitdir / "acceptance.json")["attempts"]
        assert len(ledger) == 48
        for item in ledger:
            if item["accepted"]:
                assert item["after"]["base"] <= item["before"]["base"]
                assert item["after"]["hinge"] <= item["before"]["hinge"]
                assert item["after"]["mse"] == item["before"]["mse"]
                assert (
                    item["nonpolicy_bytes_equal"] and item["serialization_bytes_equal"]
                )
                if mode == "Q":
                    assert item["loaded_nonpolicy_bytes_equal"]
            else:
                assert item["fallback_bytes_equal"]
        archive = F.verify_archive(fit["gradient_archive"]["path"])
        for stream in ("primary", "base", "hinge"):
            assert archive["stream_steps"][stream] == list(range(1, 49))
        if mode == "P":
            assert (
                fit["extra_head_gradient_calls"] == 96
                and fit["algebraic_head_pulls"] == 0
            )
        else:
            assert (
                fit["extra_head_gradient_calls"] == 0
                and fit["algebraic_head_pulls"] == 96
            )
        final = output / "fits" / f"{mode}.bin"
        identity = R.L.write_model(final, network, actions)
        assert (
            identity["sha256"] == fit["final_model_sha256"]
            and identity["sha256"] != initial_digest
        )
        fixture = R.roots(lane, "calibration")[0]
        n = R.Native(output / "fits" / f"{mode}.native.jsonl")
        try:
            n.open(lane, fixture["history"], fixture["initial_options"], features=True)
            result = bounded(
                n,
                "cpu_fresh156",
                final,
                R.seed("restore-fit-native", mode),
                iters=1,
                logical_limit=1,
            )
            inference = R.L.check_inference(network, n.state, result)
            assert (
                result["model_digest"] == identity["native_digest"]
                and result["model_bytes"] == identity["bytes"]
            )
        finally:
            life = n.close()
        assert life["exit_code"] == 0
        record = dict(
            mode=mode,
            status="implementation_verified",
            updates=48,
            training_rows=16,
            initial_sha256=initial_digest,
            final_sha256=identity["sha256"],
            native_inference_verified=True,
            inference=inference,
            native_process=life,
            fit=fit,
            protected_guard_verified=True,
            gradient_archive_reloaded=True,
            scientific_campaign_credit=False,
        )
        save(output / "fits" / f"{mode}.restore_receipt.json", record)
        rows.append(record)
        print(
            json.dumps({"restore_probe_progress": "fit", "mode": mode, "updates": 48}),
            flush=True,
        )
    return dict(
        status="implementation_verified",
        rows=rows,
        actual_new_diagnostic_fits=2,
        source_teacher_sha256=sha(teachers_path),
        copied_init_sha256=initial_digest,
        P_Q_bitwise_trajectory_identity_claimed=False,
        scientific_campaign_rows_created=0,
        scope="Same restored G teacher, initial bytes and 48-step algorithm; separate P/Q numerical trajectories. Native reload checks both newly fitted models.",
    )


def execute(root, run, output):
    root = Path(root).resolve(strict=True)
    run = Path(run).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("fresh restore probe output required")
    output.mkdir(parents=True)
    started = time.monotonic()
    result = dict(
        schema="origin156_native_restore_probe/v1",
        restored_repo=str(root),
        restored_run=str(run),
        status="running",
        new_games=0,
        new_scientific_searches=0,
        new_scientific_fits=0,
    )
    try:
        R = load_context(root, run, output)
        sources = source_identities(R)
        R.guard(require_release=True)
        result["input_source_sha256"] = sources
        result["lane_arm_probe"] = lane_arm_probe(R, output)
        result["binding_probe"] = binding_probe(R, output)
        result["fit_probe"] = fit_probe(R, output)
        assert source_identities(R) == sources
        R.guard(require_release=True)
        result.update(
            status="implementation_verified",
            returncode=0,
            actual_successful_native_searches=207
            + result["binding_probe"]["mechanical_search_requests"]
            + 2,
            actual_new_diagnostic_fits=2,
            source_bytes_unchanged=True,
            common_context_bound_before_research_import=True,
            inherited152_default_binary_overridden=True,
            ambient_runtime=dict(
                python=sys.version,
                executable=sys.executable,
                torch=R.L.torch_runtime().__version__,
            ),
            elapsed_s=time.monotonic() - started,
        )
    except BaseException as error:
        result.update(
            status="failed",
            returncode=1,
            error=repr(error),
            traceback=traceback.format_exc(),
            elapsed_s=time.monotonic() - started,
        )
        save(output / "NATIVE_RESTORE_PROBE156.json", result)
        raise
    save(output / "NATIVE_RESTORE_PROBE156.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "returncode",
                    "actual_successful_native_searches",
                    "actual_new_diagnostic_fits",
                    "elapsed_s",
                )
            }
        ),
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    execute(a.root, a.run_dir, a.output_dir)


if __name__ == "__main__":
    main()
