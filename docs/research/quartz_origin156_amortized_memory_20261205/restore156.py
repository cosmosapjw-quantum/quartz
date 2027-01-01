"""Origin156 complete Git/CAS restore and isolated mechanical execution probes.

A final C10 receipt is successful only after all 20 manifests, their entire CAS
union, the restored native binding/trace/fit checks and all eight external routes
have actually passed. Compatible host ISA, OS libraries and a named Python
environment are ambient; no complete environment restoration is claimed.
"""

from pathlib import Path
import argparse, hashlib, json, os, re, shutil, signal, stat, subprocess, sys, tempfile, time
import common156
from common156 import BASE, BACKUP, env, read, write, sha

if not __debug__:
    raise RuntimeError("restore verification must not run with Python -O")
DOCS_RELATIVE = Path("docs/research/quartz_origin156_amortized_memory_20261205")
RUN_BASENAME = "quartz_origin156_amortized_memory_run_20261205"
PARENT_DOCS_RELATIVE = Path("docs/research/quartz_origin154_cpu_memory_20261205")
PROTOCOL_HELPER_RELATIVE = Path(
    "docs/research/quartz_origin152_adaptive_memory_20261204/external152.py"
)
LEARNING_HELPER_RELATIVE = PROTOCOL_HELPER_RELATIVE.with_name("learning152.py")
STAGES = tuple(
    [f"R{i:02d}" for i in range(1, 11)] + [f"C{i:02d}" for i in range(1, 11)]
)
GATE_RELATIVE = tuple(
    Path("gate156") / name
    for name in ("GATE156.json", "TRACE156.json", "BLIND156.json")
)


def isolated_environment():
    result = env()
    for key in list(result):
        if key.startswith(("GIT_", "QUARTZ153_", "QUARTZ155_")) or key in (
            "PYTHONHOME",
            "PYTHONPATH",
        ):
            result.pop(key)
    result.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return result


def run(*cmd, cwd=None):
    return subprocess.check_output(
        list(cmd),
        cwd=cwd,
        text=True,
        stderr=subprocess.STDOUT,
        env=isolated_environment(),
    ).strip()


def safe_relative(value):
    if not isinstance(value, str):
        raise ValueError("restore path must be a string")
    path = Path(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or str(path) != value:
        raise ValueError("unsafe/noncanonical restore path: " + value)
    return path


def regular_below(root, relative):
    root = Path(root).resolve(strict=True)
    p = root / safe_relative(str(relative))
    if (
        p.is_symlink()
        or not p.is_file()
        or not p.resolve(strict=True).is_relative_to(root)
    ):
        raise ValueError(
            "restored input escapes its root or is not regular bytes: " + str(p)
        )
    for parent in p.parents:
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError("symlink parent in restored input: " + str(p))
    return p


def backup_file(backup, name):
    if len(safe_relative(name).parts) != 1:
        raise ValueError("backup identity must name one file in the backup root")
    return regular_below(backup, name)


def _publication_rows(backup):
    rows = [
        json.loads(line)
        for line in backup_file(backup, "PUBLICATION156.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if (
        not rows
        or [r["stage"] for r in rows] != list(STAGES[: len(rows)])
        or len(rows) > 20
    ):
        raise ValueError(
            "publication156 must be the unique ordered R01..R10,C01..C10 prefix"
        )
    return rows


def _manifest(backup, publication):
    stage = publication["stage"]
    if stage not in STAGES or publication["manifest"] != "MANIFEST-" + stage + ".json":
        raise ValueError("publication manifest/stage mismatch")
    path = backup_file(backup, publication["manifest"])
    assert sha(path) == publication["manifest_sha"], (
        "published manifest identity mismatch"
    )
    m = read(path)
    for key in ("stage", "head", "tree", "bundle", "bundle_sha", "mathharness_sha"):
        assert m[key] == publication[key], ("publication mismatch", stage, key)
    assert m["base"] == BASE and publication["remote"] == m["head"]
    assert publication["data_files"] == len(m["data"])
    assert m["data_meta_schema"] == "origin156_run_file_metadata/v1"
    assert set(m["data_meta"]) == set(m["data"])
    for relative, digest in m["data"].items():
        safe_relative(relative)
        assert re.fullmatch(r"[0-9a-f]{64}", digest), "invalid CAS digest"
        metadata = m["data_meta"][relative]
        assert type(metadata["bytes"]) is int and metadata["bytes"] >= 0
        assert type(metadata["mode"]) is int and 0 <= metadata["mode"] <= 0o7777
        assert metadata["source_type"] in ("regular_file", "symlink")
        assert metadata["restore_type"] == "regular_file_from_verified_bytes"
        if metadata["source_type"] == "symlink":
            assert (
                isinstance(metadata["symlink_target"], str)
                and metadata["symlink_target"]
            )
    return path, m


def publication_manifest(backup, stage):
    rows = _publication_rows(backup)
    selected = [r for r in rows if r["stage"] == stage]
    if len(selected) != 1:
        raise ValueError("exactly one published stage required")
    path, m = _manifest(backup, selected[0])
    return path, m, selected[0]


def historical_cas_union(backup):
    """Verify all manifest/tool identities and full-hash each historical object."""
    sizes = {}
    identities = []
    tools_checked = set()
    base_identity = None
    for publication in _publication_rows(backup):
        path, m = _manifest(backup, publication)
        identity = (m["base_info_sha256"], m["base_bundle"], m["base_bundle_sha256"])
        if base_identity is None:
            base_identity = identity
        assert identity == base_identity, "historical BASE archive identity drift"
        assert set(m["restore_tools"]) == {"common156.py", "restore156.py"}
        for tool in m["restore_tools"].values():
            key = (tool["path"], tool["sha256"], tool["bytes"])
            if key not in tools_checked:
                p = regular_below(backup, tool["path"])
                assert p.stat().st_size == tool["bytes"] and sha(p) == tool["sha256"]
                tools_checked.add(key)
        for relative, digest in m["data"].items():
            size = m["data_meta"][relative]["bytes"]
            if digest in sizes:
                assert sizes[digest] == size, (
                    "same digest has inconsistent declared byte length"
                )
            sizes[digest] = size
        assert publication["cas_unique_objects_verified"] == len(sizes)
        identities.append(
            dict(
                stage=m["stage"],
                manifest=path.name,
                manifest_sha256=publication["manifest_sha"],
                data_paths=len(m["data"]),
                unique_cas_references=len(set(m["data"].values())),
            )
        )
    for index, (digest, size) in enumerate(sorted(sizes.items()), 1):
        obj = regular_below(backup, "objects/" + digest)
        assert obj.stat().st_size == size and sha(obj) == digest, (
            "historical CAS identity mismatch",
            digest,
        )
        if index % 500 == 0:
            print(
                json.dumps(
                    {
                        "restore_progress": "historical_CAS",
                        "objects_verified": index,
                        "total": len(sizes),
                    }
                ),
                flush=True,
            )
    return sizes, identities


def restore_assets(restored_run, restored_docs, manifest):
    """Check copied CAS/runtime, using historical absolute strings as metadata."""
    path = regular_below(restored_run, "external_assets/ASSET_BACKUP154.json")
    assert sha(path) == sha(
        restored_docs.parent
        / "quartz_origin154_cpu_memory_20261205/ASSET_BACKUP154.json"
    )
    assets = read(path)
    runtime = []
    verified = set()
    symlinks = []
    for original, row in assets["source_to_snapshot"].items():
        assert Path(original).is_absolute() and ".." not in Path(original).parts
        rel = row["snapshot_relative_to_run"]
        p = regular_below(restored_run, rel)
        assert (
            manifest["data"][rel] == row["sha256"] and p.stat().st_size == row["bytes"]
        )
        if row["sha256"] not in verified:
            assert sha(p) == row["sha256"]
            verified.add(row["sha256"])
        assert stat.S_IMODE(p.stat().st_mode) == 0o444
        if row.get("source_is_symlink"):
            symlinks.append(
                dict(
                    source_path=original,
                    original_target=row["source_symlink_target"],
                    restored_type="regular_file_from_verified_referent_bytes",
                    symlink_created=False,
                )
            )
    for name, entry in assets["runtime"].items():
        rel = str(
            Path("external_assets/runtime")
            / safe_relative(entry["relative_to_runtime"])
        )
        p = regular_below(restored_run, rel)
        row = assets["source_to_snapshot"][entry["source_path"]]
        assert manifest["data"][rel] == row["sha256"] and sha(p) == row["sha256"]
        assert p.stat().st_size == row["bytes"] and stat.S_IMODE(
            p.stat().st_mode
        ) == int(row["source_mode"], 8)
        runtime.append(
            dict(
                name=name, relative_to_run=rel, sha256=row["sha256"], bytes=row["bytes"]
            )
        )
    for name, entry in assets["frozen_inputs"].items():
        rel = entry["relative_to_run"]
        p = regular_below(restored_run, rel)
        row = assets["source_to_snapshot"][entry["source_path"]]
        assert manifest["data"][rel] == row["sha256"] and sha(p) == row["sha256"]
        assert p.stat().st_size == row["bytes"] and stat.S_IMODE(
            p.stat().st_mode
        ) == int(row["source_mode"], 8)
    assert len(assets["source_to_snapshot"]) == assets["totals"]["source_paths"]
    assert len(runtime) == assets["totals"]["runtime_paths"]
    for item in assets["required_named_inputs"].values():
        assert (
            item["verified"] is True
            and assets["source_to_snapshot"][item["source_path"]]["sha256"]
            == item["sha256"]
        )
    return dict(
        manifest_sha256=sha(path),
        source_paths_verified=len(assets["source_to_snapshot"]),
        unique_byte_objects=len(verified),
        runtime_paths_verified=len(runtime),
        runtime_rows=runtime,
        required_named_inputs=len(assets["required_named_inputs"]),
        frozen_inputs_verified=len(assets["frozen_inputs"]),
        symlink_provenance=symlinks,
        symlinks_created=0,
        original_paths_opened=0,
        scope="Restored RUN CAS and copied runtime only; historical absolute paths are metadata, no source-path mirror or original fallback.",
    )


def restore_probe_inputs(restored_repo, restored_run, manifest):
    root = Path(restored_repo).resolve(strict=True)
    data = Path(restored_run).resolve(strict=True)
    assert data == root.parent / RUN_BASENAME, (
        "restored RUN does not match copied156 module layout"
    )
    code = {}
    for relative in (
        DOCS_RELATIVE / "external156.py",
        DOCS_RELATIVE / "asset_snapshot156.py",
        DOCS_RELATIVE / "common156.py",
        DOCS_RELATIVE / "research156.py",
        DOCS_RELATIVE / "restore_probe156.py",
        DOCS_RELATIVE / "fit156.py",
        DOCS_RELATIVE / "gate156.py",
        DOCS_RELATIVE / "PLAN156.json",
        DOCS_RELATIVE / "FROZEN_MODELS156.json",
        PARENT_DOCS_RELATIVE / "asset_snapshot154.py",
        PROTOCOL_HELPER_RELATIVE,
        LEARNING_HELPER_RELATIVE,
    ):
        p = regular_below(root, str(relative))
        code[str(relative)] = sha(p)
    plan = read(root / DOCS_RELATIVE / "PLAN156.json")
    lanes = plan["lanes"]
    assert len(lanes) == len(set(lanes)) == 23
    required = [
        Path("mcts_demo156"),
        *GATE_RELATIVE,
        Path("learning156/PANEL156.json"),
        Path("budget156/CALIBRATION156.json"),
        Path("external_assets/ASSET_BACKUP154.json"),
        Path("learning156/teachers/tictactoe.json"),
        Path("learning156/models/tictactoe/1565101/init.bin"),
    ]
    required += [
        Path(folder) / (lane + ".bin")
        for lane in lanes
        for folder in ("frozen_models", "epoch_models")
    ]
    run_files = {}
    for relative in required:
        key = str(relative)
        p = regular_below(data, key)
        meta = manifest["data_meta"][key]
        assert sha(p) == manifest["data"][key] and p.stat().st_size == meta["bytes"]
        assert stat.S_IMODE(p.stat().st_mode) == meta["mode"]
        run_files[key] = manifest["data"][key]
    assert os.access(data / "mcts_demo156", os.X_OK)
    return dict(code_files=code, run_files=run_files, lanes=lanes)


def _run_probe(command, root, output, backup, stage, kind, timeout):
    """Retain success/failure process bytes and generated artifacts before cleanup."""
    attempt = (
        backup / "restore_probe_artifacts" / stage / (kind + "-" + str(time.time_ns()))
    )
    attempt.mkdir(parents=True, exist_ok=False)
    process = None
    stdout = stderr = ""
    failure = None
    timed_out = False
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            command,
            cwd=root,
            env=isolated_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate(timeout=10)
    except BaseException as error:
        failure = repr(error)
    finally:
        (attempt / "stdout.log").write_text(stdout)
        (attempt / "stderr.log").write_text(stderr)
        process_receipt = dict(
            command=command,
            exit_code=process.returncode if process else None,
            timed_out=timed_out,
            failure=failure,
            wall_s=time.monotonic() - started,
        )
        write(attempt / "process.json", process_receipt)
        if output.exists():
            shutil.copytree(output, attempt / "runtime")
    artifacts = {
        str(p.relative_to(backup)): dict(sha256=sha(p), bytes=p.stat().st_size)
        for p in attempt.rglob("*")
        if p.is_file()
    }
    assert all(not p.is_symlink() for p in attempt.rglob("*"))
    return process_receipt, artifacts, attempt


def validate_native_receipt(receipt, root, data):
    root = Path(root).resolve(strict=True)
    data = Path(data).resolve(strict=True)
    assert receipt["schema"] == "origin156_native_restore_probe/v1"
    assert receipt["status"] == "implementation_verified" and receipt["returncode"] == 0
    assert receipt["restored_repo"] == str(root) and receipt["restored_run"] == str(
        data
    )
    source_names = (
        DOCS_RELATIVE / "research156.py",
        LEARNING_HELPER_RELATIVE,
        DOCS_RELATIVE / "common156.py",
        DOCS_RELATIVE / "fit156.py",
        DOCS_RELATIVE / "gate156.py",
        DOCS_RELATIVE / "restore_probe156.py",
    )
    assert receipt["input_source_sha256"] == {
        str(p): sha(regular_below(root, str(p))) for p in source_names
    }
    assert (
        receipt["source_bytes_unchanged"] is True
        and receipt["common_context_bound_before_research_import"] is True
    )
    assert receipt["inherited152_default_binary_overridden"] is True
    plan = read(root / DOCS_RELATIVE / "PLAN156.json")
    contract = read(root / DOCS_RELATIVE / "EXECUTION_CONTRACT156.json")
    arms = set(contract["native"]["arms"].values()) | set(
        contract["native"]["forced_paid"]
    )
    lane = receipt["lane_arm_probe"]
    rows = lane["rows"]
    assert (
        lane["status"] == "implementation_verified"
        and lane["lane_count"] == 23
        and lane["arm_count"] == 9
    )
    assert set(lane["lanes"]) == set(plan["lanes"]) and set(lane["arms"]) == arms
    assert lane["query_count"] == len(rows) == 207
    assert {(r["lane"], r["arm"]) for r in rows} == {
        (l, a) for l in plan["lanes"] for a in arms
    }
    for r in rows:
        assert (
            r["iterations"] == 4
            and type(r["binding_id"]) is int
            and r["binding_id"] > 0
        )
        assert r["evaluator_calls"] >= 1
        for field in ("policy_max_abs_error", "value_abs_error"):
            value = r["inference"][field]
            assert isinstance(value, (int, float)) and 0 <= value <= 2e-5
    assert len(lane["native_lifetimes"]) == 23
    assert {r["lane"] for r in lane["native_lifetimes"]} == set(plan["lanes"])
    assert all(r["exit_code"] == 0 for r in lane["native_lifetimes"])
    binding = receipt["binding_probe"]
    assert binding["status"] == "implementation_verified" and binding["returncode"] == 0
    for field in (
        "immutable_bytes_survive_disposable_path_change",
        "ordinary_step_preserves_trace",
        "failed_bind_and_preflight_atomic",
        "rebind_resets_trace_preserves_ordinal",
        "evaluator_epoch_separate_from_controller_trace",
        "tiny_CPU_root_minimum_verified",
        "terminal_skips_model_gate_handle_and_trace",
    ):
        assert binding[field] is True
    assert binding["mechanical_search_requests"] == len(binding["rows"])
    assert (
        type(binding["ordinary_step_trace_checks"]) is int
        and binding["ordinary_step_trace_checks"] >= 1
    )
    assert binding["failed_native_requests"] == len(binding["failure_receipts"]) >= 5
    assert all(r.get("ok") is False for r in binding["failure_receipts"])
    fits = receipt["fit_probe"]
    assert fits["status"] == "implementation_verified" and len(fits["rows"]) == 2
    assert {r["mode"] for r in fits["rows"]} == {"P", "Q"} and fits[
        "actual_new_diagnostic_fits"
    ] == 2
    for r in fits["rows"]:
        assert r["updates"] == 48 and r["native_inference_verified"] is True
        assert (
            r["native_process"]["exit_code"] == 0
            and r["initial_sha256"] != r["final_sha256"]
        )
        fit = r["fit"]
        assert (
            fit["status"] == "completed"
            and fit["updates"] == fit["primary_optimizer_updates"] == 48
        )
        assert (
            fit["changed_parameters"] > 0
            and r["gradient_archive_reloaded"] is True
            and r["protected_guard_verified"] is True
        )
        expected = (96, 0) if r["mode"] == "P" else (0, 96)
        assert (
            fit["extra_head_gradient_calls"],
            fit["algebraic_head_pulls"],
        ) == expected
        for field in ("policy_max_abs_error", "value_abs_error"):
            value = r["inference"][field]
            assert isinstance(value, (int, float)) and 0 <= value <= 2e-5
    assert (
        receipt["actual_successful_native_searches"]
        == 207 + binding["mechanical_search_requests"] + 2
    )
    assert receipt["actual_new_diagnostic_fits"] == 2
    assert (
        receipt["new_games"]
        == receipt["new_scientific_searches"]
        == receipt["new_scientific_fits"]
        == 0
    )


def native_restore_probe(root, data, backup, stage):
    docs = root / DOCS_RELATIVE
    output = root.parent / "native_restore_probe"
    assert not output.exists()
    python = Path(sys.executable).parent.resolve() / Path(sys.executable).name
    command = [
        str(python),
        "-B",
        str(docs / "restore_probe156.py"),
        "--root",
        str(root),
        "--run-dir",
        str(data),
        "--output-dir",
        str(output),
    ]
    proc, artifacts, attempt = _run_probe(
        command, root, output, backup, stage, "native", 600
    )
    assert (
        proc["failure"] is None and not proc["timed_out"] and proc["exit_code"] == 0
    ), ("native/fit restore failed", str(attempt))
    receipt = read(output / "NATIVE_RESTORE_PROBE156.json")
    validate_native_receipt(receipt, root, data)
    return dict(
        status="implementation_verified",
        returncode=0,
        command=command,
        receipt=receipt,
        receipt_sha256=sha(output / "NATIVE_RESTORE_PROBE156.json"),
        artifacts=artifacts,
        scope="Actual copied native binding/trace work and new diagnostic P/Q48 fits; no scientific campaign credit.",
    )


def validate_external_receipt(receipt, restored_repo, restored_run):
    """Reconcile the copied adapter's identities, routes and actual work counts."""
    root, data = restored_repo.resolve(strict=True), restored_run.resolve(strict=True)
    docs = root / DOCS_RELATIVE
    assert receipt["schema"] == "origin156_relocated_external_runtime_probe/v1"
    assert receipt["status"] == "IMPLEMENTATION_VERIFIED"
    assert receipt["restored_repo"] == str(root) and receipt["restored_run"] == str(
        data
    )
    assert receipt["runtime_root"] == str(data / "external_assets/runtime")
    identities = {
        "native_rule_binary_sha256": data / "mcts_demo156",
        "asset_manifest_sha256": data / "external_assets/ASSET_BACKUP154.json",
        "code_sha256": docs / "asset_snapshot156.py",
        "helper_sha256": root / PROTOCOL_HELPER_RELATIVE,
        "inherited_asset_resolver_sha256": root
        / PARENT_DOCS_RELATIVE
        / "asset_snapshot154.py",
        "panel_sha256": data / "learning156/PANEL156.json",
    }
    for field, path in identities.items():
        assert receipt[field] == sha(path), ("copied external identity mismatch", field)
    assets = read(identities["asset_manifest_sha256"])
    assert set(receipt["runtime_paths"]) == set(assets["runtime"]), (
        "runtime map coverage mismatch"
    )
    for name, entry in assets["runtime"].items():
        target = (
            data
            / "external_assets/runtime"
            / safe_relative(entry["relative_to_runtime"])
        )
        assert receipt["runtime_paths"][name] == str(target), (
            "runtime path mismatch",
            name,
        )
        assert (
            target.is_file()
            and not target.is_symlink()
            and target.resolve().is_relative_to(data)
        )
        source = assets["source_to_snapshot"][entry["source_path"]]
        assert (
            sha(target) == source["sha256"] and target.stat().st_size == source["bytes"]
        )
        assert stat.S_IMODE(target.stat().st_mode) == int(source["source_mode"], 8)
    assert receipt["pyspiel_path"] == receipt["runtime_paths"]["pyspiel"]
    assert receipt["pyspiel_sha256"] == sha(Path(receipt["pyspiel_path"]))
    expected = {
        ("Stockfish", "chess"),
        ("GNU Go", "go5_cn"),
        ("Rapfi", "gomoku9"),
        ("Pons", "gravity_connect4"),
        ("OpenSpiel", "tictactoe"),
        ("NN7_X1_policy", "gomoku7"),
        ("Rapfi_NNUE_policy", "rapfi15"),
        ("MoHex", "hex5"),
    }
    rows = receipt["rows"]
    assert len(rows) == receipt["route_count"] == 8
    assert {(row["engine"], row["lane"]) for row in rows} == expected
    for row in rows:
        assert row["status"] == "IMPLEMENTATION_VERIFIED"
        assert row["new_games"] == row["new_native_searches"] == 0
        decisions = 2 if row["engine"] == "MoHex" else 1
        assert (
            row["engine_decision_attempts"]
            == row["answered_engine_decisions"]
            == decisions
        )
        if row["engine"] == "MoHex":
            assert row["exitcodes"] == [0, 0] and row["ordinary_uct_completed"] is True
        else:
            assert row["native_exitcode"] == 0
            if row["engine"] != "OpenSpiel":
                assert row["external_exitcode"] == 0
    assert (
        receipt["actual_engine_decision_attempts"]
        == sum(row["engine_decision_attempts"] for row in rows)
        == 9
    )
    assert (
        receipt["answered_engine_decisions"]
        == sum(row["answered_engine_decisions"] for row in rows)
        == 9
    )
    assert receipt["new_games"] == receipt["new_native_searches"] == 0


def external_restore_probe(restored_repo, restored_run, backup, stage):
    """Execute the copied adapter in a fresh interpreter with copied inputs."""
    docs = restored_repo / DOCS_RELATIVE
    output = restored_repo.parent / "external_restore_probe"
    assert not output.exists()
    # Resolve directory symlinks while retaining the venv executable name:
    # resolving the executable itself would discard its site-package context.
    ambient_python = Path(sys.executable).parent.resolve() / Path(sys.executable).name
    command = [
        str(ambient_python),
        "-B",
        str(docs / "external156.py"),
        "--restore-probe",
        "--root",
        str(restored_repo),
        "--run-dir",
        str(restored_run),
        "--output-dir",
        str(output),
        "--ambient-python",
        str(ambient_python),
    ]
    probe_env = isolated_environment()
    receipt_path = output / "RUNTIME_PROBE156.json"
    # Retain diagnostic bytes even on a failed external execution. They do not
    # become scientific game or training samples.
    attempt = backup / "restore_probe_artifacts" / stage / str(time.time_ns())
    attempt.mkdir(parents=True, exist_ok=False)
    process = None
    stdout = stderr = ""
    timed_out = False
    failure = None
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            command,
            cwd=restored_repo,
            env=probe_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=300)
        except subprocess.TimeoutExpired:
            timed_out = True
            # Every probe child belongs to this newly created process group.
            # Kill the group, then collect buffered evidence before temp cleanup.
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate(timeout=10)
    except Exception as error:
        failure = repr(error)
    finally:
        (attempt / "stdout.log").write_text(stdout)
        (attempt / "stderr.log").write_text(stderr)
        write(
            attempt / "process.json",
            {
                "command": command,
                "exit_code": process.returncode if process is not None else None,
                "timed_out": timed_out,
                "failure": failure,
                "wall_s": time.monotonic() - started,
            },
        )
        if output.exists():
            shutil.copytree(output, attempt / "runtime")
    assert (
        process is not None
        and failure is None
        and not timed_out
        and process.returncode == 0
    ), ("restored external probe failed", str(attempt), failure, stderr[-2000:])
    receipt = read(receipt_path)
    validate_external_receipt(receipt, restored_repo, restored_run)
    artifacts = {
        str(p.relative_to(backup)): {"sha256": sha(p), "bytes": p.stat().st_size}
        for p in attempt.rglob("*")
        if p.is_file()
    }
    assert artifacts and all(not p.is_symlink() for p in attempt.rglob("*"))
    return {
        "status": "implementation_verified",
        "command": command,
        "exit_code": process.returncode,
        "receipt_sha256": sha(receipt_path),
        "receipt": receipt,
        "artifacts": artifacts,
        "scope": "Fresh interpreter reads the restored Git adapter, restored RUN binary/models/engine data only. Compatible host ISA, OS libraries and the named ambient Python environment remain prerequisites.",
    }


def restore(stage, backup_dir=None, scratch_dir=None, runtime_probes=False):
    started = time.monotonic()
    backup = Path(backup_dir or BACKUP).resolve(strict=True)
    scratch = (
        Path(scratch_dir).resolve(strict=True) if scratch_dir is not None else None
    )
    assert backup.is_dir() and (scratch is None or scratch.is_dir())
    mp, m, publication = publication_manifest(backup, stage)
    execute_runtime = stage == "C10" or runtime_probes
    if stage == "C10":
        assert [r["stage"] for r in _publication_rows(backup)] == list(STAGES)
    for name, source in (
        ("restore156.py", Path(__file__)),
        ("common156.py", Path(common156.__file__)),
    ):
        assert sha(source) == m["restore_tools"][name]["sha256"], (
            "executed restore helper differs from selected publication",
            name,
        )
    sizes, history = historical_cas_union(backup)
    current = set(m["data"].values())
    assert current <= set(sizes)
    bundle = backup_file(backup, m["bundle"])
    assert sha(bundle) == m["bundle_sha"]
    basepath = backup_file(backup, "BASE156.json")
    assert sha(basepath) == m["base_info_sha256"]
    base = read(basepath)
    bp = backup_file(backup, Path(base["path"]).name)
    assert bp.name == m["base_bundle"] and base["base"] == BASE
    assert (
        sha(bp) == base["sha256"] == m["base_bundle_sha256"]
        and bp.stat().st_size == base["bytes"]
    )
    progress = dict(
        stage=stage,
        head=m["head"],
        tree=m["tree"],
        manifest_sha256=sha(mp),
        bundle_sha256=m["bundle_sha"],
        publication=publication,
        backup_directory_used=str(backup),
        required_base=BASE,
        base_info_sha256=sha(basepath),
        base_bundle_sha256=base["sha256"],
        base_bundle_bytes=base["bytes"],
        cas_objects_checked=len(sizes),
        current_unique_cas_objects=len(current),
        historical_only_cas_objects_verified=len(set(sizes) - current),
        historical_union_unique_bytes=sum(sizes.values()),
        historical_manifest_identities=history,
        mathharness_sha256=m["mathharness_sha"],
    )
    try:
        with tempfile.TemporaryDirectory(
            prefix="quartz156-restore-", dir=scratch
        ) as temporary:
            tmp = Path(temporary)
            root = tmp / "repo"
            root.mkdir()
            run("git", "init", "-q", str(root), cwd=root)
            run("git", "bundle", "verify", str(bp), cwd=root)
            run("git", "fetch", "--no-tags", str(bp), base["source_ref"], cwd=root)
            run("git", "update-ref", "refs/heads/base", BASE, cwd=root)
            run("git", "bundle", "verify", str(bundle), cwd=root)
            run("git", "fetch", "--no-tags", str(bundle), "HEAD", cwd=root)
            run("git", "checkout", "--detach", "--force", "FETCH_HEAD", cwd=root)
            assert run("git", "rev-parse", "HEAD", cwd=root) == m["head"]
            assert run("git", "rev-parse", "HEAD^{tree}", cwd=root) == m["tree"]
            assert not (root / ".git/objects/info/alternates").exists()
            run("git", "fsck", "--connectivity-only", "--no-reflogs", cwd=root)
            docs = root / DOCS_RELATIVE
            assert sha(docs / "MATHHARNESS156.json") == m["mathharness_sha"]
            data = tmp / RUN_BASENAME
            data.mkdir()
            symlinks = []
            for index, (relative, digest) in enumerate(m["data"].items(), 1):
                target = data / safe_relative(relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(backup / "objects" / digest, target)
                meta = m["data_meta"][relative]
                assert sha(target) == digest and target.stat().st_size == meta["bytes"]
                target.chmod(meta["mode"])
                assert (
                    stat.S_IMODE(target.stat().st_mode) == meta["mode"]
                    and not target.is_symlink()
                )
                if meta["source_type"] == "symlink":
                    symlinks.append(
                        dict(
                            path=relative,
                            original_target=meta["symlink_target"],
                            symlink_created=False,
                        )
                    )
                if index % 500 == 0:
                    print(
                        json.dumps(
                            {
                                "restore_progress": "materialized",
                                "paths": index,
                                "total": len(m["data"]),
                            }
                        ),
                        flush=True,
                    )
            progress.update(
                data_paths_restored=len(m["data"]),
                data_file_modes_and_sizes_verified=len(m["data"]),
                unique_data_bytes=sum(sizes[x] for x in current),
                run_symlink_provenance=symlinks,
            )
            if execute_runtime:
                inputs = restore_probe_inputs(root, data, m)
                progress["asset_restore"] = restore_assets(data, docs, m)
                release = read(docs / "RELEASE156.json")
                assert (
                    release["binary_sha256"] == m["data"]["mcts_demo156"]
                    and release["scientific_data"]
                )
                progress["native_restore_probe"] = native_restore_probe(
                    root, data, backup, stage
                )
                progress["external_restore_probe"] = external_restore_probe(
                    root, data, backup, stage
                )
                assert restore_probe_inputs(root, data, m) == inputs, (
                    "restored probe inputs changed"
                )
                progress["probe_input_identities"] = inputs
                # Mechanical tests write only their own generated outputs, never checkpoint inputs.
                for relative, digest in m["data"].items():
                    target = regular_below(data, relative)
                    meta = m["data_meta"][relative]
                    assert (
                        sha(target) == digest and target.stat().st_size == meta["bytes"]
                    )
                    assert stat.S_IMODE(target.stat().st_mode) == meta["mode"]
                progress["post_probe_all_restored_files_verified"] = len(m["data"])
            run("git", "diff", "--exit-code", "HEAD", "--", cwd=root)
            progress.update(
                status="implementation_verified"
                if execute_runtime
                else "code_data_verified",
                runtime_probe="actual_native_binding_trace_P_Q_fits_and_eight_external_routes"
                if execute_runtime
                else "not_requested_at_nonfinal_stage",
                code_source_files_modified=False,
                restored_run_layout="repo.parent/" + RUN_BASENAME,
                original_asset_paths_opened=False,
                new_scientific_games=0,
                new_scientific_fits=0,
                base_source="Verified full base plus cumulative delta from supplied backup; no network/live Git/alternates",
                environment_scope="Named ambient CPython/Torch/NumPy, compatible CPU ISA and ordinary OS shared libraries; not a full environment image.",
            )
    except BaseException as error:
        progress.update(
            status="failed", error=repr(error), elapsed_s=time.monotonic() - started
        )
        write(backup / ("READBACK-" + stage + ".json"), progress)
        raise
    progress["elapsed_s"] = time.monotonic() - started
    write(backup / ("READBACK-" + stage + ".json"), progress)
    print(
        json.dumps(
            {
                k: progress[k]
                for k in (
                    "status",
                    "stage",
                    "head",
                    "cas_objects_checked",
                    "data_paths_restored",
                    "elapsed_s",
                )
            }
        ),
        flush=True,
    )
    return progress


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument("--scratch-dir", type=Path)
    parser.add_argument(
        "--runtime-probes",
        action="store_true",
        help="Run actual restored probes before C10 as well; C10 always requires them",
    )
    args = parser.parse_args(argv)
    restore(args.stage, args.backup_dir, args.scratch_dir, args.runtime_probes)


if __name__ == "__main__":
    main()
