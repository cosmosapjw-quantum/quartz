"""Verify a portable Origin155 Git/CAS backup in an isolated temporary tree.

This is a scoped code/data restore, not a complete OS or virtual-environment
image. The copied native executable gets 25 bounded mechanical queries using
the copied, SHA-bound fitted P155 model and gates; these are not campaign games.
"""

import argparse
import json
import math
import os
import re
import select
import signal
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import common155
from common155 import BACKUP, BASE, env, read, write, sha

DOCS_RELATIVE = Path("docs/research/quartz_origin155_causal_memory_20261205")
RUN_BASENAME = "quartz_origin155_causal_memory_run_20261205"
P_MODEL_RELATIVE = Path("learning155/models/tictactoe/1555101/P.bin")
GATE_RELATIVE = {
    "G": Path("gate155/GATE155.json"),
    "C": Path("gate155/BLIND155.json"),
    "zero_fixture": Path("gate155/FIXTURE155.json"),
}
PARENT_DOCS_RELATIVE = Path("docs/research/quartz_origin154_cpu_memory_20261205")
PROTOCOL_HELPER_RELATIVE = Path(
    "docs/research/quartz_origin152_adaptive_memory_20261204/external152.py"
)


def isolated_environment():
    result = env()
    # A caller's object-directory/alternates configuration must not make an
    # apparently fresh Git repository borrow the live repository's objects.
    for key in list(result):
        if key.startswith("GIT_") or key in ("PYTHONHOME", "PYTHONPATH"):
            result.pop(key)
    result.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
        PYTHONNOUSERSITE="1",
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
    path = Path(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or str(path) != value:
        raise ValueError("unsafe/noncanonical restore path: " + str(value))
    return path


def backup_file(backup, name):
    path = safe_relative(name)
    if len(path.parts) != 1:
        raise ValueError("backup identity must name a file in the backup root")
    result = backup / path
    if result.is_symlink() or not result.is_file():
        raise ValueError("backup file must be local regular bytes: " + str(result))
    return result


def publication_manifest(backup, stage):
    if re.fullmatch(r"[RC]\d{2}", stage) is None:
        raise ValueError("invalid checkpoint stage")
    ledger_path = backup_file(backup, "PUBLICATION155.jsonl")
    rows = [
        json.loads(line)
        for line in ledger_path.read_text().splitlines()
        if line.strip()
    ]
    rows = [row for row in rows if row.get("stage") == stage]
    if len(rows) != 1:
        raise ValueError("exactly one publication receipt required for " + stage)
    publication = rows[0]
    if publication["manifest"] != "MANIFEST-" + stage + ".json":
        raise ValueError("publication manifest filename/stage mismatch")
    path = backup_file(backup, publication["manifest"])
    assert sha(path) == publication["manifest_sha"], (
        "published manifest identity mismatch"
    )
    manifest = read(path)
    for key in ("stage", "head", "tree", "bundle", "bundle_sha", "mathharness_sha"):
        assert manifest[key] == publication[key], ("publication mismatch", key)
    assert manifest["stage"] == stage and manifest["base"] == BASE
    assert publication["remote"] == manifest["head"]
    assert publication["data_files"] == len(manifest["data"])
    if manifest.get("data_meta_schema") != "origin155_run_file_metadata/v1":
        raise ValueError(
            "this checkpoint predates per-file metadata; it cannot prove executable/mode restoration"
        )
    assert set(manifest["data_meta"]) == set(manifest["data"]), (
        "file metadata coverage mismatch"
    )
    for rel, metadata in manifest["data_meta"].items():
        safe_relative(rel)
        assert type(metadata["bytes"]) is int and metadata["bytes"] >= 0
        assert type(metadata["mode"]) is int and 0 <= metadata["mode"] <= 0o7777
        assert metadata["source_type"] in ("regular_file", "symlink")
        assert metadata["restore_type"] == "regular_file_from_verified_bytes"
        if metadata["source_type"] == "symlink":
            assert (
                isinstance(metadata["symlink_target"], str)
                and metadata["symlink_target"]
            )
    return path, manifest, publication


def historical_cas_union(backup):
    """Verify every retained publication manifest and collect all CAS versions."""
    rows = [
        json.loads(line)
        for line in backup_file(backup, "PUBLICATION155.jsonl").read_text().splitlines()
        if line.strip()
    ]
    stages = set()
    objects = set()
    identities = []
    for publication in rows:
        stage = publication["stage"]
        assert stage not in stages, "duplicate historical publication stage"
        stages.add(stage)
        assert publication["manifest"] == "MANIFEST-" + stage + ".json"
        path = backup_file(backup, publication["manifest"])
        assert sha(path) == publication["manifest_sha"], (
            "historical manifest identity mismatch",
            stage,
        )
        manifest = read(path)
        for key in ("stage", "head", "tree", "bundle", "bundle_sha", "mathharness_sha"):
            assert manifest[key] == publication[key], (
                "historical publication mismatch",
                stage,
                key,
            )
        assert manifest["base"] == BASE and publication["remote"] == manifest["head"]
        assert publication["data_files"] == len(manifest["data"])
        digests = set(manifest["data"].values())
        assert all(re.fullmatch(r"[0-9a-f]{64}", value) for value in digests)
        objects.update(digests)
        identities.append(
            dict(
                stage=stage,
                manifest=path.name,
                manifest_sha256=publication["manifest_sha"],
                data_paths=len(manifest["data"]),
                unique_cas_references=len(digests),
            )
        )
    return objects, identities


def restore_assets(restored_run, restored_docs, manifest, mirror):
    """Materialize only inside a fresh mirror; original symlinks stay metadata."""
    asset_path = restored_run / "external_assets/ASSET_BACKUP154.json"
    assert sha(asset_path) == sha(
        restored_docs.parent
        / "quartz_origin154_cpu_memory_20261205/ASSET_BACKUP154.json"
    )
    assets = read(asset_path)
    rows = []
    symlinks = []
    for original, row in sorted(assets["source_to_snapshot"].items()):
        source_path = Path(original)
        if not source_path.is_absolute() or ".." in source_path.parts:
            raise ValueError("invalid original asset path")
        relative = safe_relative(row["snapshot_relative_to_run"])
        assert manifest["data"].get(str(relative)) == row["sha256"], (
            "asset absent from stage CAS map",
            original,
        )
        source = restored_run / relative
        assert source.is_file() and not source.is_symlink()
        assert sha(source) == row["sha256"] and source.stat().st_size == row["bytes"]
        target = mirror / Path(*source_path.parts[1:])
        assert target.is_relative_to(mirror)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        assert sha(target) == row["sha256"] and target.stat().st_size == row["bytes"]
        mode = int(row["source_mode"], 8)
        assert 0 <= mode <= 0o7777
        target.chmod(mode)
        assert stat.S_IMODE(target.stat().st_mode) == mode and not target.is_symlink()
        rows.append(
            dict(
                source_path=original,
                mirror_relative_path=str(target.relative_to(mirror)),
                sha256=row["sha256"],
                bytes=row["bytes"],
                mode=mode,
            )
        )
        if row["source_is_symlink"]:
            symlinks.append(
                dict(
                    source_path=original,
                    original_target=row["source_symlink_target"],
                    original_resolved_path=row["resolved_source_path"],
                    restored_type="regular_file_from_verified_referent_bytes",
                    symlink_created=False,
                )
            )
    assert len(rows) == assets["totals"]["source_paths"]
    for name, row in assets["required_named_inputs"].items():
        recorded = assets["source_to_snapshot"][row["source_path"]]
        assert recorded["sha256"] == row["sha256"] and row["verified"] is True, name
    runtime_rows = []
    for name, entry in sorted(assets["runtime"].items()):
        relative = Path("external_assets/runtime") / safe_relative(
            entry["relative_to_runtime"]
        )
        row = assets["source_to_snapshot"][entry["source_path"]]
        target = restored_run / relative
        assert manifest["data"].get(str(relative)) == row["sha256"], (
            "runtime absent from CAS map",
            name,
        )
        assert target.is_file() and not target.is_symlink()
        assert sha(target) == row["sha256"] and target.stat().st_size == row["bytes"]
        mode = int(row["source_mode"], 8)
        assert stat.S_IMODE(target.stat().st_mode) == mode
        runtime_rows.append(
            dict(
                name=name,
                relative_to_run=str(relative),
                sha256=row["sha256"],
                bytes=row["bytes"],
                mode=mode,
            )
        )
    assert len(runtime_rows) == assets["totals"]["runtime_paths"]
    return dict(
        manifest_sha256=sha(asset_path),
        source_paths_materialized=len(rows),
        unique_byte_objects=assets["totals"]["unique_objects"],
        required_named_inputs=len(assets["required_named_inputs"]),
        registry_entries=assets["totals"]["frozen_registry_entries"],
        rows=rows,
        runtime_paths_verified=len(runtime_rows),
        runtime_rows=runtime_rows,
        symlink_provenance=symlinks,
        symlinks_created=0,
        relocation_scope="Isolated source-path mirror plus copied runtime files; original symlink targets are never followed or recreated. Actual external probes are reported separately.",
        environment_scope="Ordinary OS shared libraries and whole Python environments remain explicit external requirements.",
    )


def restore_probe_inputs(restored_repo, restored_run, manifest):
    """Bind copied inputs before probes, without importing a live research driver."""
    root = restored_repo.resolve(strict=True)
    data = restored_run.resolve(strict=True)
    assert data == root.parent / RUN_BASENAME, (
        "restored RUN does not match copied155 module layout"
    )
    docs = root / DOCS_RELATIVE
    assert (
        docs.is_dir() and not docs.is_symlink() and docs.resolve().is_relative_to(root)
    )
    code_files = {}
    for relative in (
        DOCS_RELATIVE / "external155.py",
        DOCS_RELATIVE / "asset_snapshot155.py",
        DOCS_RELATIVE / "common155.py",
        PARENT_DOCS_RELATIVE / "asset_snapshot154.py",
        PROTOCOL_HELPER_RELATIVE,
    ):
        path = root / relative
        assert (
            path.is_file()
            and not path.is_symlink()
            and path.resolve().is_relative_to(root)
        ), relative
        code_files[str(relative)] = sha(path)
    run_files = {}
    for relative in (
        Path("mcts_demo155"),
        P_MODEL_RELATIVE,
        *GATE_RELATIVE.values(),
        Path("learning155/PANEL155.json"),
        Path("external_assets/ASSET_BACKUP154.json"),
    ):
        key = str(relative)
        path = data / relative
        assert (
            path.is_file()
            and not path.is_symlink()
            and path.resolve().is_relative_to(data)
        ), key
        assert sha(path) == manifest["data"][key], (
            "copied probe input identity mismatch",
            key,
        )
        metadata = manifest["data_meta"][key]
        assert path.stat().st_size == metadata["bytes"], (
            "copied probe input size mismatch",
            key,
        )
        assert stat.S_IMODE(path.stat().st_mode) == metadata["mode"], (
            "copied probe input mode mismatch",
            key,
        )
        run_files[key] = manifest["data"][key]
    assert os.access(data / "mcts_demo155", os.X_OK), "copied binary is not executable"
    return dict(code_files=code_files, run_files=run_files)


def native_restore_probe(
    binary, restored_repo, restored_run, expected_sha, model_sha, gate_shas
):
    """Run copied155 binary/model only; actual bounded queries, no campaign games."""
    assert binary.is_file() and not binary.is_symlink() and sha(binary) == expected_sha
    assert os.access(binary, os.X_OK)
    model = restored_run / P_MODEL_RELATIVE
    assert model.is_file() and not model.is_symlink() and sha(model) == model_sha
    raw = model.read_bytes()
    assert raw[:8] == b"QZ139MLP"
    fnv = 0xCBF29CE484222325
    for byte in raw:
        fnv = ((fnv ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    model_fnv = format(fnv, "016x")
    gate_identities = {}
    assert set(gate_shas) == set(GATE_RELATIVE)
    for name, relative in GATE_RELATIVE.items():
        path = restored_run / relative
        assert path.is_file() and not path.is_symlink() and sha(path) == gate_shas[name]
        data = path.read_bytes()
        gate_fnv = 0xCBF29CE484222325
        for byte in data:
            gate_fnv = ((gate_fnv ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        gate_identities[str(path)] = dict(
            relative_path=str(relative),
            sha256=gate_shas[name],
            bytes=len(data),
            fnv1a64=format(gate_fnv, "016x"),
        )
    missing = restored_run / "__absent_terminal_model__.bin"
    assert not missing.exists()
    process = subprocess.Popen(
        [str(binary), "--state152"],
        cwd=restored_repo,
        env=isolated_environment(),
        bufsize=0,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    transcript = []
    deadline = time.monotonic() + 45
    buffer = b""
    searches = []
    indices = {}

    def request(payload):
        nonlocal buffer
        process.stdin.write(
            (json.dumps(payload, separators=(",", ":")) + "\n").encode()
        )
        process.stdin.flush()
        while b"\n" not in buffer:
            remaining = deadline - time.monotonic()
            if (
                remaining <= 0
                or not select.select([process.stdout], [], [], remaining)[0]
            ):
                raise TimeoutError("restored native deadline")
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError("restored native ended before response")
            buffer += chunk
            if len(buffer) > 2 * 1024 * 1024:
                raise RuntimeError("bounded restore reply exceeded size")
        line, buffer = buffer.split(b"\n", 1)
        result = json.loads(line)
        transcript.append({"request": payload, "response": result})
        assert result.get("ok") is True, result
        return result

    def search(
        state, arm, cap=64, logical=4, budget=10**12, gate_file=None, model_path=model
    ):
        payload = dict(
            cmd="search",
            session_id=state["session_id"],
            state_version=state["state_version"],
            arm=arm,
            iters=cap,
            logical_limit=logical,
            cpu_budget_ns=budget,
            seed=1559903,
            include_root_action_scores=True,
            model_path=str(model_path),
        )
        if arm in (
            "cpu_gate155",
            "cpu_blind155",
            "cpu_gate_bypass155",
            "cpu_gate_memory155",
        ):
            payload["gate_path"] = str(
                gate_file
                or restored_run
                / "gate155"
                / ("BLIND155.json" if arm == "cpu_blind155" else "GATE155.json")
            )
        result = request(payload)
        for k in (
            "config",
            "history",
            "current_player",
            "terminal",
            "legal",
            "state_version",
        ):
            assert result[k] == state[k], k
        r = result["search"]
        searches.append(r)
        ctl = r["controller155"]
        ix = indices.get(state["session_id"], 0)
        assert (
            ctl["controller_query_index"] == ix
            and ctl["controller_next_query_index"] == ix + 1
        )
        indices[state["session_id"]] = ix + 1
        if state["terminal"]:
            assert ctl["memory_admit"] is None and ctl["controller_applicable"] is False
        elif arm in (
            "cpu_gate155",
            "cpu_blind155",
            "cpu_gate_bypass155",
            "cpu_gate_memory155",
        ):
            assert (
                ctl["controller_applicable"] and len(ctl["feature_vector_used"]) == 12
            )
            identity = gate_identities[payload["gate_path"]]
            assert ctl["gate_artifact_digest"] == identity["fnv1a64"]
            assert ctl["gate_artifact_bytes"] == identity["bytes"]
            assert (
                ctl["gate_artifact_digest_kind"]
                == "fnv1a64_noncryptographic_bytes_index"
            )
            ga = read(Path(payload["gate_path"]))
            xx = ctl["feature_vector_used"]
            expected = (
                sum(
                    w * math.tanh(sum(a * b for a, b in zip(row, xx)) + bias)
                    for w, row, bias in zip(ga["w2"], ga["w1"], ga["b1"])
                )
                + ga["b2"]
            )
            assert abs(ctl["learned_score_ms"] - expected) <= 1e-10 + 1e-10 * abs(
                expected
            )
            if arm == "cpu_blind155":
                assert xx[4:] == [0.0] * 8
            if arm == "cpu_gate_bypass155":
                assert ctl["memory_admit"] is False
            elif arm == "cpu_gate_memory155":
                assert ctl["memory_admit"] is True
            else:
                assert ctl["memory_admit"] == (
                    ctl["learned_memory_admit"] or ctl["revival_due"]
                )
        assert (
            r["physical_cap"] == cap
            and r["logical_limit"] == logical
            and r["cpu_budget_ns"] == budget
        )
        assert r["root_visits"] == r["iterations"] == r["work_tokens_used"] <= logical
        assert (
            r["physical_budget_used"]
            == r["evaluator_calls"]
            == r["root_evaluator_calls"] + r["iteration_evaluator_calls"]
            <= cap
        )
        assert r["revalidation_forwards"] == 0
        for k in (
            "initial_live_visits",
            "initial_live_w",
            "initial_live_m2",
            "historical_visits_imported",
            "stale_evaluator_hits",
        ):
            assert r["memory"][k] == 0, k
        if not state["terminal"]:
            assert (
                r["model_digest"] == model_fnv
                and r["model_bytes"] == len(raw)
                and r["n_actions"] == 9
            )
            assert r["cpu_threshold_overrun_ns"] == max(
                0, r["cpu_used_at_stop_ns"] - budget
            )
            assert r["chosen"] in state["legal"]
            assert [
                (q["move_id"], q["policy_idx"]) for q in r["root_action_scores"]
            ] == [(q["move_id"], q["policy_idx"]) for q in state["legal"]]
            for q in r["root_action_scores"]:
                if q["visits"]:
                    assert q["q"] is not None and math.isfinite(q["q"])
                else:
                    assert q["q"] is None
        return r

    try:
        terminal = request(
            dict(
                cmd="open",
                lane="tictactoe",
                history=[0, 3, 1, 4, 2],
                include_features=False,
            )
        )
        assert terminal["terminal"] is True
        sr = search(
            terminal,
            "cpu_gate155",
            cap=4,
            logical=4,
            budget=1,
            gate_file=missing,
            model_path=missing,
        )
        assert (
            sr["stop_reason"] == "native_terminal"
            and sr["model_load_policy"] == "skipped_terminal"
        )
        assert (
            sr["iterations"] == sr["evaluator_calls"] == 0
            and sr["chosen"] is None
            and not sr["policy"]
            and not sr["root_action_scores"]
        )
        request(dict(cmd="close", session_id=terminal["session_id"]))
        state = request(
            dict(cmd="open", lane="tictactoe", history=[], include_features=False)
        )
        physical = search(state, "cpu_fresh155", cap=4, logical=8)
        assert (
            physical["stop_reason"] == "physical_safety_cap"
            and physical["evaluator_calls"] == 4
            and physical["iterations"] == 3
        )
        warm = search(state, "cpu_memory155")
        off = search(state, "cpu_gate_bypass155")
        on = search(state, "cpu_gate_memory155")
        assert warm["iterations"] == off["iterations"] == on["iterations"] == 4
        assert (
            warm["policy"] == off["policy"] == on["policy"]
            and warm["chosen"] == off["chosen"] == on["chosen"]
        )
        assert warm["root_value"] == off["root_value"] == on["root_value"]
        assert off["memory_admit"] is False and on["memory_admit"] is True
        assert on["evaluator_calls"] < off["evaluator_calls"]
        learned = search(state, "cpu_gate155")
        blind = search(state, "cpu_blind155")
        for extra in (learned, blind):
            assert (
                extra["policy"] == warm["policy"]
                and extra["chosen"] == warm["chosen"]
                and extra["root_value"] == warm["root_value"]
            )
        tiny = search(state, "cpu_fresh155", budget=1)
        assert (
            tiny["iterations"] == 0
            and tiny["root_evaluator_calls"] == 1
            and tiny["stop_reason"] == "cpu_budget_root_minimum"
        )
        request(dict(cmd="close", session_id=state["session_id"]))
        state = request(
            dict(cmd="open", lane="tictactoe", history=[], include_features=False)
        )
        zero = restored_run / "gate155/FIXTURE155.json"
        revived = [search(state, "cpu_gate155", gate_file=zero) for _ in range(17)]
        assert [
            j for j, q in enumerate(revived) if q["controller155"]["revival_selected"]
        ] == [0, 16]
        assert all(q["controller155"]["learned_score_ms"] == 0 for q in revived)
        request(dict(cmd="close", session_id=state["session_id"]))
        process.stdin.close()
        process.wait(timeout=10)
        stderr = process.stderr.read().decode(errors="replace")
        assert process.returncode == 0, stderr
        assert sha(model) == model_sha
        assert sha(binary) == expected_sha
        assert all(
            sha(restored_run / relative) == gate_shas[name]
            for name, relative in GATE_RELATIVE.items()
        )
        assert len(searches) == 25 and sum(q["iterations"] for q in searches) == 91
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()
    return {
        "status": "implementation_verified",
        "binary_sha256": expected_sha,
        "model_sha256": model_sha,
        "model_relative_path": str(model.relative_to(restored_run)),
        "returncode": process.returncode,
        "gate_artifacts": list(gate_identities.values()),
        "protocol": "--state152",
        "mechanical_search_requests": len(searches),
        "nonterminal_search_requests": len(searches) - 1,
        "completed_iterations": sum(r["iterations"] for r in searches),
        "physical_evaluator_calls": sum(r["evaluator_calls"] for r in searches),
        "terminal_missing_model_and_gate_verified": True,
        "gate_off_then_recall_verified": True,
        "copied_trained_G_C_parity_verified": True,
        "same_seed_ordinal_revival_0_16_verified": True,
        "tiny_CPU_root_minimum_verified": True,
        "transcript": transcript,
        "stderr": stderr,
        "new_games": 0,
        "scientific_campaign_rows_created": 0,
        "scope": "Copied155 binary and copied actual155 P student; no live repo/model; ambient OS libraries and compatible host CPU ISA.",
    }


def validate_external_receipt(receipt, restored_repo, restored_run):
    """Reconcile the copied adapter's identities, routes and actual work counts."""
    root, data = restored_repo.resolve(strict=True), restored_run.resolve(strict=True)
    docs = root / DOCS_RELATIVE
    assert receipt["schema"] == "origin155_relocated_external_runtime_probe/v1"
    assert receipt["status"] == "IMPLEMENTATION_VERIFIED"
    assert receipt["restored_repo"] == str(root) and receipt["restored_run"] == str(
        data
    )
    assert receipt["runtime_root"] == str(data / "external_assets/runtime")
    identities = {
        "native_rule_binary_sha256": data / "mcts_demo155",
        "asset_manifest_sha256": data / "external_assets/ASSET_BACKUP154.json",
        "code_sha256": docs / "asset_snapshot155.py",
        "helper_sha256": root / PROTOCOL_HELPER_RELATIVE,
        "inherited_asset_resolver_sha256": root
        / PARENT_DOCS_RELATIVE
        / "asset_snapshot154.py",
        "panel_sha256": data / "learning155/PANEL155.json",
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
        str(docs / "external155.py"),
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
    receipt_path = output / "RUNTIME_PROBE155.json"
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


def restore(stage, backup_dir=None, scratch_dir=None):
    started = time.monotonic()
    backup = Path(backup_dir if backup_dir is not None else BACKUP).resolve(strict=True)
    scratch = (
        Path(scratch_dir).resolve(strict=True) if scratch_dir is not None else None
    )
    if not backup.is_dir() or (scratch is not None and not scratch.is_dir()):
        raise ValueError("backup and scratch must be existing directories")
    mpath, m, publication = publication_manifest(backup, stage)
    assert set(m["restore_tools"]) == {"common155.py", "restore155.py"}
    for name, identity in m["restore_tools"].items():
        relative = safe_relative(identity["path"])
        tool = backup / relative
        assert (
            tool.is_file()
            and not tool.is_symlink()
            and tool.resolve().is_relative_to(backup)
        )
        assert (
            sha(tool) == identity["sha256"] and tool.stat().st_size == identity["bytes"]
        )
    assert sha(Path(__file__)) == m["restore_tools"]["restore155.py"]["sha256"]
    assert sha(Path(common155.__file__)) == m["restore_tools"]["common155.py"]["sha256"]
    bundle = backup_file(backup, m["bundle"])
    assert sha(bundle) == m["bundle_sha"]
    current_unique = set(m["data"].values())
    historical_objects, historical_manifests = historical_cas_union(backup)
    unique = current_unique | historical_objects
    byte_count = historical_union_bytes = 0
    for digest in unique:
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("invalid CAS digest")
        obj = backup / "objects" / digest
        assert (
            obj.is_file()
            and not obj.is_symlink()
            and obj.resolve().is_relative_to(backup)
            and sha(obj) == digest
        )
        size = obj.stat().st_size
        historical_union_bytes += size
        if digest in current_unique:
            byte_count += size
    base_path = backup_file(backup, "BASE155.json")
    assert sha(base_path) == m["base_info_sha256"], "base manifest identity mismatch"
    base_info = read(base_path)
    # The historical absolute location remains provenance. The supplied backup
    # directory, plus the basename, is the only source used during restoration.
    base_bundle = backup_file(backup, Path(base_info["path"]).name)
    assert base_bundle.name == m["base_bundle"]
    assert base_info["base"] == BASE and base_info["sha256"] == m["base_bundle_sha256"]
    assert (
        sha(base_bundle) == base_info["sha256"]
        and base_bundle.stat().st_size == base_info["bytes"]
    )
    with tempfile.TemporaryDirectory(prefix="quartz155-restore-", dir=scratch) as tmp:
        tmp = Path(tmp)
        root = tmp / "repo"
        root.mkdir()
        run("git", "init", "-q", str(root))
        run("git", "bundle", "verify", str(base_bundle), cwd=root)
        run(
            "git",
            "fetch",
            "--no-tags",
            str(base_bundle),
            base_info["source_ref"],
            cwd=root,
        )
        run("git", "update-ref", "refs/heads/base", BASE, cwd=root)
        run("git", "bundle", "verify", str(bundle), cwd=root)
        run("git", "fetch", "--no-tags", str(bundle), "HEAD", cwd=root)
        run("git", "checkout", "--detach", "--force", "FETCH_HEAD", cwd=root)
        assert run("git", "rev-parse", "HEAD", cwd=root) == m["head"]
        tree = run("git", "rev-parse", "HEAD^{tree}", cwd=root)
        assert tree == m["tree"]
        assert not (root / ".git/objects/info/alternates").exists()
        run("git", "fsck", "--connectivity-only", "--no-reflogs", cwd=root)
        restored_docs = root / DOCS_RELATIVE
        assert sha(restored_docs / "MATHHARNESS155.json") == m["mathharness_sha"]
        copied = models = 0
        data = root.parent / RUN_BASENAME
        run_symlinks = []
        for rel, digest in m["data"].items():
            path = safe_relative(rel)
            q = data / path
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(backup / "objects" / digest, q)
            metadata = m["data_meta"][rel]
            assert sha(q) == digest and q.stat().st_size == metadata["bytes"]
            q.chmod(metadata["mode"])
            assert (
                stat.S_IMODE(q.stat().st_mode) == metadata["mode"]
                and not q.is_symlink()
            )
            if metadata["source_type"] == "symlink":
                run_symlinks.append(
                    dict(
                        path=rel,
                        original_target=metadata["symlink_target"],
                        restored_type=metadata["restore_type"],
                        symlink_created=False,
                    )
                )
            copied += 1
            if q.suffix in (".pt", ".pth", ".bin") and (
                "model" in rel.lower() or "checkpoint" in rel.lower()
            ):
                models += 1
        probe_inputs = restore_probe_inputs(root, data, m)
        assets = restore_assets(data, restored_docs, m, tmp / "asset_mirror")
        binary = data / "mcts_demo155"
        release = read(restored_docs / "RELEASE155.json")
        assert release["binary_sha256"] == m["data"]["mcts_demo155"]
        probe = native_restore_probe(
            binary,
            root,
            data,
            m["data"]["mcts_demo155"],
            m["data"][str(P_MODEL_RELATIVE)],
            {name: m["data"][str(rel)] for name, rel in GATE_RELATIVE.items()},
        )
        external_probe = external_restore_probe(root, data, backup, stage)
        assert restore_probe_inputs(root, data, m) == probe_inputs, (
            "copied probe inputs changed during execution"
        )
        out = dict(
            status="implementation_verified",
            stage=stage,
            head=m["head"],
            tree=tree,
            bundle=bundle.name,
            bundle_sha256=m["bundle_sha"],
            manifest_sha256=sha(mpath),
            publication=publication,
            backup_directory_used=str(backup),
            required_base=BASE,
            base_source="Verified complete-history base bundle from supplied backup directory; no live Git repository, object alternates, original asset paths or network used",
            base_bundle_sha256=base_info["sha256"],
            base_bundle_bytes=base_info["bytes"],
            base_info_sha256=sha(base_path),
            cas_objects_checked=len(unique),
            current_unique_cas_objects=len(current_unique),
            historical_only_cas_objects_verified=len(unique - current_unique),
            historical_union_unique_bytes=historical_union_bytes,
            historical_manifest_identities=historical_manifests,
            historical_restore_scope="Every CAS version referenced by every retained publication manifest is byte-hash verified once; only the selected current RUN is materialized",
            data_paths_restored=copied,
            data_file_modes_and_sizes_verified=copied,
            restored_model_named_paths=models,
            unique_data_bytes=byte_count,
            restored_run_layout="repo.parent/" + RUN_BASENAME,
            run_symlink_provenance=run_symlinks,
            asset_restore=assets,
            probe_input_identities=probe_inputs,
            native_restore_probe=probe,
            external_restore_probe=external_probe,
            mathharness_sha256=m["mathharness_sha"],
            elapsed_s=time.monotonic() - started,
            tests=[
                "Published manifest identity",
                "bundle prerequisites in empty Git repository",
                "isolated exact HEAD/tree checkout",
                "Git connectivity without alternates",
                "every CAS digest",
                "every materialized RUN data path/size/mode",
                "asset mirror byte/mode mapping with no created symlinks",
                "copied native executable terminal protocol with zero evaluator calls",
                "copied native155 physical safety, trainedG/C parity, forced bypass/recall, same-seed ordinal revival and tiny CPU probes",
                "eight copied external runtime routes with nine legal engine decisions and clean exits",
                "harness identity",
            ],
            not_verified=[
                "Dropbox cloud synchronization",
                "complete OS or virtual-environment restoration",
                "new independent rerun of restored training jobs",
            ],
        )
    write(backup / ("READBACK-" + stage + ".json"), out)
    print(json.dumps(out), flush=True)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Portable backup directory containing publication ledger, bundles and CAS objects",
    )
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Existing directory for the isolated temporary restore; default is the OS temp directory",
    )
    args = parser.parse_args(argv)
    restore(args.stage, backup_dir=args.backup_dir, scratch_dir=args.scratch_dir)


if __name__ == "__main__":
    main()
