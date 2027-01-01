"""Verify a portable Origin153 Git/CAS backup in an isolated temporary tree.

This is a scoped code/data restore, not a complete OS or virtual-environment
image. The copied native executable gets a terminal/no-model query and one
nonterminal physical153 B=4 query using a copied, SHA-bound fitted model.
"""

import argparse
import json
import math
import os
import re
import select
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path

import common153
from common153 import BACKUP, BASE, env, read, write, sha

DOCS_RELATIVE = Path("docs/research/quartz_origin153_demand_memory_20261204")
RUN_BASENAME = "quartz_origin153_demand_memory_run_20261204"


def isolated_environment():
    result = env()
    # A caller's object-directory/alternates configuration must not make an
    # apparently fresh Git repository borrow the live repository's objects.
    for key in list(result):
        if key.startswith("GIT_"):
            result.pop(key)
    result.update(
        GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0"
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
    ledger_path = backup_file(backup, "PUBLICATION153.jsonl")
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
    if manifest.get("data_meta_schema") != "origin153_run_file_metadata/v1":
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
        for line in backup_file(backup, "PUBLICATION153.jsonl").read_text().splitlines()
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
    asset_path = restored_run / "external_assets/ASSET_BACKUP153.json"
    assert sha(asset_path) == sha(restored_docs / "ASSET_BACKUP153.json")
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
    for name, row in assets["required_asset_coverage"].items():
        recorded = assets["source_to_snapshot"][row["source_path"]]
        assert recorded["sha256"] == row["sha256"] and row["verified"] is True, name
    return dict(
        manifest_sha256=sha(asset_path),
        source_paths_materialized=len(rows),
        unique_byte_objects=assets["totals"]["unique_objects"],
        required_named_inputs=len(assets["required_asset_coverage"]),
        registry_entries=len(assets["frozen_registry"]),
        rows=rows,
        symlink_provenance=symlinks,
        symlinks_created=0,
        relocation_scope="Isolated source-path mirror; external drivers are not pointed at it or rerun. Absolute original symlink targets are never followed or recreated.",
        environment_scope="Ordinary OS shared libraries and whole Python environments remain explicit external requirements.",
    )


def native_restore_probe(binary, restored_repo, restored_run, expected_sha, model_sha):
    """Probe copied executable and fitted bytes; no campaign game is played."""
    assert binary.is_file() and not binary.is_symlink() and sha(binary) == expected_sha
    assert binary.stat().st_mode & 0o111 and os.access(binary, os.X_OK)
    missing_model = restored_run / "__restore_terminal_probe_missing_model__.bin"
    assert not missing_model.exists()
    model = restored_run / "learning153/models/tictactoe/1535101/R.bin"
    assert model.is_file() and not model.is_symlink() and sha(model) == model_sha
    raw_model = model.read_bytes()
    assert raw_model[:8] == b"QZ139MLP"
    fnv = 0xCBF29CE484222325
    for byte in raw_model:
        fnv = ((fnv ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    model_fnv = format(fnv, "016x")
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
    deadline = time.monotonic() + 30
    buffer = b""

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
                raise TimeoutError("restored native probe deadline")
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError("restored native terminated before replying")
            buffer += chunk
            if len(buffer) > 2 * 1024 * 1024:
                raise RuntimeError("restored native probe reply exceeded bounded size")
        line, buffer = buffer.split(b"\n", 1)
        result = json.loads(line)
        transcript.append(dict(request=payload, response=result))
        assert result.get("ok") is True, result
        return result

    try:
        opened = request(
            dict(
                cmd="open",
                lane="tictactoe",
                history=[0, 3, 1, 4, 2],
                include_features=False,
            )
        )
        assert opened["terminal"] is True and opened["history"] == [0, 3, 1, 4, 2]
        searched = request(
            dict(
                cmd="search",
                session_id=opened["session_id"],
                state_version=opened["state_version"],
                arm="reinvest153",
                iters=16,
                seed=1539901,
                model_path=str(missing_model),
            )
        )
        assert (
            searched["terminal"] is True
            and searched["history_digest"] == opened["history_digest"]
        )
        sr = searched["search"]
        assert (
            sr["arm"] == "reinvest153"
            and sr["arm_semantics"] == "reinvest153_demand_reconstruction_physical"
        )
        assert (
            sr["stop_reason"] == "native_terminal"
            and sr["model_load_policy"] == "skipped_terminal"
        )
        assert sr["chosen"] is None and sr["policy"] == []
        assert (
            sr["requested_iters"] == sr["physical_cap"] == 16
            and sr["logical_limit"] == 32
        )
        for key in (
            "iterations",
            "root_visits",
            "root_visits_delta",
            "work_tokens_used",
            "evaluator_calls",
            "root_evaluator_calls",
            "iteration_evaluator_calls",
            "physical_budget_used",
            "revalidation_forwards",
        ):
            assert type(sr[key]) is int and sr[key] == 0, key
        for key in (
            "initial_live_visits",
            "initial_live_w",
            "initial_live_m2",
            "historical_visits_imported",
            "stale_evaluator_hits",
        ):
            assert sr["memory"][key] == 0, key
        request(dict(cmd="close", session_id=opened["session_id"]))
        fresh = request(
            dict(cmd="open", lane="tictactoe", history=[], include_features=False)
        )
        assert fresh["terminal"] is False and fresh["history"] == []
        result = request(
            dict(
                cmd="search",
                session_id=fresh["session_id"],
                state_version=fresh["state_version"],
                arm="physical153",
                iters=4,
                seed=1539902,
                model_path=str(model),
            )
        )
        for key in (
            "config",
            "history",
            "history_digest",
            "current_player",
            "legal",
            "terminal",
            "state_version",
        ):
            assert result[key] == fresh[key], ("restored search changed state", key)
        physical = result["search"]
        assert (
            physical["arm"] == "physical153"
            and physical["arm_semantics"] == "physical153_root_inclusive_cap"
        )
        assert (
            physical["requested_iters"] == physical["physical_cap"] == 4
            and physical["logical_limit"] == 8
        )
        assert physical["model_path"] == str(model) and physical["model_bytes"] == len(
            raw_model
        )
        assert physical["model_digest"] == model_fnv
        assert physical["model_digest_kind"] == "fnv1a64_noncryptographic_bytes_index"
        assert sha(model) == model_sha, "copied model changed during runtime probe"
        for key in (
            "iterations",
            "evaluator_calls",
            "root_evaluator_calls",
            "iteration_evaluator_calls",
            "physical_budget_used",
            "root_visits",
            "root_visits_delta",
            "work_tokens_used",
        ):
            assert type(physical[key]) is int and physical[key] >= 0, key
        calls = physical["evaluator_calls"]
        iterations = physical["iterations"]
        assert physical["physical_budget_used"] == calls and 1 <= calls <= 4
        assert physical["root_evaluator_calls"] == 1
        assert (
            physical["root_evaluator_calls"] + physical["iteration_evaluator_calls"]
            == calls
        )
        assert (
            iterations
            == physical["root_visits"]
            == physical["root_visits_delta"]
            == physical["work_tokens_used"]
        )
        assert 0 < iterations <= 8 and physical["revalidation_forwards"] == 0
        expected_stop = "physical_evaluator_cap" if calls == 4 else "logical_safety_cap"
        assert physical["stop_reason"] == expected_stop and (
            calls == 4 or iterations == 8
        )
        for key in (
            "initial_live_visits",
            "initial_live_w",
            "initial_live_m2",
            "historical_visits_imported",
            "stale_evaluator_hits",
        ):
            assert physical["memory"][key] == 0, key
        assert physical["chosen"] in fresh["legal"]
        assert (
            physical["n_actions"]
            == fresh["n_actions"]
            == int.from_bytes(raw_model[16:20], "little")
        )
        policy = physical["policy"]
        assert policy and sum(row["visits"] for row in policy) == iterations
        assert all(
            type(row["visits"]) is int
            and row["visits"] >= 0
            and math.isfinite(row["prob"])
            and row["prob"] >= 0
            for row in policy
        )
        assert abs(sum(row["prob"] for row in policy) - 1) <= 2e-5
        request(dict(cmd="close", session_id=fresh["session_id"]))
        process.stdin.close()
        process.wait(timeout=10)
        stderr = process.stderr.read().decode(errors="replace")
        assert process.returncode == 0, stderr
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()
    return dict(
        status="PASS_TERMINAL_AND_PHYSICAL4",
        binary_sha256=expected_sha,
        executable_mode=oct(stat.S_IMODE(binary.stat().st_mode)),
        returncode=process.returncode,
        protocol="--state152",
        transcript=transcript,
        stderr=stderr,
        model_artifact_sha256=model_sha,
        model_relative_path=str(model.relative_to(restored_run)),
        mechanical_search_requests=2,
        nonterminal_search_requests=1,
        completed_search_iterations=iterations,
        physical_evaluator_calls=calls,
        terminal_model_path_deliberately_absent=True,
        terminal_evaluator_calls=0,
        new_games=0,
        scientific_campaign_rows_created=0,
        scope="Copied native executable and SHA-bound copied fitted model; terminal shortcut plus one physical153 B=4 restore smoke. No live repository/models or external engines used; OS shared libraries are ambient.",
    )


def restore(stage, backup_dir=None, scratch_dir=None):
    started = time.monotonic()
    backup = Path(backup_dir if backup_dir is not None else BACKUP).resolve(strict=True)
    scratch = (
        Path(scratch_dir).resolve(strict=True) if scratch_dir is not None else None
    )
    if not backup.is_dir() or (scratch is not None and not scratch.is_dir()):
        raise ValueError("backup and scratch must be existing directories")
    mpath, m, publication = publication_manifest(backup, stage)
    assert set(m["restore_tools"]) == {"common153.py", "restore153.py"}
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
    assert sha(Path(__file__)) == m["restore_tools"]["restore153.py"]["sha256"]
    assert sha(Path(common153.__file__)) == m["restore_tools"]["common153.py"]["sha256"]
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
    base_path = backup_file(backup, "BASE153.json")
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
    with tempfile.TemporaryDirectory(prefix="quartz153-restore-", dir=scratch) as tmp:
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
        assert sha(restored_docs / "MATHHARNESS153.json") == m["mathharness_sha"]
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
        assets = restore_assets(data, restored_docs, m, tmp / "asset_mirror")
        binary = data / "mcts_demo153"
        release = read(restored_docs / "RELEASE153.json")
        assert release["binary_sha256"] == m["data"]["mcts_demo153"]
        probe = native_restore_probe(
            binary,
            root,
            data,
            m["data"]["mcts_demo153"],
            m["data"]["learning153/models/tictactoe/1535101/R.bin"],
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
            native_restore_probe=probe,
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
                "copied native executable and fitted model physical153 B=4 query",
                "harness identity",
            ],
            not_verified=[
                "Dropbox cloud synchronization",
                "complete OS or virtual-environment restoration",
                "external engine/policy execution from relocated asset mirror",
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
