#!/usr/bin/env python3
"""Materialize only active156/157 inputs; describe exact archive-only evidence.

No archive creation, deletion, publication, training, games, native search or
automatic retry. All writes stay in a new --output. Run after original C10
closure with scientific writers quiescent. Original source/data are immutable.
V2 permits only the 46 source-identical M deployment models added to a descendant
Git commit; C10 itself and every pre-existing dependency remain unchanged.
"""

from pathlib import Path, PurePosixPath
import argparse
import base64
import hashlib
import importlib.util
import json
import os
import re
import stat
import subprocess
import sys
import time
import traceback

RUNTIME_SHA = "665ee0b8510eb78e08504c0b7aee4bb88b81ec9560837a8a64d54150603482d0"
DOCS = "docs/research/quartz_origin156_amortized_memory_20261205"
OLD154 = "docs/research/quartz_origin154_cpu_memory_20261205"
OLD152 = "docs/research/quartz_origin152_adaptive_memory_20261204"
DIAGNOSTIC_LANES = ("go9_cn", "gomoku15_renju")
SEEDS = (1565101, 1565103)


def need(value, message):
    if not value:
        raise RuntimeError(message)


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runtime_helper():
    path = Path(__file__).with_name("consolidation_runtime156.py")
    need(sha(path.read_bytes()) == RUNTIME_SHA, "runtime helper source pin mismatch")
    return load_module(path, "_retention_runtime156")


def verified_json(RT, path, expected):
    identity, before, _, payload = RT.stable_file(path, contents=True)
    need(
        identity["sha256"] == RT.hexpin(expected), "JSON identity changed: " + str(path)
    )
    return json.loads(payload), identity, before


def validate_c10(RT, value, repo, head, tree):
    need(
        value["stage"] == "C10"
        and value["data_meta_schema"] == "origin156_run_file_metadata/v1",
        "final C10 manifest required",
    )
    old = RT.hexpin(value["head"], 40)
    need(
        RT.git(repo, "rev-parse", old + "^{tree}") == value["tree"],
        "C10 tree identity mismatch",
    )
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", old, head],
        cwd=repo,
        check=True,
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),
    )
    need(
        RT.git(repo, "rev-parse", head + "^{tree}") == tree, "maintenance tree changed"
    )
    need(
        set(value["data"]) == set(value["data_meta"]),
        "C10 data metadata coverage mismatch",
    )
    for name, digest in value["data"].items():
        RT.relative(name)
        RT.hexpin(digest)
        meta = value["data_meta"][name]
        need(
            type(meta["bytes"]) is int
            and meta["bytes"] >= 0
            and type(meta["mode"]) is int
            and 0 <= meta["mode"] <= 0o7777
            and meta["restore_type"] == "regular_file_from_verified_bytes",
            "invalid C10 data metadata",
        )


def validate_deployment_model_import(RT, c10, closure, head, deployment, repo_files):
    """Only exact C10 RUN M46 bytes may become new tracked deployment members.

    Existing dependencies still have zero Git diff. Other maintenance files
    outside this dependency/model scope remain subject to the original policy.
    Source RUN models are hashed here but are not copied into active data twice.
    """
    repo = closure.roots["repo"]
    selection = deployment["selection"]
    lanes = selection["lanes"]
    need(
        len(lanes) == len(set(lanes)) == 23
        and all(isinstance(x, str) and re.fullmatch("[a-z0-9_]+", x) for x in lanes),
        "deployment import lane coverage mismatch",
    )
    need(
        selection["seeds"] == list(SEEDS)
        and selection["models"] == 46
        and selection["student_label"] == "M",
        "deployment import selection mismatch",
    )
    expected_keys = {(lane, seed) for lane in lanes for seed in SEEDS}
    rows = {row["path"]: row for row in repo_files}
    need(len(rows) == len(repo_files), "duplicate repo dependency")
    imports, keys = {}, set()
    for entry in deployment["entries"]:
        lane, seed = entry["lane"], entry["seed"]
        key = lane, seed
        need(
            key in expected_keys and key not in keys and entry["student_label"] == "M",
            "deployment import entry coverage mismatch",
        )
        keys.add(key)
        model_file = f"models/{lane}/{seed}/M.bin"
        need(entry["model_file"] == model_file, "deployment import model path mismatch")
        repo_name = DOCS + "/deployment156/" + model_file
        data_name = f"learning156/models/{lane}/{seed}/M.bin"
        RT.relative(repo_name)
        need(
            repo_name in rows
            and data_name in c10["data"]
            and data_name in c10["data_meta"],
            "deployment import missing repo/C10 model",
        )
        mi, origin = entry["model_identity"], entry["source_identities"]["model"]
        meta, row = c10["data_meta"][data_name], rows[repo_name]
        digest = RT.hexpin(c10["data"][data_name])
        need(
            mi["sha256"] == origin["sha256"] == digest and mi["bytes"] == meta["bytes"],
            "deployment/C10 model identity mismatch",
        )
        need(
            row["scope"] == "repo"
            and all(
                row[k] == value
                for k, value in (
                    ("sha256", digest),
                    ("bytes", meta["bytes"]),
                    ("mode", meta["mode"]),
                )
            ),
            "imported model bytes/mode differ from C10",
        )
        source = closure.add("data", data_name, digest, meta["bytes"])
        need(source["mode"] == meta["mode"], "original C10 model mode mismatch")
        imports[repo_name] = {
            "repo_path": repo_name,
            "C10_data_path": data_name,
            "sha256": digest,
            "bytes": meta["bytes"],
            "mode": meta["mode"],
        }
    need(
        keys == expected_keys and len(imports) == 46,
        "all46 deployment model imports required",
    )
    need(
        sum(row["bytes"] for row in imports.values())
        == deployment["model_payload_bytes"],
        "deployment model import payload coverage mismatch",
    )
    # Include the entire model subtree, so an unlisted model addition cannot hide
    # outside the runtime's explicitly selected 46 dependency paths.
    raw = RT.git(
        repo,
        "diff",
        "--name-status",
        "--no-renames",
        "-z",
        c10["head"],
        head,
        "--",
        *sorted(rows),
        DOCS + "/deployment156/models",
        raw=True,
    )
    tokens = raw.split(b"\0")
    need(
        tokens[-1] == b"" and (len(tokens) - 1) % 2 == 0,
        "unexpected Git dependency diff encoding",
    )
    changes = {}
    for offset in range(0, len(tokens) - 1, 2):
        status, name = tokens[offset].decode(), tokens[offset + 1].decode()
        need(
            status == "A" and name in imports and name not in changes,
            "non-allowlisted addition or changed frozen dependency after C10",
        )
        changes[name] = status
    need(set(changes) == set(imports), "all46 models must be additions absent at C10")
    return {
        "schema": "origin156_deployment_model_import/v1",
        "status": "exact_C10_data_models_added_to_descendant_Git",
        "original_C10_head": c10["head"],
        "maintenance_head": head,
        "added_models": 46,
        "model_payload_bytes": deployment["model_payload_bytes"],
        "source_C10_models_full_sha_size_mode_verified": True,
        "existing_frozen_dependencies_changed": 0,
        "original_C10_rewritten": False,
        "models": [imports[name] for name in sorted(imports)],
        "scope": "required repo dependencies plus complete deployment models subtree; unrelated maintenance files retain original policy",
    }


class Selection:
    def __init__(self, RT, closure, manifest):
        self.RT, self.closure, self.manifest = RT, closure, manifest
        self.active, self.observed, self.repo_roles = {}, {}, {}

    def row(self, name):
        self.RT.relative(name)
        need(name in self.manifest["data"], "required input absent from C10: " + name)
        meta = self.manifest["data_meta"][name]
        return {
            "scope": "data",
            "path": name,
            "sha256": self.manifest["data"][name],
            "bytes": meta["bytes"],
            "mode": meta["mode"],
        }

    def add(self, name, role, expected=None):
        row = self.row(name)
        if expected is not None:
            need(row["sha256"] == expected, "C10/source identity disagreement: " + name)
        path = self.RT.member(self.closure.roots["data"], name)
        current = path.lstat()
        need(
            current.st_size == row["bytes"]
            and stat.S_IMODE(current.st_mode) == row["mode"],
            "source metadata disagreement: " + name,
        )
        need(stat.S_ISREG(current.st_mode), "active input is not regular")
        if name not in self.active:
            self.active[name] = {**row, "roles": []}
            self.observed[name] = self.RT.stamp(current)
        need(
            self.observed[name] == self.RT.stamp(current),
            "input changed during selection",
        )
        if role not in self.active[name]["roles"]:
            self.active[name]["roles"].append(role)
        return self.active[name]

    def read(self, name, role=None, expected=None):
        row = self.add(name, role, expected) if role else self.row(name)
        value = self.closure.add("data", name, row["sha256"], row["bytes"], True)
        return value

    def repo(self, name, role, expected=None, json_value=False):
        value = self.closure.add("repo", name, expected, json_value=json_value)
        self.repo_roles.setdefault(name, [])
        if role not in self.repo_roles[name]:
            self.repo_roles[name].append(role)
        return value

    def unchanged(self):
        self.closure.unchanged()
        for name, before in self.observed.items():
            path = self.RT.member(self.closure.roots["data"], name)
            need(
                self.RT.stamp(path.lstat()) == before, "active source changed: " + name
            )


def diagnostic_closure(S, results):
    raw = {
        (r["lane"], r["seed"], r["arm"]): r
        for r in results["training"]["original_gradient_verification"]["checks"]
    }
    rows = []
    for lane in DIAGNOSTIC_LANES:
        for seed in SEEDS:
            for arm in ("P", "Q"):
                key = lane, seed, arm
                need(key in raw, "missing historical P/Q diagnostic")
                check = raw[key]
                ids = check["raw"]
                need(
                    check["context_reconciliation"]["status"] == "reconciled"
                    and check["context_reconciliation"]["mode"] == arm
                    and check["raw_array_reconciliation"]["status"]
                    == "raw_arrays_reconciled"
                    and check["raw_array_reconciliation"]["primary_steps_checked"]
                    == 48,
                    "diagnostic historical reconciliation status",
                )
                base = f"learning156/models/{lane}/{seed}/"
                directory = f"learning156/gradients/{lane}/{seed}/{arm}/"
                paths = {
                    "fit": base + arm + ".fit.json",
                    "model": base + arm + ".bin",
                    "initial": base + "init.bin",
                    "teacher": f"learning156/teachers/{lane}.json",
                    "gradient_archive": directory + "gradients.npz",
                    "acceptance": directory + "acceptance.json",
                }
                for name, path in paths.items():
                    S.add(path, "historical_P_Q_diagnostic", ids[name]["sha256"])
                    need(
                        ids[name]["path"].endswith("/" + path),
                        "original raw pointer suffix mismatch",
                    )
                fit = S.read(paths["fit"])
                need(
                    (fit["lane"], fit["seed"], fit["arm"]) == key
                    and fit["status"] == "completed"
                    and fit["updates"] == 48,
                    "historical fit schema/coverage mismatch",
                )
                need(
                    fit["plan_sha256"] == results["plan_sha256"],
                    "diagnostic plan identity differs",
                )
                need(
                    fit["final_sha256"] == ids["model"]["sha256"]
                    and fit["initial_sha256"] == ids["initial"]["sha256"]
                    and fit["teacher_sha256"] == ids["teacher"]["sha256"],
                    "diagnostic training input mismatch",
                )
                for field, source in (
                    ("gradient_archive", "gradient_archive"),
                    ("acceptance_ledger", "acceptance"),
                ):
                    need(
                        fit[field]["sha256"] == ids[source]["sha256"],
                        "diagnostic raw identity mismatch",
                    )
                for key_source, relative in (
                    ("fit_module", DOCS + "/fit156.py"),
                    ("research_api", DOCS + "/research156.py"),
                    ("model_helper", S.RT.HELPER),
                ):
                    need(
                        fit["source_identities"][key_source]["sha256"]
                        == S.closure.files["repo", relative]["sha256"],
                        "diagnostic fit producer differs",
                    )
                files = sorted(p for p in S.manifest["data"] if p.startswith(directory))
                need(
                    directory + "receipt.json" in files,
                    "diagnostic original receipt absent",
                )
                for path in files:
                    S.add(path, "historical_P_Q_complete_original_directory")
                ledger = S.read(paths["acceptance"])
                attempts = ledger["attempts"]
                candidates = sorted(
                    p
                    for p in files
                    if re.fullmatch(
                        re.escape(directory) + r"candidate_step_\d+\.bin", p
                    )
                )
                rows.append(
                    {
                        "lane": lane,
                        "seed": seed,
                        "arm": arm,
                        "original_raw_identities": ids,
                        "relative_inputs": paths,
                        "complete_gradient_directory": files,
                        "candidate_files_present_in_C10": candidates,
                        "candidate_sha_receipts": [
                            {"step": a["step"], "sha256": a["candidate_sha256"]}
                            for a in attempts
                            if a.get("candidate_sha256")
                        ],
                        "candidate_byte_status": "producer_unlinks_successful_roundtrip_temporary_files; only manifest-listed files copied",
                        "reconstructed_candidate_bytes_claimed_original": False,
                        "archive_byte_verification": "required in active copy/readback; COPY_PLAN alone is not completion",
                        "gradient_numerical_reaudit_performed": False,
                    }
                )
    need(len(rows) == 8, "diagnostic8 coverage")
    return rows


def resolve_repo_reference(S, identity, role):
    original = identity["path"]
    final_input = "verification156/mutation/MATHHARNESS_FINAL_INPUT156.json"
    if (
        role == "candidate_catalog_current_harness_snapshot"
        and isinstance(original, str)
        and original.endswith(
            "/quartz_origin156_amortized_memory_run_20261205/" + final_input
        )
    ):
        value = S.read(final_input, "final_mutation_harness_input", identity["sha256"])
        actual = S.active[final_input]
        if "bytes" in identity:
            need(
                actual["bytes"] == identity["bytes"],
                "final harness snapshot byte length mismatch",
            )
        return value, {
            "original_identity": identity,
            "scope": "data",
            "path": final_input,
            "sha256": actual["sha256"],
            "bytes": actual["bytes"],
            "mode": actual["mode"],
            "mapping": "exact finalizer156 C10 input allowlist; original absolute path not opened",
        }
    need(
        isinstance(original, str) and original.count("/docs/research/") == 1,
        "explicit additional source mapping required; not opening original pointer: "
        + str(original),
    )
    relative = "docs/research/" + original.split("/docs/research/", 1)[1]
    S.RT.relative(relative)
    value = S.repo(relative, role, identity["sha256"], json_value=True)
    actual = S.closure.files["repo", relative]
    if "bytes" in identity:
        need(actual["bytes"] == identity["bytes"], "reference byte length mismatch")
    return value, {
        "original_identity": identity,
        "scope": "repo",
        "path": relative,
        "sha256": actual["sha256"],
        "bytes": actual["bytes"],
        "mode": actual["mode"],
    }


def catalog_closure(S):
    report = S.repo(
        DOCS + "/MUTATION_CLOSE156.json", "complete_mutation_catalog", json_value=True
    )
    catalog = report["catalog"]
    need(
        catalog["final_context_coverage_complete"] is True
        and catalog["missing_current_candidates"] == []
        and catalog["historical_contexts"] == 1051
        and catalog["final155_contexts"] == 20
        and catalog["current_stage_candidates"] == 20
        and catalog["total_available_contexts"] == 1091,
        "final1091 catalog required; partial stage snapshot refused",
    )
    need(
        catalog["all_whole_candidates_rerun"] is False,
        "unexpected historical rerun claim",
    )
    sources, loaded = {}, {}
    for name in (
        "recovery",
        "parent_mutation",
        "parent_harness",
        "current_harness_snapshot",
        "registry",
        "payload_library",
    ):
        loaded[name], sources[name] = resolve_repo_reference(
            S, catalog["sources"][name], "candidate_catalog_" + name
        )
    need(
        len(loaded["current_harness_snapshot"]["candidates"]) == 20
        and len(loaded["parent_harness"]["candidates"]) == 20,
        "final harness20/parent20 census",
    )
    registry, library = loaded["registry"], loaded["payload_library"]
    need(
        registry["record_count"] == len(registry["records"]) == 1051, "registry census"
    )
    payloads = library["source_payloads"]
    need(len(payloads) == catalog["retained_payload_objects"], "payload library census")
    for key, value in payloads.items():
        good = sha(canonical(value)) == key
        if (
            not good
            and isinstance(value, dict)
            and isinstance(value.get("source_segment"), str)
        ):
            good = sha(canonical(value["source_segment"])) == key
        need(good, "payload canonical identity mismatch: " + key)
    for name in (
        "FINAL_RESEARCH156.json",
        "NEXT157_SPEC.md",
        "REPORT156.md",
        "mutation156.py",
        "FUTURE_PARAMETER_PROPOSALS156.json",
        "FUTURE_PROBE_ARGUMENTS156.json",
    ):
        S.repo(DOCS + "/" + name, "fresh157_source_and_decision")
    return {
        "contexts": 1091,
        "payload_objects": len(payloads),
        "all_payload_canonical_identities_checked": True,
        "sources": sources,
        "source_absolute_paths_opened": False,
        "whole_historical_replay_claimed": False,
    }


def external_closure(S):
    manifest = S.read(
        "external_assets/ASSET_BACKUP154.json", "external_runtime_manifest"
    )
    rows = []
    for key, spec in manifest["runtime"].items():
        rel = str(S.RT.relative(spec["relative_to_runtime"]))
        source = manifest["source_to_snapshot"][spec["source_path"]]
        row = S.add(
            "external_assets/runtime/" + rel, "external_runtime", source["sha256"]
        )
        mode = source["source_mode"]
        mode = int(mode, 8) if isinstance(mode, str) else mode
        need(
            row["bytes"] == source["bytes"] and row["mode"] == mode,
            "external manifest metadata mismatch",
        )
        rows.append({"key": key, **row})
    need(
        len(rows) == 35 and len({r["path"] for r in rows}) == 35,
        "external35 runtime coverage",
    )
    for path in (
        DOCS + "/asset_snapshot156.py",
        DOCS + "/external156.py",
        OLD154 + "/asset_snapshot154.py",
        OLD152 + "/external152.py",
        OLD152 + "/INVENTORY152.json",
    ):
        S.repo(path, "external_protocol_source_import")
    return {
        "runtime_files": rows,
        "runtime_file_count": len(rows),
        "manifest": "external_assets/ASSET_BACKUP154.json",
        "full_asset_CAS_required_for_configured_runtime": False,
        "ambient_dependencies_not_copied": [
            "base CPython3.12 and shared p2_env",
            "Torch/NumPy",
            "OS shared libraries",
        ],
        "engine_decisions_or_games_executed": 0,
    }


def archive_only_rows(S):
    rows = []
    for name in sorted(S.manifest["data"]):
        if name in S.active:
            continue
        parts = PurePosixPath(name).parts
        if any(p in ("logs",) for p in parts) or name.endswith(
            (".jsonl", ".stderr", ".log")
        ):
            continue
        keep = name.startswith("parent_panels/") and name.endswith(".json")
        keep |= name.endswith(".json") and name.startswith(
            (
                "cost156/",
                "binding_cost156/",
                "external156/",
                "gate156/",
                "budget156/",
                "failures156/",
                "frozen_provenance155/",
                "deployment156/",
                "learning156/games/",
                "learning156/teachers/",
                "learning156/fits/",
                "learning156/epochs/",
            )
        )
        keep |= name.startswith("learning156/models/") and name.endswith(".fit.json")
        keep |= name.startswith("learning156/gradients/") and name.endswith(
            ("/acceptance.json", "/receipt.json")
        )
        if keep:
            rows.append(
                {
                    **S.row(name),
                    "verification": "pinned_C10_metadata_only; archive_builder_must_full_hash_source_bytes",
                    "materialized_in_active_data": False,
                }
            )
    return rows


def exclusion_projection(S, helper):
    sources, keysets, refs = [], {}, []
    for number in (152, 153, 154, 155, 156):
        name = (
            f"parent_panels/PANEL{number}.json"
            if number < 156
            else "learning156/PANEL156.json"
        )
        panel = S.read(name)
        source = S.row(name)
        count = 0
        for lane, entry in panel["lanes"].items():
            for split, roots in entry["splits"].items():
                for ordinal, root in enumerate(roots):
                    need(root["state"]["lane"] == lane, "panel lane identity mismatch")
                    keys = helper.key_bytes(root["state"])
                    hashes = {
                        k: sha(v) if v is not None else None for k, v in keys.items()
                    }
                    need(hashes == root["keys"], "original panel key/state mismatch")
                    encoded = {
                        k: base64.b64encode(v).decode() if v is not None else None
                        for k, v in keys.items()
                    }
                    for key, value in keys.items():
                        need(
                            value is None
                            or base64.b64decode(encoded[key], validate=True) == value,
                            "key byte projection mismatch",
                        )
                    identity = sha(canonical(encoded))
                    keysets[identity] = encoded
                    refs.append(
                        {
                            "panel": number,
                            "lane": lane,
                            "split": split,
                            "ordinal": ordinal,
                            "root_id": root["id"],
                            "keyset": identity,
                            "original_keys": root["keys"],
                        }
                    )
                    count += 1
        sources.append(
            {
                "panel": number,
                **source,
                "roots": count,
                "raw_original_selected_for_single_archive": True,
                "archive_created_by_this_tool": False,
            }
        )
        S.closure.jsons.pop(("data", name), None)
        del panel
    return {
        "schema": "origin157_exact_panel_exclusion_seed/v1",
        "status": "exact_key_bytes_projected",
        "helper_sha256": S.closure.files["repo", S.RT.HELPER]["sha256"],
        "sources": sources,
        "keysets": keysets,
        "references": refs,
        "root_records": len(refs),
        "unique_keysets": len(keysets),
        "representation": "base64 of original L152 full/feature/semantic bytes; None is preserved",
        "exclusion_scope": "construct per-lane key sets from references; do not pool unrelated game lanes",
        "feature_float32_bytes_preserved": True,
        "hash_only_exclusion": False,
        "original_full_panel_byte_restore_from_projection": False,
        "new_panel_generated": False,
    }


def copy_active(RT, source, target, row, expected_stamp):
    need(RT.stamp(source.lstat()) == expected_stamp, "source changed before copy")
    target.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    srcfd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(srcfd, "rb") as src:
        need(
            RT.stamp(os.fstat(src.fileno())) == expected_stamp, "source changed at open"
        )
        fd = os.open(
            target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, row["mode"]
        )
        with os.fdopen(fd, "wb") as dst:
            for block in iter(lambda: src.read(1048576), b""):
                h.update(block)
                dst.write(block)
            dst.flush()
            need(h.hexdigest() == row["sha256"], "source full SHA mismatch during copy")
            os.fchmod(dst.fileno(), row["mode"])
            os.fsync(dst.fileno())
        need(
            RT.stamp(os.fstat(src.fileno())) == expected_stamp,
            "source changed while copying",
        )
    need(RT.stamp(source.lstat()) == expected_stamp, "source changed after copy")
    copied, before, _, _ = RT.stable_file(target)
    need(
        all(copied[k] == row[k] for k in ("sha256", "bytes", "mode")),
        "copied destination full readback mismatch",
    )
    need(
        (before["dev"], before["ino"])
        != (expected_stamp["dev"], expected_stamp["ino"]),
        "copy shares source inode",
    )
    return before


def fsync_directories(root):
    paths = [p for p in root.rglob("*") if p.is_dir()] + [root]
    for path in sorted(paths, key=lambda p: len(p.parts), reverse=True):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def execute(args):
    need(
        __debug__ and args.execute and args.quiescent,
        "explicit execution and quiescent source required",
    )
    sys.dont_write_bytecode = True
    RT = runtime_helper()
    repo, data = (
        Path(args.repo).resolve(strict=True),
        Path(args.data).resolve(strict=True),
    )
    out = Path(args.output).resolve()
    need(
        all(
            not out.is_relative_to(p) and not p.is_relative_to(out)
            for p in (repo, data)
        ),
        "output overlaps immutable inputs",
    )
    out.mkdir(exist_ok=False)
    summary = {
        "schema": "origin156_retention_materialization/v1",
        "status": "started",
        "pid": os.getpid(),
        "repo": str(repo),
        "source_data": str(data),
        "output": str(out),
        "started_unix_ns": time.time_ns(),
        "source_sha256": sha(Path(__file__).read_bytes()),
        "runtime_source_sha256": RUNTIME_SHA,
        "new_scientific_fits": 0,
        "new_scientific_games": 0,
        "native_queries": 0,
        "allocation_credit": False,
        "archive_created": False,
        "deletions": 0,
        "copied_files": 0,
    }
    RT.save_new(out / "STARTED.json", summary)
    try:
        runtime, runtime_id, runtime_before = verified_json(
            RT, Path(args.runtime_retention), args.runtime_retention_sha256
        )
        c10, c10_id, c10_before = verified_json(
            RT, Path(args.c10_manifest), args.c10_sha256
        )
        closure, current, _, _ = RT.inspect_closure(
            repo, data, args.repo_head, args.deployment_manifest_sha256
        )
        need(runtime == current, "runtime retention seal differs from current inputs")
        validate_c10(RT, c10, repo, args.repo_head, current["repository"]["tree"])
        runtime_copy = out / "RETENTION_RUNTIME156.json"
        runtime_copy_stat = copy_active(
            RT, Path(args.runtime_retention), runtime_copy, runtime_id, runtime_before
        )
        copied_runtime_identity = {
            "path": str(runtime_copy),
            "relative_to_dependency_index": "RETENTION_RUNTIME156.json",
            **runtime_id,
            "original_preparation_identity": {
                "path": str(Path(args.runtime_retention)),
                **runtime_id,
            },
        }
        S = Selection(RT, closure, c10)
        for row in runtime["files"]:
            if row["scope"] == "data":
                added = S.add(row["path"], "M46_runtime_guard", row["sha256"])
                need(
                    all(added[k] == row[k] for k in ("bytes", "mode")),
                    "runtime/C10 metadata mismatch",
                )
            else:
                S.repo_roles[row["path"]] = ["M46_runtime_or_original_provenance"]
        results = closure.jsons["repo", DOCS + "/RESULTS156.json"]
        diagnostics = diagnostic_closure(S, results)
        catalog = catalog_closure(S)
        external = external_closure(S)
        for label in ("G", "T", "B"):
            fit = S.read(f"gate156/{label}.fit.json", "gate_original_fit")
            S.add(
                f"gate156/{label}.gradients.npz",
                "gate_original_gradients",
                fit["gradient_archive"]["sha256"],
            )
        helper = load_module(repo / RT.HELPER, "_exact_exclusion_learning152")
        projection = exclusion_projection(S, helper)
        projection_id = {
            **RT.save_new(out / "EXCLUSION157.json", projection),
            "relative_to_dependency_index": "EXCLUSION157.json",
        }
        archive = archive_only_rows(S)
        needed_fit = [
            p
            for p in c10["data"]
            if p.startswith("learning156/models/") and p.endswith(".fit.json")
        ]
        need(
            len(needed_fit) == 368
            and all(
                p in S.active or any(r["path"] == p for r in archive)
                for p in needed_fit
            ),
            "all368 original fit records must be retained",
        )
        repo_files = [
            dict(row, roles=S.repo_roles.get(row["path"], ["required_source"]))
            for row in closure.rows()
            if row["scope"] == "repo"
        ]
        model_import = validate_deployment_model_import(
            RT,
            c10,
            closure,
            args.repo_head,
            closure.jsons["repo", DOCS + "/deployment156/MANIFEST156.json"],
            repo_files,
        )
        closure.git_bound(args.repo_head)
        S.unchanged()
        plan = {
            "schema": "origin157_dependency_selection/v1",
            "status": "selected_before_copy",
            "original_C10": {
                "head": c10["head"],
                "tree": c10["tree"],
                "manifest": {"path": str(Path(args.c10_manifest)), **c10_id},
            },
            "maintenance_repository": current["repository"],
            "runtime_retention": copied_runtime_identity,
            "deployment_manifest_sha256": args.deployment_manifest_sha256,
            "deployment_manifest_relative_to_repo": DOCS
            + "/deployment156/MANIFEST156.json",
            "deployment_model_import": model_import,
            "active_data": [S.active[k] for k in sorted(S.active)],
            "repo_dependencies": repo_files,
            "repo_dependency_list_scope": "runtime/import/catalog subset; complete fresh research source remains in the pinned Git history",
            "relocation_contract": "bind repo/data scopes to restored roots; projection is relative to this index; original absolute identities are provenance only",
            "archive_only_data": archive,
            "diagnostics": diagnostics,
            "catalog": catalog,
            "external": external,
            "exclusion_projection": projection_id,
            "archive_only_bytes_verified_by_this_tool": False,
            "all368_gradient_numerical_reaudit_claimed": False,
            "deletion_authority": False,
        }
        RT.save_new(out / "COPY_PLAN156.json", plan)
        destinations = {}
        for name in sorted(S.active):
            row = S.active[name]
            destinations[name] = copy_active(
                RT, RT.member(data, name), out / "data" / name, row, S.observed[name]
            )
            summary["copied_files"] += 1
            if summary["copied_files"] % 25 == 0:
                print(
                    json.dumps(
                        {
                            "phase": "active_copy",
                            "copied_files": summary["copied_files"],
                        }
                    ),
                    flush=True,
                )
        fsync_directories(out / "data")
        restored, restored_retention, _, _ = RT.inspect_closure(
            repo, out / "data", args.repo_head, args.deployment_manifest_sha256
        )
        need(
            restored_retention == runtime,
            "copied active data failed runtime closure identity",
        )
        R = RT.load_context(repo, out / "data", out / "guard_probe")
        need(R.RUN == out / "data", "copied R.guard bound wrong data")
        assets = load_module(
            repo / DOCS / "asset_snapshot156.py", "_retained_external_assets156"
        )
        _, _, paths = assets.configured_protocols(
            repo,
            out / "data",
            out / "external_config_probe",
            ambient_python=sys.executable,
        )
        need(
            len(paths) == 35
            and {str(p.relative_to(out / "data")) for p in paths.values()}
            == {r["path"] for r in external["runtime_files"]},
            "external configured-protocol35 closure differs",
        )
        S.unchanged()
        restored.unchanged()
        for name, before in destinations.items():
            need(
                RT.stamp(RT.member(out / "data", name).lstat()) == before,
                "destination changed after full readback",
            )
        need(
            RT.stamp(Path(args.runtime_retention).lstat()) == runtime_before
            and RT.stamp(Path(args.c10_manifest).lstat()) == c10_before,
            "authority input changed during materialization",
        )
        need(
            RT.stamp(runtime_copy.lstat()) == runtime_copy_stat,
            "copied runtime retention changed",
        )
        need(
            RT.git(repo, "rev-parse", "HEAD") == args.repo_head,
            "maintenance HEAD changed",
        )
        index = {
            **plan,
            "status": "active_bytes_and_import_closure_verified_no_scientific_trials",
            "active_data_root": str(out / "data"),
            "active_copy_sha_size_mode_readback_complete": True,
            "original_R_guard_verified_on_curated_data": True,
            "external_protocol_import_and35_paths_verified": True,
            "external_engine_decisions_executed": 0,
            "native_queries": 0,
            "M46_real_runtime_probe": "required separately after archive restore",
            "archive_only_builder_action": "read original source/data paths and verify listed SHA/size/mode while archiving",
            "retirement_note": "raw arrays outside selected8 and3gate are not retained here; original all368 numerical audit is historical evidence",
        }
        summary.update(
            status=index["status"],
            dependency_index=RT.save_new(out / "NEXT157_DEPENDENCY_INDEX.json", index),
            active_files=len(S.active),
            active_bytes=sum(r["bytes"] for r in S.active.values()),
            archive_only_files=len(archive),
            archive_only_logical_bytes=sum(r["bytes"] for r in archive),
            original_C10_head=c10["head"],
            maintenance_head=args.repo_head,
            source_and_destination_stat_recheck=True,
        )
    except BaseException as error:
        summary.update(
            status="failed", error=repr(error), traceback=traceback.format_exc()
        )
        raise
    finally:
        summary["finished_unix_ns"] = time.time_ns()
        identity = RT.save_new(out / "SUMMARY156.json", summary)
        print(
            json.dumps({"status": summary["status"], "summary": identity}), flush=True
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "repo",
        "data",
        "output",
        "repo-head",
        "deployment-manifest-sha256",
        "runtime-retention",
        "runtime-retention-sha256",
        "c10-manifest",
        "c10-sha256",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--quiescent", action="store_true")
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
