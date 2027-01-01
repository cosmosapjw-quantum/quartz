#!/usr/bin/env python3
"""Pinned, relocatable Origin156 M46 probes without original student gradients.

--prepare writes a small retention manifest and never imports research code.
The normal invocation validates that manifest, rebinds common156 before importing
research156, keeps R.guard(), and executes the original Native/L arithmetic.
Only the new --output directory is written. This is delivery verification, not
training, games, strength evidence, a full-RUN restore, or a new harness credit.
"""

from pathlib import Path, PurePosixPath
import argparse
import hashlib
import importlib
import json
import math
import os
import re
import stat
import subprocess
import sys
import time
import traceback

DOCS = "docs/research/quartz_origin156_amortized_memory_20261205"
HELPER = "docs/research/quartz_origin152_adaptive_memory_20261204/learning152.py"
LANES_PLAN = "docs/research/quartz_origin154_cpu_memory_20261205/PLAN154.json"
SEEDS = (1565101, 1565103)
LABELS = ("F", "M", "G", "T", "B", "D", "P", "Q")
ARM = "cpu_fresh156"
SCHEMA = "origin156_consolidated_M_runtime_retention/v1"
MODULES = ("common156", "research156", "learning152", "gate156", "fit156")
SOURCE_MAP = {
    "research_driver": "research156.py",
    "model_helper": None,
    "fit_producer": "fit156.py",
    "provenance_validator": "credit_results156.py",
    "analyzer": "analyze156.py",
    "fit_reconciler": "reconcile_fit156.py",
    "common": "common156.py",
    "execution_contract": "EXECUTION_CONTRACT156.json",
    "scoring": "NUMERICS156.md",
    "allocation_rules": "HARNESS_RULES156.json",
}
PLAN_FILES = {
    "binary_sha256": ("data", "mcts_demo156"),
    "driver_sha256": ("repo", DOCS + "/research156.py"),
    "helper_sha256": ("repo", HELPER),
    "common_sha256": ("repo", DOCS + "/common156.py"),
    "gate_driver_sha256": ("repo", DOCS + "/gate156.py"),
    "fit_driver_sha256": ("repo", DOCS + "/fit156.py"),
    "gate_sha256": ("data", "gate156/GATE156.json"),
    "trace_gate_sha256": ("data", "gate156/TRACE156.json"),
    "blind_gate_sha256": ("data", "gate156/BLIND156.json"),
    "gate_acquisition_manifest_sha256": ("data", "gate156/ACQUISITIONS156.json"),
    "panel_sha256": ("data", "learning156/PANEL156.json"),
    "calibration_sha256": ("data", "budget156/CALIBRATION156.json"),
    "contract_sha256": ("repo", DOCS + "/EXECUTION_CONTRACT156.json"),
    "scoring_sha256": ("repo", DOCS + "/NUMERICS156.md"),
    "frozen_models_manifest_sha256": ("repo", DOCS + "/FROZEN_MODELS156.json"),
    "allocation_rules_sha256": ("repo", DOCS + "/HARNESS_RULES156.json"),
    "allocation_driver_sha256": ("repo", DOCS + "/harness156.py"),
}


def need(value, message):
    if not value:
        raise RuntimeError(message)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def hexpin(value, length=64):
    need(
        isinstance(value, str) and re.fullmatch("[0-9a-f]{%d}" % length, value),
        "invalid identity pin",
    )
    return value


def relative(value):
    need(
        isinstance(value, str) and value and "\\" not in value, "invalid relative path"
    )
    p = PurePosixPath(value)
    need(
        not p.is_absolute()
        and str(p) == value
        and all(x not in ("", ".", "..") for x in p.parts),
        "path leaves declared closure: " + value,
    )
    return p


def stamp(info):
    return {
        k: getattr(info, "st_" + k)
        for k in ("dev", "ino", "size", "mode", "mtime_ns", "ctime_ns")
    }


def member(root, name):
    p = root
    for part in relative(name).parts:
        p = p / part
        need(not p.is_symlink(), "symlink member refused: " + str(p))
    need(
        p.is_file() and p.resolve(strict=True).is_relative_to(root),
        "missing regular member: " + str(p),
    )
    return p


def stable_file(path, contents=False):
    path = Path(path)
    before = path.lstat()
    need(stat.S_ISREG(before.st_mode), "not a regular file: " + str(path))
    h = hashlib.sha256()
    blob = hashlib.sha1(b"blob " + str(before.st_size).encode() + b"\0")
    chunks = []
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        need(
            stamp(os.fstat(stream.fileno())) == stamp(before),
            "file changed before read: " + str(path),
        )
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
            blob.update(block)
            if contents:
                chunks.append(block)
        need(
            stamp(os.fstat(stream.fileno())) == stamp(before),
            "file changed during read: " + str(path),
        )
    need(
        stamp(path.lstat()) == stamp(before),
        "file path changed during read: " + str(path),
    )
    return (
        {
            "sha256": h.hexdigest(),
            "bytes": before.st_size,
            "mode": stat.S_IMODE(before.st_mode),
        },
        stamp(before),
        blob.hexdigest(),
        b"".join(chunks),
    )


def git(repo, *args, raw=False):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    result = subprocess.check_output(
        ["git", "-c", "core.fsmonitor=false", *args], cwd=repo, env=env
    )
    return result if raw else result.decode().strip()


class Closure:
    def __init__(self, repo, data):
        self.roots = {"repo": repo, "data": data}
        self.files, self.observed, self.blobs, self.jsons = {}, {}, {}, {}

    def add(self, scope, name, expected=None, size=None, json_value=False):
        need(scope in self.roots, "unknown closure scope")
        key = scope, str(relative(name))
        if key not in self.files:
            p = member(self.roots[scope], name)
            identity, before, blob, payload = stable_file(p, contents=json_value)
            self.files[key] = {"scope": scope, "path": name, **identity}
            self.observed[key] = before
            self.blobs[key] = blob
            if json_value:
                self.jsons[key] = json.loads(payload)
        elif json_value and key not in self.jsons:
            p = member(self.roots[scope], name)
            identity, before, _, payload = stable_file(p, contents=True)
            need(
                before == self.observed[key]
                and identity["sha256"] == self.files[key]["sha256"],
                "input changed before JSON read",
            )
            self.jsons[key] = json.loads(payload)
        row = self.files[key]
        if expected is not None:
            need(
                row["sha256"] == hexpin(expected), "SHA mismatch: " + scope + "/" + name
            )
        if size is not None:
            need(
                type(size) is int and size == row["bytes"],
                "size mismatch: " + scope + "/" + name,
            )
        return self.jsons[key] if json_value else row

    def rows(self):
        return [self.files[key] for key in sorted(self.files)]

    def unchanged(self):
        for (scope, name), before in self.observed.items():
            p = member(self.roots[scope], name)
            need(
                stamp(p.lstat()) == before, "input changed after validation: " + str(p)
            )

    def git_bound(self, head):
        repo = self.roots["repo"]
        need(
            git(repo, "rev-parse", "--show-object-format") == "sha1",
            "unexpected Git object format",
        )
        need(
            git(repo, "rev-parse", "HEAD") == hexpin(head, 40),
            "repository HEAD mismatch",
        )
        names = [name for scope, name in self.files if scope == "repo"]
        output = git(
            repo, "ls-tree", "-r", "-z", "--full-tree", head, "--", *names, raw=True
        )
        entries = {}
        for item in output.split(b"\0"):
            if not item:
                continue
            meta, name = item.split(b"\t", 1)
            mode, kind, blob = meta.decode().split()
            entries[name.decode()] = mode, kind, blob
        need(set(entries) == set(names), "required repo file missing from pinned HEAD")
        for name in names:
            row = self.files["repo", name]
            mode, kind, blob = entries[name]
            need(
                kind == "blob" and mode in ("100644", "100755"),
                "non-regular Git member",
            )
            need(
                blob == self.blobs["repo", name],
                "working bytes differ from pinned HEAD: " + name,
            )
            need(
                bool(int(mode, 8) & 0o111) == bool(row["mode"] & 0o111),
                "Git executable mode mismatch",
            )
        return git(repo, "rev-parse", head + "^{tree}")


def inference_ok(value):
    need(
        value["absolute_tolerance"] == 2e-5
        and value["root_source"] == "physical_root_forward",
        "inference contract differs",
    )
    for key in ("policy_max_abs_error", "value_abs_error"):
        need(
            math.isfinite(value[key]) and 0 <= value[key] <= 2e-5,
            "inference error: " + key,
        )
    need(
        all(math.isfinite(value[k]) for k in ("raw_value_python", "raw_value_native")),
        "nonfinite inference",
    )


def inspect_closure(repo, data, head, deployment_sha):
    """Read only the explicit small closure; old absolute provenance paths are data."""
    c = Closure(repo, data)
    m = c.add(
        "repo",
        DOCS + "/deployment156/MANIFEST156.json",
        deployment_sha,
        json_value=True,
    )
    need(
        m["schema"] == "origin156_optional_M_student_deployment/v1",
        "deployment schema mismatch",
    )
    need(m["status"] == "source_bound_optional_export", "deployment status mismatch")
    need(
        m["execution"]
        == {
            "arm": ARM,
            "binding_scope": "model",
            "gate": None,
            "offline_teacher_arm": "cpu_memory156",
        },
        "deployment execution contract differs",
    )
    p = c.add(
        "repo", DOCS + "/PLAN156.json", m["plan"]["sha256"], m["plan"]["bytes"], True
    )
    results = c.add(
        "repo",
        DOCS + "/RESULTS156.json",
        m["results"]["sha256"],
        m["results"]["bytes"],
        True,
    )
    lanes = p["lanes"]
    need(
        len(lanes) == len(set(lanes)) == 23
        and all(re.fullmatch("[a-z0-9_]+", x) for x in lanes),
        "lane coverage",
    )
    need(
        p["seeds"] == list(SEEDS) and p["student_labels"] == list(LABELS),
        "seed/label coverage",
    )
    need(
        m["selection"]["lanes"] == lanes
        and m["selection"]["seeds"] == list(SEEDS)
        and m["selection"]["models"] == 46
        and m["selection"]["student_label"] == "M"
        and m["selection"]["checkpoint"] == "fixed_final_update48"
        and m["selection"]["winner_or_seed_selection"] is False,
        "deployment selection changed",
    )
    need(
        results["status"] == "reconciled_descriptive_pilot"
        and results["campaign_coverage_complete"] is True
        and results["windows"] == 2
        and results["training"]["fits"] == 368
        and results["native_game_total"] == 736,
        "recorded campaign coverage mismatch",
    )
    need(results["plan_sha256"] == m["plan"]["sha256"], "result plan mismatch")
    for key in (
        "binary_sha256",
        "panel_sha256",
        "scoring_sha256",
        "contract_sha256",
        "allocation_rules_sha256",
        "allocation_driver_sha256",
    ):
        need(results[key] == p[key], "result source mismatch: " + key)
    for key, (scope, name) in PLAN_FILES.items():
        c.add(scope, name, p[key])
    release = c.add("repo", DOCS + "/RELEASE156.json", json_value=True)
    need(
        release["scientific_data"]
        and release["plan_sha256"] == m["plan"]["sha256"]
        and release["binary_sha256"] == p["binary_sha256"],
        "release identity mismatch",
    )
    need(
        c.add("repo", LANES_PLAN, json_value=True)["lanes"] == lanes,
        "inherited lane registry mismatch",
    )
    runtime = m["runtime"]
    need(set(runtime["sources"]) == set(SOURCE_MAP), "runtime source set differs")
    for key, filename in SOURCE_MAP.items():
        name = HELPER if filename is None else DOCS + "/" + filename
        identity = runtime["sources"][key]
        c.add("repo", name, identity["sha256"], identity["bytes"])
    need(
        results["analyzer_sha256"] == runtime["sources"]["analyzer"]["sha256"]
        and results["reconciler_sha256"]
        == runtime["sources"]["fit_reconciler"]["sha256"],
        "analysis source mismatch",
    )
    c.add("repo", DOCS + "/deployment156/launch.py", m["exporter_sha256"])
    c.add(
        "data", "mcts_demo156", runtime["binary"]["sha256"], runtime["binary"]["bytes"]
    )
    need(
        c.files["data", "mcts_demo156"]["mode"] & 0o111,
        "native binary is not executable",
    )
    rules = runtime["game_rule_source_snapshot"]
    need(
        rules
        and all(
            str(relative(k)).startswith("src/games/") and k.endswith(".rs")
            for k in rules
        ),
        "rule paths",
    )
    observed_rules = {
        str(x.relative_to(repo)) for x in (repo / "src/games").rglob("*.rs")
    }
    need(observed_rules == set(rules), "missing or unexpected rule source")
    for name, identity in rules.items():
        c.add("repo", name, identity["sha256"], identity["bytes"])
    need(set(p["frozen_models"]) == set(lanes), "frozen155 coverage")
    for lane, ids in p["frozen_models"].items():
        c.add("data", "frozen_models/" + lane + ".bin", ids["F"])
        c.add("data", "epoch_models/" + lane + ".bin", ids["epoch_D"])
    checks = {}
    for row in results["training"]["original_gradient_verification"]["checks"]:
        key = row["lane"], row["seed"], row["arm"]
        need(key not in checks, "duplicate recorded fit reconciliation")
        checks[key] = row
    need(
        set(checks) == {(l, s, a) for l in lanes for s in SEEDS for a in LABELS},
        "recorded fits coverage",
    )
    entries, versions = {}, set()
    for entry in m["entries"]:
        key = entry["lane"], entry["seed"]
        need(
            key not in entries and key in {(l, s) for l in lanes for s in SEEDS},
            "deployment entry coverage",
        )
        lane, seed = key
        need(
            entry["student_label"] == "M" and entry["deployment_arm"] == ARM,
            "unexpected student arm",
        )
        model_rel, fit_rel = (
            f"models/{lane}/{seed}/M.bin",
            f"provenance/{lane}/{seed}/M.fit.json",
        )
        need(
            entry["model_file"] == model_rel and entry["fit_file"] == fit_rel,
            "model/fit path mismatch",
        )
        check = checks[lane, seed, "M"]
        ids = entry["source_identities"]
        need(
            ids == check["raw"]
            and set(ids)
            == {"fit", "model", "teacher", "initial", "gradient_archive", "acceptance"},
            "original raw identity index mismatch",
        )
        mi = entry["model_identity"]
        need(mi["sha256"] == ids["model"]["sha256"], "model provenance mismatch")
        c.add("repo", DOCS + "/deployment156/" + model_rel, mi["sha256"], mi["bytes"])
        fit = c.add(
            "repo",
            DOCS + "/deployment156/" + fit_rel,
            ids["fit"]["sha256"],
            json_value=True,
        )
        need(
            fit["schema"] == "origin156_fit/v1"
            and fit["status"] == "completed"
            and fit["updates"] == 48
            and (fit["lane"], fit["seed"], fit["arm"]) == (lane, seed, "M"),
            "M fit identity",
        )
        need(
            fit["plan_sha256"] == m["plan"]["sha256"]
            and fit["selection"] == "fixed_final_update"
            and fit["changed_parameters"] > 0
            and fit["train_cpu_ns"] > 0,
            "M fit contract",
        )
        for field, source in (
            ("final_sha256", "model"),
            ("teacher_sha256", "teacher"),
            ("initial_sha256", "initial"),
        ):
            need(
                fit[field] == ids[source]["sha256"],
                "fit recorded source mismatch: " + field,
            )
        need(
            fit["model_path"] == ids["model"]["path"], "original model pointer mismatch"
        )
        for field, source in (
            ("gradient_archive", "gradient_archive"),
            ("acceptance_ledger", "acceptance"),
        ):
            need(
                all(fit[field][k] == ids[source][k] for k in ("path", "sha256")),
                "fit raw pointer mismatch: " + field,
            )
        for field, source in (
            ("fit_module", "fit_driver_sha256"),
            ("research_api", "driver_sha256"),
            ("model_helper", "helper_sha256"),
        ):
            need(
                fit["source_identities"][field]["sha256"] == p[source],
                "fit producer identity",
            )
        context, arrays = (
            check["context_reconciliation"],
            check["raw_array_reconciliation"],
        )
        need(
            context["status"] == "reconciled"
            and context["mode"] == "M"
            and context["inputs_bound"]
            and context["final_model_bound"]
            and arrays["status"] == "raw_arrays_reconciled"
            and arrays["primary_steps_checked"] == 48,
            "historical reconciliation status",
        )
        need(
            context["archive_sha256"]
            == arrays["archive_sha256"]
            == ids["gradient_archive"]["sha256"],
            "historical reconciliation archive identity",
        )
        need(
            fit["inference"] == entry["original_inference"],
            "original inference provenance",
        )
        inference_ok(fit["inference"])
        versions.add(fit["torch_version"])
        entries[key] = entry
    need(len(entries) == 46 and len(versions) == 1, "M model count/runtime mismatch")
    need(
        sum(e["model_identity"]["bytes"] for e in entries.values())
        == m["model_payload_bytes"]
        == 4881720,
        "M46 payload bytes mismatch",
    )
    tree = c.git_bound(head)
    c.unchanged()
    retention = {
        "schema": SCHEMA,
        "runner_sha256": stable_file(__file__)[0]["sha256"],
        "repository": {"head": head, "tree": tree},
        "deployment_manifest_sha256": deployment_sha,
        "original_results_sha256": m["results"]["sha256"],
        "files": c.rows(),
        "lanes": lanes,
        "seeds": list(SEEDS),
        "models": 46,
        "model_payload_bytes": m["model_payload_bytes"],
        "required_torch_version": next(iter(versions)),
        "execution": {
            "arm": ARM,
            "binding_scope": "model",
            "gate": None,
            "logical_iterations": 4,
            "physical_cap": 128,
            "queries_per_model": 1,
        },
        "original_gradient_archives_opened": 0,
        "original_absolute_raw_paths_opened": 0,
        "historical_raw_reconciliation": "recorded source-bound evidence; not rerun",
        "separate_research_inputs": {
            "P_Q_diagnostics": [
                {"lane": l, "seed": s, "arm": a}
                for l in ("go9_cn", "gomoku15_renju")
                for s in SEEDS
                for a in ("P", "Q")
            ],
            "required_by_this_runner": False,
        },
        "new_scientific_fits": 0,
        "new_scientific_games": 0,
        "allocation_credit": False,
    }
    return c, retention, m, entries


def load_context(repo, data, output):
    need(not any(k in sys.modules for k in MODULES), "fresh interpreter required")
    sys.dont_write_bytecode = True
    docs = repo / DOCS
    sys.path.insert(0, str(docs))
    common = importlib.import_module("common156")
    need(
        Path(common.__file__).resolve() == docs / "common156.py", "wrong common import"
    )
    common.D, common.ROOT, common.RUN = docs, repo, data
    common.PARENT, common.PD, common.PRUN = (
        repo,
        data / "frozen_provenance155",
        data / "frozen_provenance155",
    )
    common.PY = Path(sys.executable)
    R = importlib.import_module("research156")
    L = R.L
    need(
        R.D == docs
        and R.ROOT == repo
        and R.RUN == data
        and R.BINARY == data / "mcts_demo156",
        "rebind failed",
    )
    need(Path(L.__file__).resolve() == repo / HELPER, "wrong152 helper import")
    L.ROOT, L.RUN, L.OUT, L.BINARY = repo, data, output / "inherited152", R.BINARY
    L.ENV = common.env()
    for key in list(L.ENV):
        if key in ("PYTHONHOME", "PYTHONPATH") or key.startswith(
            ("QUARTZ153_", "QUARTZ155_")
        ):
            L.ENV.pop(key)
    L.ENV.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    defaults = list(L.Native.__init__.__defaults__)
    need(len(defaults) == 3, "unexpected152 Native signature")
    defaults[0] = R.BINARY
    L.Native.__init__.__defaults__ = tuple(defaults)
    R.guard()
    expected = {
        "common156": docs / "common156.py",
        "research156": docs / "research156.py",
        "learning152": repo / HELPER,
        "gate156": docs / "gate156.py",
        "fit156": docs / "fit156.py",
    }
    for name, path in expected.items():
        need(
            Path(sys.modules[name].__file__).resolve() == path,
            "wrong validated module: " + name,
        )
    return R


def save_new(path, value):
    payload = (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    )
    with Path(path).open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    need(stable_file(path)[0]["sha256"] == digest(payload), "output readback mismatch")
    return {"path": str(path), "sha256": digest(payload), "bytes": len(payload)}


def probe_one(R, output, entry, manifest_sha):
    lane, seed = entry["lane"], entry["seed"]
    model = R.D / "deployment156" / entry["model_file"]
    root = R.roots(lane, "calibration")[0]
    log = output / f"{lane}-{seed}.jsonl"
    need(
        not any(
            p.exists() or p.is_symlink()
            for p in (
                log,
                log.with_suffix(log.suffix + ".stderr"),
                output / f"{lane}-{seed}.json",
            )
        ),
        "probe output already exists",
    )
    record = {
        "schema": "origin156_consolidated_M_runtime_probe/v1",
        "status": "started",
        "lane": lane,
        "seed": seed,
        "arm": ARM,
        "deployment_manifest_sha256": manifest_sha,
        "model_sha256": entry["model_identity"]["sha256"],
        "root_id": root["id"],
        "new_scientific_fit": False,
        "new_scientific_game": False,
        "strength_evidence": False,
        "cpu_scope": "model load, native lifetime and inference; excludes source validation and runtime import",
    }
    native = life = None
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    try:
        net = R.L.load_net(model)
        need(
            R.L.model_identity(model)["sha256"] == record["model_sha256"],
            "model changed before load",
        )
        native = R.Native(log)
        state = native.open(
            lane, root["history"], root["initial_options"], features=True
        )
        R.L.same_state(state, root["state"])
        result = native.search(
            ARM,
            model,
            4,
            R.seed("deployment-M-fresh", lane, seed, root["id"]),
            resource="fixed_logical",
            logical_limit=4,
            physical_cap=128,
            binding_scope="model",
        )
        ctl = result["controller156"]
        need(
            result["iterations"] == 4
            and result["root_evaluator_calls"] == 1
            and result["gate_decision"] is None,
            "fresh search counts/gate mismatch",
        )
        need(
            result["client_model_identity"]["sha256"] == record["model_sha256"]
            and result["arm"] == ARM
            and result["arm_semantics"] == "cpu156_bound_fresh_exact_history",
            "search identity mismatch",
        )
        need(
            ctl["binding_scope"] == "model"
            and ctl["model_bound"]
            and not ctl["gate_bound"]
            and ctl["memory_admit"] is False
            and not ctl["controller_applicable"]
            and not ctl["trace_updated"],
            "unexpected memory/gate behavior",
        )
        need(
            result["model_load_policy"] == "bound_immutable_snapshot156"
            and sum(x["request"]["cmd"] == "bind156" for x in native.operations) == 1,
            "binding contract mismatch",
        )
        inference = R.L.check_inference(net, state, result)
        inference_ok(inference)
        record.update(
            status="implementation_verified", search=result, inference=inference
        )
    except Exception as error:
        record.update(
            status="failed", error=repr(error), traceback=traceback.format_exc()
        )
    finally:
        if native is not None:
            try:
                life = native.close()
                record["native_process"] = life
                need(life["exit_code"] == 0, "native exit failure")
            except Exception as error:
                record.update(status="failed", close_error=repr(error))
            record["answered_native_searches"] = sum(
                x["request"]["cmd"] == "search" and x["response"].get("ok") is True
                for x in native.operations
            )
            record["pending_native_search"] = (
                isinstance(native.pending, dict)
                and native.pending.get("cmd") == "search"
            )
        else:
            record.update(answered_native_searches=0, pending_native_search=False)
        if record["status"] == "implementation_verified" and (
            record["answered_native_searches"] != 1 or record["pending_native_search"]
        ):
            record.update(
                status="failed",
                accounting_error="expected one answered search and no pending request",
            )
        record.update(
            client_cpu_ns=time.process_time_ns() - cpu,
            wall_ns=time.perf_counter_ns() - wall,
        )
        record["allin_cpu_ns"] = record["client_cpu_ns"] + (
            life["cpu_ns"] if life else 0
        )
        record["cpu_complete"] = life is not None
        for name, path in (
            ("log", log),
            ("stderr", log.with_suffix(log.suffix + ".stderr")),
        ):
            if path.exists():
                record[name] = {"path": str(path), **stable_file(path)[0]}
        identity = save_new(output / f"{lane}-{seed}.json", record)
    need(
        record["status"] == "implementation_verified",
        "probe failed; receipt preserved: " + identity["path"],
    )
    return identity


def execute(args):
    need(__debug__, "Python -O is incompatible with frozen156 guards")
    repo, data = (
        Path(args.repo).resolve(strict=True),
        Path(args.data).resolve(strict=True),
    )
    output = Path(args.output).resolve()
    need(repo.is_dir() and data.is_dir(), "repository/data directory required")
    need(
        all(
            not output.is_relative_to(p) and not p.is_relative_to(output)
            for p in (repo, data)
        ),
        "output must be disjoint from repository and data",
    )
    hexpin(args.repo_head, 40)
    hexpin(args.deployment_manifest_sha256)
    output.mkdir(parents=False, exist_ok=False)
    started = {
        "schema": "origin156_consolidated_runtime_invocation/v1",
        "pid": os.getpid(),
        "repo": str(repo),
        "data": str(data),
        "output": str(output),
        "prepare_only": bool(args.prepare),
        "repo_head": args.repo_head,
        "deployment_manifest_sha256": args.deployment_manifest_sha256,
        "runner_sha256": stable_file(__file__)[0]["sha256"],
        "started_unix_ns": time.time_ns(),
    }
    save_new(output / "STARTED.json", started)
    summary = {
        **started,
        "status": "started",
        "completed_probes": 0,
        "receipts": [],
        "new_scientific_fits": 0,
        "new_scientific_games": 0,
        "strength_evidence": False,
        "allocation_credit": False,
        "full_RUN_restore_claimed": False,
    }
    try:
        c, retention, manifest, entries = inspect_closure(
            repo, data, args.repo_head, args.deployment_manifest_sha256
        )
        if args.prepare:
            need(
                args.retention_manifest is None and args.retention_sha256 is None,
                "prepare does not consume a manifest",
            )
            summary.update(
                status="retention_manifest_prepared_no_queries",
                retention_manifest=save_new(
                    output / "RETENTION_RUNTIME156.json", retention
                ),
            )
        else:
            need(
                args.retention_manifest and args.retention_sha256,
                "sealed retention manifest and SHA required",
            )
            payload_id, before, _, payload = stable_file(
                Path(args.retention_manifest), contents=True
            )
            need(
                payload_id["sha256"] == hexpin(args.retention_sha256),
                "retention manifest SHA mismatch",
            )
            need(
                json.loads(payload) == retention,
                "retention closure/source/mode identity changed",
            )
            summary["retention_manifest"] = {
                "path": str(Path(args.retention_manifest)),
                **payload_id,
            }
            R = load_context(repo, data, output)
            torch = R.L.torch_runtime()
            need(
                torch.__version__ == retention["required_torch_version"],
                "original Torch version required",
            )
            import numpy as np

            summary["runtime"] = {
                "python": sys.version,
                "executable": str(Path(sys.executable).resolve()),
                "interpreter": stable_file(Path(sys.executable).resolve())[0],
                "torch": torch.__version__,
                "numpy": np.__version__,
                "torch_threads": torch.get_num_threads(),
            }
            for lane in retention["lanes"]:
                for seed in SEEDS:
                    summary["receipts"].append(
                        probe_one(
                            R,
                            output,
                            entries[lane, seed],
                            args.deployment_manifest_sha256,
                        )
                    )
                    summary["completed_probes"] = len(summary["receipts"])
                    print(
                        json.dumps(
                            {
                                "phase": "M_probe",
                                "lane": lane,
                                "seed": seed,
                                "completed_probes": summary["completed_probes"],
                            }
                        ),
                        flush=True,
                    )
            need(summary["completed_probes"] == 46, "incomplete M46 probes")
            need(
                stamp(Path(args.retention_manifest).lstat()) == before,
                "retention manifest changed during probes",
            )
            summary["status"] = "implementation_verified"
        c.unchanged()
        need(
            git(repo, "rev-parse", "HEAD") == args.repo_head,
            "HEAD changed during validation",
        )
        summary.update(
            required_files=len(c.files),
            required_file_bytes=sum(x["bytes"] for x in c.files.values()),
            original_student_gradient_archives_opened=0,
            original_absolute_raw_paths_opened=0,
            source_and_input_stat_recheck=True,
        )
    except BaseException as error:
        summary.update(
            status="failed", error=repr(error), traceback=traceback.format_exc()
        )
        raise
    finally:
        summary["finished_unix_ns"] = time.time_ns()
        receipt = save_new(output / "SUMMARY156.json", summary)
        print(
            json.dumps(
                {
                    "status": summary["status"],
                    "summary": receipt,
                    "completed_probes": summary["completed_probes"],
                }
            ),
            flush=True,
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "data", "output", "repo-head", "deployment-manifest-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="seal required file identities; no imports/queries",
    )
    parser.add_argument("--retention-manifest")
    parser.add_argument("--retention-sha256")
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
