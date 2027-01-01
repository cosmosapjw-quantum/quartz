"""Local file/contract fixtures; these tests do not execute scientific trials."""

from pathlib import Path
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BUILD = HERE / "fixtures"
SPEC = importlib.util.spec_from_file_location(
    "compact_runtime156", HERE.parent / "consolidation_runtime156.py"
)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def h(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        value
        if isinstance(value, bytes)
        else json.dumps(value, sort_keys=True).encode()
    )
    return {
        "path": "/retired-original/" + path.name,
        "sha256": h(path.read_bytes()),
        "bytes": path.stat().st_size,
    }


class Fixture:
    def __init__(self, base):
        self.repo, self.data = base / "primary", base / "small-data-any-name"
        self.repo.mkdir()
        self.data.mkdir()
        docs = self.repo / M.DOCS
        files = {
            "common156.py": BUILD / "common156.py",
            "research156.py": BUILD / "research156.py",
            "gate156.py": BUILD / "gate156.py",
            "fit156.py": BUILD / "fit156.py",
            "harness156.py": BUILD / "harness156.py",
            "credit_results156.py": BUILD / "credit_results156.py",
            "analyze156.py": BUILD / "analyze156.py",
            "reconcile_fit156.py": BUILD / "reconcile_fit156.py",
        }
        for name, source in files.items():
            write(docs / name, source.read_bytes())
        write(self.repo / M.HELPER, (BUILD / "learning152.py").read_bytes())
        for name in (
            "EXECUTION_CONTRACT156.json",
            "NUMERICS156.md",
            "HARNESS_RULES156.json",
            "FROZEN_MODELS156.json",
        ):
            write(docs / name, {"fixture_only": True})
        write(
            docs / "deployment156/launch.py",
            (BUILD / "export_deployment156.py").read_bytes(),
        )
        self.lanes = [f"lane{i:02d}" for i in range(23)]
        write(self.repo / M.LANES_PLAN, {"lanes": self.lanes})
        rule = write(self.repo / "src/games/fixture.rs", b"// fixture rule source\n")
        for name in (
            "gate156/GATE156.json",
            "gate156/TRACE156.json",
            "gate156/BLIND156.json",
            "gate156/ACQUISITIONS156.json",
            "learning156/PANEL156.json",
            "budget156/CALIBRATION156.json",
        ):
            write(self.data / name, {"fixture_only": True})
        binary = write(self.data / "mcts_demo156", b"#!/bin/sh\nexit 99\n")
        (self.data / "mcts_demo156").chmod(0o755)
        p = {
            "lanes": self.lanes,
            "seeds": list(M.SEEDS),
            "student_labels": list(M.LABELS),
            "frozen_models": {},
        }
        for key, (scope, name) in M.PLAN_FILES.items():
            p[key] = h(
                ({"repo": self.repo, "data": self.data}[scope] / name).read_bytes()
            )
        for lane in self.lanes:
            f = write(self.data / f"frozen_models/{lane}.bin", ("F" + lane).encode())
            d = write(self.data / f"epoch_models/{lane}.bin", ("D" + lane).encode())
            p["frozen_models"][lane] = {"F": f["sha256"], "epoch_D": d["sha256"]}
        plan = write(docs / "PLAN156.json", p)
        write(
            docs / "RELEASE156.json",
            {
                "scientific_data": True,
                "plan_sha256": plan["sha256"],
                "binary_sha256": p["binary_sha256"],
            },
        )
        sources = {}
        for key, name in M.SOURCE_MAP.items():
            file = self.repo / M.HELPER if name is None else docs / name
            sources[key] = {
                "path": "/retired-original/" + file.name,
                "sha256": h(file.read_bytes()),
                "bytes": file.stat().st_size,
            }
        results = {
            "status": "reconciled_descriptive_pilot",
            "campaign_coverage_complete": True,
            "windows": 2,
            "training": {"fits": 368, "original_gradient_verification": {"checks": []}},
            "native_game_total": 736,
            "plan_sha256": plan["sha256"],
            "analyzer_sha256": sources["analyzer"]["sha256"],
            "reconciler_sha256": sources["fit_reconciler"]["sha256"],
        }
        for key in (
            "binary_sha256",
            "panel_sha256",
            "scoring_sha256",
            "contract_sha256",
            "allocation_rules_sha256",
            "allocation_driver_sha256",
        ):
            results[key] = p[key]
        inference = {
            "absolute_tolerance": 2e-5,
            "root_source": "physical_root_forward",
            "policy_max_abs_error": 0.0,
            "value_abs_error": 0.0,
            "raw_value_python": 0.0,
            "raw_value_native": 0.0,
        }
        entries = []
        for index, (lane, seed) in enumerate(
            (l, s) for l in self.lanes for s in M.SEEDS
        ):
            size = 4881720 // 46 + (index < 4881720 % 46)
            mp = f"models/{lane}/{seed}/M.bin"
            fp = f"provenance/{lane}/{seed}/M.fit.json"
            model = write(docs / "deployment156" / mp, b"M" * size)
            ids = {
                name: {"path": "/retired-original/" + name, "sha256": h(name.encode())}
                for name in ("teacher", "initial", "gradient_archive", "acceptance")
            }
            ids["model"] = {k: model[k] for k in ("path", "sha256")}
            fit = {
                "schema": "origin156_fit/v1",
                "status": "completed",
                "updates": 48,
                "lane": lane,
                "seed": seed,
                "arm": "M",
                "plan_sha256": plan["sha256"],
                "selection": "fixed_final_update",
                "changed_parameters": 1,
                "train_cpu_ns": 1,
                "final_sha256": model["sha256"],
                "teacher_sha256": ids["teacher"]["sha256"],
                "initial_sha256": ids["initial"]["sha256"],
                "model_path": ids["model"]["path"],
                "gradient_archive": {
                    **ids["gradient_archive"],
                    "bytes": 123,
                    "raw_array_bytes": 456,
                },
                "acceptance_ledger": ids["acceptance"],
                "source_identities": {
                    k: {"path": "/retired-original/" + k, "sha256": p[pk]}
                    for k, pk in (
                        ("fit_module", "fit_driver_sha256"),
                        ("research_api", "driver_sha256"),
                        ("model_helper", "helper_sha256"),
                    )
                },
                "inference": inference,
                "torch_version": "2.11.0+cpu",
            }
            fit_id = write(docs / "deployment156" / fp, fit)
            ids["fit"] = {k: fit_id[k] for k in ("path", "sha256")}
            context = {
                "status": "reconciled",
                "mode": "M",
                "inputs_bound": True,
                "final_model_bound": True,
                "archive_sha256": ids["gradient_archive"]["sha256"],
            }
            arrays = {
                "status": "raw_arrays_reconciled",
                "primary_steps_checked": 48,
                "archive_sha256": ids["gradient_archive"]["sha256"],
            }
            for arm in M.LABELS:
                results["training"]["original_gradient_verification"]["checks"].append(
                    {
                        "lane": lane,
                        "seed": seed,
                        "arm": arm,
                        "raw": ids if arm == "M" else {},
                        "context_reconciliation": context,
                        "raw_array_reconciliation": arrays,
                    }
                )
            entries.append(
                {
                    "lane": lane,
                    "seed": seed,
                    "student_label": "M",
                    "deployment_arm": M.ARM,
                    "model_file": mp,
                    "fit_file": fp,
                    "model_identity": model,
                    "source_identities": ids,
                    "original_inference": inference,
                }
            )
        result_id = write(docs / "RESULTS156.json", results)
        self.manifest = {
            "schema": "origin156_optional_M_student_deployment/v1",
            "status": "source_bound_optional_export",
            "execution": {
                "arm": M.ARM,
                "binding_scope": "model",
                "gate": None,
                "offline_teacher_arm": "cpu_memory156",
            },
            "plan": plan,
            "results": result_id,
            "selection": {
                "lanes": self.lanes,
                "seeds": list(M.SEEDS),
                "models": 46,
                "student_label": "M",
                "checkpoint": "fixed_final_update48",
                "winner_or_seed_selection": False,
            },
            "runtime": {
                "sources": sources,
                "binary": binary,
                "game_rule_source_snapshot": {"src/games/fixture.rs": rule},
            },
            "exporter_sha256": h((docs / "deployment156/launch.py").read_bytes()),
            "entries": entries,
            "model_payload_bytes": 4881720,
        }
        self.manifest_path = docs / "deployment156/MANIFEST156.json"
        self.manifest_sha = write(self.manifest_path, self.manifest)["sha256"]
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        self.commit()

    def commit(self):
        subprocess.run(["git", "add", "."], cwd=self.repo, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-qm",
                "synthetic retained closure",
            ],
            cwd=self.repo,
            check=True,
        )
        self.head = M.git(self.repo, "rev-parse", "HEAD")

    def inspect(self):
        return M.inspect_closure(self.repo, self.data, self.head, self.manifest_sha)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.f = Fixture(self.base)

    def tearDown(self):
        self.temp.cleanup()

    def test_relocated_small_closure_without_original_gradients(self):
        closure, retention, _, entries = self.f.inspect()
        self.assertEqual(len(entries), 46)
        self.assertEqual(retention["original_gradient_archives_opened"], 0)
        self.assertEqual(
            len(retention["separate_research_inputs"]["P_Q_diagnostics"]), 8
        )
        self.assertFalse(
            any(
                "gradients/" in x["path"] or "teachers/" in x["path"]
                for x in retention["files"]
            )
        )
        self.assertNotIn(
            "quartz_origin156_amortized_memory_run_20261205", str(self.f.data)
        )
        closure.unchanged()

    def test_actual_frozen_guard_import_after_rebind_without_torch(self):
        output = self.base / "import-output"
        output.mkdir()
        code = (
            "import importlib.util,sys;from pathlib import Path;"
            "s=importlib.util.spec_from_file_location('runner',sys.argv[1]);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
            "r=m.load_context(Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]));"
            "assert r.RUN.name=='small-data-any-name';assert 'torch' not in sys.modules;"
            "assert r.L.Native.__init__.__defaults__[0]==r.BINARY;assert len(r.lanes())==23;print('actual_R_guard_rebound')"
        )
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                code,
                str(HERE.parent / "consolidation_runtime156.py"),
                str(self.f.repo),
                str(self.f.data),
                str(output),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("actual_R_guard_rebound", result.stdout)

    def test_missing_frozen_model_refuses(self):
        (self.f.data / "frozen_models/lane00.bin").unlink()
        with self.assertRaisesRegex(RuntimeError, "missing regular"):
            self.f.inspect()

    def test_changed_source_refuses(self):
        p = self.f.repo / M.DOCS / "research156.py"
        p.write_bytes(p.read_bytes() + b"\n# changed\n")
        with self.assertRaisesRegex(RuntimeError, "SHA mismatch"):
            self.f.inspect()

    def test_extra_rule_refuses(self):
        write(self.f.repo / "src/games/unbound.rs", b"// unbound")
        with self.assertRaisesRegex(RuntimeError, "rule source"):
            self.f.inspect()

    def test_symlink_member_refuses(self):
        p = self.f.data / "epoch_models/lane00.bin"
        copy = self.base / "same-bytes"
        shutil.copyfile(p, copy)
        p.unlink()
        p.symlink_to(copy)
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            self.f.inspect()

    def test_wrong_head_refuses(self):
        with self.assertRaisesRegex(RuntimeError, "HEAD mismatch"):
            M.inspect_closure(self.f.repo, self.f.data, "0" * 40, self.f.manifest_sha)

    def test_changed_unpinned_release_caught_by_git(self):
        p = self.f.repo / M.DOCS / "RELEASE156.json"
        v = json.loads(p.read_bytes())
        v["unexpected"] = "working change"
        write(p, v)
        with self.assertRaisesRegex(RuntimeError, "working bytes differ"):
            self.f.inspect()

    def test_model_traversal_and_coverage_refused(self):
        self.f.manifest["entries"][0]["model_file"] = "../outside.bin"
        self.f.manifest_sha = write(self.f.manifest_path, self.f.manifest)["sha256"]
        with self.assertRaisesRegex(RuntimeError, "model/fit path mismatch"):
            self.f.inspect()

    def test_final_source_stamp_recheck(self):
        closure, _, _, _ = self.f.inspect()
        p = self.f.data / "frozen_models/lane00.bin"
        raw = p.read_bytes()
        p.write_bytes(b"X" * len(raw))
        with self.assertRaisesRegex(RuntimeError, "input changed after validation"):
            closure.unchanged()

    def test_prepare_no_import_and_bad_seal_no_execution(self):
        args = argparse.Namespace(
            repo=str(self.f.repo),
            data=str(self.f.data),
            output=str(self.base / "prepare"),
            repo_head=self.f.head,
            deployment_manifest_sha256=self.f.manifest_sha,
            prepare=True,
            retention_manifest=None,
            retention_sha256=None,
        )
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(
                M, "load_context", side_effect=AssertionError("must not import")
            ),
        ):
            prepared = M.execute(args)
        self.assertEqual(prepared["status"], "retention_manifest_prepared_no_queries")
        args.prepare = False
        args.retention_manifest = str(self.base / "prepare/RETENTION_RUNTIME156.json")
        args.retention_sha256 = "0" * 64
        args.output = str(self.base / "failed-run")
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(
                M, "load_context", side_effect=AssertionError("must not import")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "retention manifest SHA"):
                M.execute(args)
        receipt = json.loads((Path(args.output) / "SUMMARY156.json").read_bytes())
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["completed_probes"], 0)

    def test_output_scope_and_existing_directory_refused(self):
        args = argparse.Namespace(
            repo=str(self.f.repo),
            data=str(self.f.data),
            output=str(self.f.data / "unsafe"),
            repo_head=self.f.head,
            deployment_manifest_sha256=self.f.manifest_sha,
            prepare=True,
            retention_manifest=None,
            retention_sha256=None,
        )
        with self.assertRaisesRegex(RuntimeError, "disjoint"):
            M.execute(args)
        args.output = str(self.base / "exists")
        Path(args.output).mkdir()
        with self.assertRaises(FileExistsError):
            M.execute(args)

    def fake_api(self, entry, *, memory=False):
        """Protocol spy only: no NN calculation or native executable is run."""
        identity = entry["model_identity"]
        root = {
            "id": "calibration-fixture",
            "history": [1],
            "initial_options": {},
            "state": {"fixture": True},
        }
        owner = self

        class Native:
            def __init__(self, log):
                self.operations, self.pending, self.closed = [], None, False
                owner.fake_native = self
                self.log = log
                log.write_text("synthetic protocol spy\n")

            def open(self, lane, history, options, features):
                owner.assertEqual(
                    (lane, history, options, features), (entry["lane"], [1], {}, True)
                )
                return root["state"]

            def search(self, arm, model, iters, seed, **kwargs):
                owner.assertEqual((arm, iters), ("cpu_fresh156", 4))
                owner.assertEqual(
                    kwargs,
                    {
                        "resource": "fixed_logical",
                        "logical_limit": 4,
                        "physical_cap": 128,
                        "binding_scope": "model",
                    },
                )
                self.operations += [
                    {"request": {"cmd": "bind156"}, "response": {"ok": True}},
                    {"request": {"cmd": "search"}, "response": {"ok": True}},
                ]
                return {
                    "iterations": 4,
                    "root_evaluator_calls": 1,
                    "gate_decision": None,
                    "client_model_identity": identity,
                    "arm": M.ARM,
                    "arm_semantics": "cpu156_bound_fresh_exact_history",
                    "model_load_policy": "bound_immutable_snapshot156",
                    "controller156": {
                        "binding_scope": "model",
                        "model_bound": True,
                        "gate_bound": False,
                        "memory_admit": memory,
                        "controller_applicable": False,
                        "trace_updated": False,
                    },
                }

            def close(self):
                self.closed = True
                return {"exit_code": 0, "cpu_ns": 7, "fixture_only": True}

        helper = types.SimpleNamespace(
            load_net=lambda model: object(),
            model_identity=lambda model: identity,
            same_state=lambda left, right: self.assertEqual(left, right),
            check_inference=lambda net, state, result: entry["original_inference"],
        )
        return types.SimpleNamespace(
            D=self.f.repo / M.DOCS,
            L=helper,
            Native=Native,
            roots=lambda lane, split: [root],
            seed=lambda *args: 156,
        )

    def test_probe_protocol_spy_preserves_fixed_f_no_gate_contract(self):
        entry = self.f.manifest["entries"][0]
        output = self.base / "spy-success"
        output.mkdir()
        record_id = M.probe_one(
            self.fake_api(entry), output, entry, self.f.manifest_sha
        )
        record = json.loads(Path(record_id["path"]).read_bytes())
        self.assertTrue(self.fake_native.closed)
        self.assertEqual(record["answered_native_searches"], 1)
        self.assertFalse(record["new_scientific_fit"])
        self.assertFalse(record["strength_evidence"])

    def test_unexpected_memory_refused_with_closed_process_and_receipt(self):
        entry = self.f.manifest["entries"][0]
        output = self.base / "spy-failure"
        output.mkdir()
        with self.assertRaisesRegex(RuntimeError, "probe failed; receipt preserved"):
            M.probe_one(
                self.fake_api(entry, memory=True), output, entry, self.f.manifest_sha
            )
        self.assertTrue(self.fake_native.closed)
        record = json.loads(
            (output / f"{entry['lane']}-{entry['seed']}.json").read_bytes()
        )
        self.assertEqual(record["status"], "failed")
        self.assertIn("unexpected memory/gate", record["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
