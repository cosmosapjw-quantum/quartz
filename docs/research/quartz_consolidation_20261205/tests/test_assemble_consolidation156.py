"""Synthetic local file-list fixtures; no archive, deletion, remote, or science."""

from contextlib import ExitStack
from pathlib import Path
import argparse
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


HERE = Path(__file__).parent
A = module(HERE.parent / "assemble_consolidation156.py", "assemble156_tests")
G = module(HERE.parent / "consolidate156.py", "original_generic156_tests")


class AssembleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.top = Path(self.tmp.name)
        self.base = self.top / "research"
        self.repo = self.top / "projects/quartz"
        self.active = self.base / "quartz_current_data_20261205"
        self.current = self.base / "quartz_origin156_amortized_memory_20261205"
        self.data = self.base / "quartz_origin156_amortized_memory_run_20261205"
        self.ops = self.base / "quartz_origin156_operations_20261205"
        self.ext = self.top / "external/quartz_origin156_amortized_memory_backups"
        self.ext155 = self.ext.with_name("quartz_origin155_causal_memory_backups")
        self.probe = self.ext.with_name("quartz_origin156_fs_probe_20261205")
        self.hot = self.base / "quartz_origin156_backup_hot_20261205"
        self.hotops = self.hot.with_name(self.hot.name + "_operations")
        self.env = self.base / "quartz_p2_env_20261201"
        self.uv = self.top / "uv/python"
        self.old = self.base / "quartz_old_run"
        self.mqft = self.base / "mqft_quartz_Q03_20261130"
        for p in (
            self.repo,
            self.active,
            self.data,
            self.ops,
            self.ext,
            self.ext155,
            self.probe,
            self.env,
            self.uv,
            self.old,
            self.mqft,
            self.hot,
            self.hotops,
        ):
            p.mkdir(parents=True)
        self.g("init", "--quiet", "-b", "fixture")
        self.g("config", "user.name", "Local fixture")
        self.g("config", "user.email", "fixture@example.invalid")
        self.put(self.repo / "README", b"fixture source\n")
        self.g("add", "README")
        self.g("commit", "--quiet", "-m", "fixture")
        self.head = self.g("rev-parse", "HEAD")
        self.tree = self.g("rev-parse", "HEAD^{tree}")
        self.g("worktree", "add", "--quiet", "--detach", str(self.current), self.head)
        self.context = self.repo / A.CONTEXT
        self.put(self.context, b"private context\n")
        for name in ("results", "artifacts", "tmp", "target", ".pytest_cache"):
            self.put(self.repo / name / "owned", b"regenerable\n")
        self.oldfile = self.old / "RESULT.json"
        self.j(self.oldfile, {"original": "receipt"})
        self.history_dir = self.ops / "history"
        self.history_dir.mkdir()
        self.hist = self.history_dir / "HISTORY_SELECTION156.json"
        self.history = dict(
            schema="quartz_historical_retention_selection/v1",
            status="selected_not_archived_or_deleted",
            sources=[
                self.selected(self.oldfile, "history/old/RESULT.json"),
                self.selected(self.context, "history/main/context.md"),
            ],
        )
        self.j(self.hist, self.history)
        self.sibdir = self.repo.parent / "quartz_previous_backups"
        self.sibdir.mkdir()
        self.sibfile = self.sibdir / "COMMIT.txt"
        self.put(self.sibfile, b"fixture commit\n")
        self.siblink = self.repo.parent / "quartz_origin155_backups"
        self.siblink.symlink_to(self.ext155, target_is_directory=True)
        self.sibling = dict(
            schema="quartz_sibling_backup_inventory/v1",
            roots=[
                dict(
                    path=str(p),
                    kind="symlink" if p.is_symlink() else "directory",
                    dev=p.lstat().st_dev,
                    ino=p.lstat().st_ino,
                )
                for p in (self.sibdir, self.siblink)
            ],
            retention_candidates=[
                dict(
                    source=str(self.sibfile),
                    archive_path="legacy_backups/COMMIT.txt",
                    bytes=self.sibfile.stat().st_size,
                    role="legacy_backup_receipt_or_source",
                )
            ],
        )
        self.sibling_path = self.ops / "SIBLING.json"
        self.j(self.sibling_path, self.sibling)
        self.legacy_dir = self.ops / "legacy"
        self.legacy_dir.mkdir()
        legacy_rows = []
        for i in range(22):
            p = self.legacy_dir / f"{i}.json"
            self.j(p, {"retained_fixture": i})
            legacy_rows.append(
                dict(
                    source=str(p),
                    archive_path="legacy_unique/" + p.name,
                    role="unique_legacy_receipt",
                    sha256=A.digest(p.read_bytes()),
                    bytes=p.stat().st_size,
                )
            )
        self.legacy_path = self.legacy_dir / "LEGACY_UNIQUE_COMPACTION156.json"
        self.j(
            self.legacy_path,
            dict(
                schema="quartz_legacy_unique_compaction/v1",
                all30_payloads_verified=True,
                sources=legacy_rows,
            ),
        )

        def invrow(p):
            s = p.lstat()
            return dict(
                path=str(p), dev=s.st_dev, root_inode=s.st_ino, start_mode=s.st_mode
            )

        self.inventory = dict(
            schema="origin156_quartz_consolidation_inventory/v1",
            roots=[invrow(p) for p in (self.repo, self.old, self.env, self.ext155)],
            build_env_cache_candidates=[dict(path=str(self.repo / ".pytest_cache"))],
            mqft_quartz_top_level_only=[dict(path=str(self.mqft))],
        )
        self.inventory_path = self.ops / "INVENTORY.json"
        self.j(self.inventory_path, self.inventory)
        self.put(self.data / "weights.bin", b"fake model bytes")
        self.j(self.data / "cost156/cells/one.json", {"raw_structured_evidence": True})
        data_map, meta = {}, {}
        for p in self.data.rglob("*"):
            if p.is_file():
                rel = p.relative_to(self.data).as_posix()
                data_map[rel] = A.digest(p.read_bytes())
                meta[rel] = dict(
                    bytes=p.stat().st_size,
                    mode=stat.S_IMODE(p.stat().st_mode),
                    restore_type="regular_file_from_verified_bytes",
                )
        self.c10 = dict(
            stage="C10",
            head=self.head,
            tree=self.tree,
            data_meta_schema="origin156_run_file_metadata/v1",
            data=data_map,
            data_meta=meta,
        )
        publications = []
        for stage in A.ORDER:
            name = "MANIFEST-" + stage + ".json"
            self.j(
                self.ext / name,
                self.c10
                if stage == "C10"
                else dict(stage=stage, head=self.head, tree=self.tree),
            )
            publications.append(
                dict(
                    stage=stage,
                    head=self.head,
                    remote=self.head,
                    tree=self.tree,
                    manifest=name,
                    manifest_sha=A.digest((self.ext / name).read_bytes()),
                )
            )
        self.c10_path = self.ext / "MANIFEST-C10.json"
        self.c10_sha = A.digest(self.c10_path.read_bytes())
        self.put(
            self.ext / "PUBLICATION156.jsonl",
            b"".join((json.dumps(x) + "\n").encode() for x in publications),
        )
        self.j(
            self.ext / "READBACK-C10.json",
            dict(
                status="implementation_verified",
                head=self.head,
                manifest_sha256=self.c10_sha,
            ),
        )
        self.closure = dict(
            schema="origin156_final_operational_closure/v1",
            status="twenty_stages_published_external_restore_verified_duplicates_removed",
            head=self.head,
            stage_order=A.ORDER,
            publication_stages=20,
            drift_watchdog_stages=20,
            git_remote_head_verified=True,
            git_worktree_clean=True,
            parent_worktree_unchanged=True,
            restored={
                "native_status": "implementation_verified",
                "external_status": "implementation_verified",
            },
        )
        self.j(self.ext / "FINAL_CLOSURE156.json", self.closure)
        self.j(self.ops / "FINAL_CLOSURE156.json", self.closure)
        self.j(
            self.ops / "CI_FINAL_OBSERVATION156.json",
            dict(
                commit=self.head, all_observed_jobs_completed=True, all_ci_green=False
            ),
        )
        self.j(self.ops / "ci_final156/job.json", {"observed_fixture_job": "failed"})
        self.qdir = self.ops / "qmc_guard156/fixture-session"
        self.j(
            self.qdir / "PLAN.json",
            dict(schema="origin156_exact_QMC_pause_plan/v1", session="fixture-session"),
        )
        self.j(
            self.qdir / "RESULT.json",
            dict(
                schema="origin156_exact_QMC_pause_result/v1",
                session="fixture-session",
                plan_sha256=A.digest((self.qdir / "PLAN.json").read_bytes()),
                status="released",
            ),
        )
        self.env_records = {}
        for name, raw in (
            ("REPRODUCIBLE_ENVIRONMENT156.json", b'{"fixture":true}\n'),
            ("requirements-retained156.txt", b"fixture==0\n"),
        ):
            self.put(self.ops / "consolidation156" / name, raw)
            self.env_records[name] = A.digest(raw), len(raw)
        self.bundle = self.ops / "fixture.bundle"
        self.put(self.bundle, b"not a real bundle; assembler schema fixture only\n")
        self.bundle_receipt = self.ops / "BUNDLE.json"
        refs = dict(
            line.split("\0")
            for line in self.g(
                "for-each-ref", "--format=%(refname)%00%(objectname)"
            ).splitlines()
        )
        bid = A.read_file(self.bundle)[1]
        self.j(
            self.bundle_receipt,
            dict(
                schema="origin156_git_bundle/v1",
                status="bundle_created_pending_independent_restore",
                bundle=bid,
                source=dict(
                    head=self.head, common_git_dir=str(self.repo / ".git"), refs=refs
                ),
                included_worktree_tips=[self.head],
            ),
        )
        self.put(
            self.active / "data/weights.bin", (self.data / "weights.bin").read_bytes()
        )
        self.j(
            self.active / "RETENTION_RUNTIME156.json",
            {"schema": "fixture_retention_only"},
        )
        self.j(self.active / "EXCLUSION157.json", {"fixture_projection_only": True})
        runtime = A.read_file(self.active / "RETENTION_RUNTIME156.json")[1]
        projection = A.read_file(self.active / "EXCLUSION157.json")[1]
        # Actual save_new projection identities omit mode; retain that boundary.
        projection.pop("mode")
        projection.pop("stat")
        runtime["relative_to_dependency_index"] = "RETENTION_RUNTIME156.json"
        projection["relative_to_dependency_index"] = "EXCLUSION157.json"
        self.index = dict(
            schema="origin157_dependency_selection/v1",
            status="active_bytes_and_import_closure_verified_no_scientific_trials",
            maintenance_repository={"head": self.head},
            original_C10={"head": self.head, "manifest": {"sha256": self.c10_sha}},
            active_data_root=str(self.active / "data"),
            runtime_retention=runtime,
            exclusion_projection=projection,
            active_data=[self.data_row("weights.bin")],
            archive_only_data=[self.data_row("cost156/cells/one.json")],
        )
        self.index_path = self.active / "NEXT157_DEPENDENCY_INDEX.json"
        self.j(self.index_path, self.index)
        self.auxroots = [
            self.top / "dropbox/FRG.pdf",
            self.top / "dropbox/FRG.zip",
            self.top / "audit/audit.json",
            self.top / "temp/audit.json",
            self.top / "metadata/old_worktree",
        ]
        auxfiles = self.auxroots[:4] + [
            self.auxroots[4] / "default.log",
            self.auxroots[4] / "worktree_receipt.json",
        ]
        rows = []
        for i, p in enumerate(auxfiles):
            self.put(
                p,
                b"duplicate audit bytes\n"
                if i in (2, 3)
                else ("auxiliary fixture " + str(i)).encode(),
            )
            ident = A.read_file(p)[1]
            rows.append(
                {
                    "source": str(p),
                    "sha256": ident["sha256"],
                    "bytes": ident["bytes"],
                    "mode": ident["mode"],
                    "expected_stat": ident["stat"],
                }
            )
        self.auxpath = self.ops / "consolidation156/AUXILIARY_SCOPE156.json"
        self.j(
            self.auxpath,
            {
                "schema": "quartz_auxiliary_scope156/v1",
                "sources": rows,
                "cross_project_MQFT_zip_left_in_place": True,
            },
        )
        self.auxsha = A.digest(self.auxpath.read_bytes())
        self.output = self.ops / "assembly"
        self.args = argparse.Namespace(
            repo=str(self.repo),
            repo_head=self.head,
            active=str(self.active),
            inventory=str(self.inventory_path),
            c10_manifest=str(self.c10_path),
            c10_sha256=self.c10_sha,
            history_selection=str(self.hist),
            sibling_backups=str(self.sibling_path),
            legacy_unique=str(self.legacy_path),
            bundle=str(self.bundle),
            bundle_receipt=str(self.bundle_receipt),
            qmc_guard_session="fixture-session",
            output=str(self.output),
            ops=str(self.ops),
            original_data=str(self.data),
            external156=str(self.ext),
            auxiliary_scope=str(self.auxpath),
            inventory_sha256=None,
            history_selection_sha256=None,
            sibling_backups_sha256=None,
            legacy_unique_sha256=None,
            bundle_receipt_sha256=None,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def g(self, *args):
        return (
            subprocess.check_output(
                ["git", "-C", str(self.repo), *args], stderr=subprocess.PIPE
            )
            .decode()
            .strip()
        )

    def put(self, path, raw):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    def j(self, path, value):
        self.put(path, A.encoded(value))

    def selected(self, path, name):
        return dict(
            source=str(path),
            archive_path=name,
            role="historical_receipt",
            expected_stat=A.stamp(path.lstat()),
        )

    def data_row(self, name):
        return dict(
            scope="data",
            path=name,
            sha256=self.c10["data"][name],
            bytes=self.c10["data_meta"][name]["bytes"],
            mode=self.c10["data_meta"][name]["mode"],
        )

    def boundaries(self):
        stack = ExitStack()
        values = dict(
            BASE=self.base,
            PRIMARY=self.repo,
            CURRENT=self.current,
            DATA=self.data,
            OPS=self.ops,
            EXTERNAL=self.ext,
            EXTERNAL155=self.ext155,
            PROBE=self.probe,
            HOT=self.hot,
            HOTOPS=self.hotops,
            LIVE_ENV=self.env,
            UV_PYTHON=self.uv,
            ENVIRONMENT_FILES=self.env_records,
            AUXILIARY_ROOTS=self.auxroots,
            AUXILIARY_SHA=self.auxsha,
        )
        for key, value in values.items():
            stack.enter_context(patch.object(A, key, value))
        return stack

    def run_assembly(self):
        with self.boundaries():
            return A.assemble(self.args)

    def test_complete_synthetic_lists_match_original_generic_schemas(self):
        result = self.run_assembly()
        plan = json.loads((self.output / "ARCHIVE_PLAN156.json").read_bytes())
        request = json.loads((self.output / "CLEANUP_REQUEST156.json").read_bytes())
        self.assertEqual(len(G.validate_rows(plan)), result["archive_files"])
        with (
            patch.object(G, "PRIMARY", self.repo),
            patch.object(G, "CURRENT", self.current),
            patch.object(
                G,
                "PERMANENT",
                [self.repo / ".git", self.env, self.uv, self.ops, self.active],
            ),
        ):
            G.safe_targets(request["paths"], request["protected_roots"], True)
        self.assertEqual(request["paths"][-1]["path"], str(self.current))
        kinds = {r["path"]: r["kind"] for r in request["paths"]}
        self.assertEqual(kinds[str(self.current)], "worktree")
        self.assertEqual(kinds[str(self.siblink)], "symlink")
        self.assertNotIn(str(self.env), kinds)
        self.assertNotIn(str(self.mqft), kinds)
        self.assertEqual(sum(r["role"] == "git_bundle" for r in plan["files"]), 1)
        self.assertEqual(
            sum(r["role"] == "git_bundle_receipt" for r in plan["files"]), 1
        )
        self.assertFalse(result["archive_created"])
        self.assertEqual(result["deleted_files"], 0)
        self.assertFalse(result["recursive_cleanup_scan"])
        self.assertEqual(self.g("rev-parse", "HEAD"), self.head)
        self.assertTrue(
            self.oldfile.exists() and self.siblink.is_symlink() and self.ext155.exists()
        )
        self.assertEqual(
            sum(r["source"].endswith("FINAL_CLOSURE156.json") for r in plan["files"]), 1
        )
        self.assertEqual(
            sum(r["role"] == "unique_auxiliary_theory_or_audit" for r in plan["files"]),
            5,
        )
        self.assertIn(str(self.hot), kinds)
        self.assertIn(str(self.hotops), kinds)
        self.assertEqual(kinds[str(self.auxroots[0])], "file")

    def test_C10_archive_only_metadata_mismatch_refuses(self):
        self.index["archive_only_data"][0]["bytes"] += 1
        self.j(self.index_path, self.index)
        with self.assertRaisesRegex(RuntimeError, "C10 data mode/size"):
            self.run_assembly()
        self.assertFalse(self.output.exists())

    def test_original_failed_closure_refuses(self):
        self.closure["status"] = "failed"
        self.j(self.ext / "FINAL_CLOSURE156.json", self.closure)
        with self.assertRaisesRegex(RuntimeError, "operational closure incomplete"):
            self.run_assembly()

    def test_active_projection_pin_change_refuses(self):
        self.j(self.active / "EXCLUSION157.json", {"changed": True})
        with self.assertRaisesRegex(RuntimeError, "control-file pin"):
            self.run_assembly()

    def test_sibling_selection_cannot_escape_inventory(self):
        self.sibling["retention_candidates"][0]["source"] = str(self.oldfile)
        self.j(self.sibling_path, self.sibling)
        with self.assertRaisesRegex(RuntimeError, "outside its explicit inventory"):
            self.run_assembly()

    def test_archive_path_collision_refuses(self):
        self.sibling["retention_candidates"][0]["archive_path"] = self.history[
            "sources"
        ][0]["archive_path"]
        self.j(self.sibling_path, self.sibling)
        with self.assertRaisesRegex(RuntimeError, "duplicate archive path"):
            self.run_assembly()

    def test_same_source_is_retained_once_with_alias_provenance(self):
        duplicate = dict(self.history["sources"][0], archive_path="history/alias.json")
        self.history["sources"].append(duplicate)
        self.j(self.hist, self.history)
        self.run_assembly()
        plan = json.loads((self.output / "ARCHIVE_PLAN156.json").read_bytes())
        self.assertEqual(
            sum(r["source"] == str(self.oldfile) for r in plan["files"]), 1
        )
        self.assertEqual(
            sum(
                x["source"] == str(self.oldfile)
                for x in plan["policy"]["source_aliases"]
            ),
            1,
        )

    def test_active_symlink_directory_refuses_without_following(self):
        (self.active / "escape").symlink_to(self.old, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "symlink directory"):
            self.run_assembly()

    def test_changed_prior_selection_identity_refuses(self):
        self.put(self.oldfile, b"changed bytes")
        with self.assertRaisesRegex(RuntimeError, "prior selection identity"):
            self.run_assembly()

    def test_literal_source_symlink_refuses(self):
        link = self.old / "link.json"
        link.symlink_to(self.oldfile)
        with self.assertRaisesRegex(RuntimeError, "symlink leaf"):
            A.Files().add(link, "x.json", "fixture")

    def test_tracked_generated_tree_refuses_cleanup_request(self):
        self.g("add", "results/owned")
        with (
            self.boundaries(),
            self.assertRaisesRegex(RuntimeError, "tracked file in generated"),
        ):
            A.cleanup_request(
                self.inventory,
                self.sibling,
                self.repo,
                self.active,
                self.ops,
                self.data,
                self.ext,
                A.worktrees(self.repo),
                self.output,
            )

    def test_missing_old_root_recorded_not_requested(self):
        missing = self.base / "quartz_already_removed"
        self.inventory["roots"].append(
            dict(
                path=str(missing), dev=0, root_inode=0, start_mode=stat.S_IFDIR | 0o700
            )
        )
        with self.boundaries():
            r = A.cleanup_request(
                self.inventory,
                self.sibling,
                self.repo,
                self.active,
                self.ops,
                self.data,
                self.ext,
                A.worktrees(self.repo),
                self.output,
            )
        self.assertNotIn(str(missing), [x["path"] for x in r["paths"]])
        self.assertTrue(
            any(
                x["path"] == str(missing)
                and x["action"] == "already_absent_not_requested"
                for x in r["dispositions"]
            )
        )

    def test_alternate_closed_backup_metadata_path_is_explicit(self):
        alternate = self.base / "quartz_closed_backup_on_healthy_device"
        shutil.copytree(self.ext, alternate)
        self.args.external156 = str(alternate)
        self.args.c10_manifest = str(alternate / "MANIFEST-C10.json")
        self.run_assembly()
        plan = json.loads((self.output / "ARCHIVE_PLAN156.json").read_bytes())
        request = json.loads((self.output / "CLEANUP_REQUEST156.json").read_bytes())
        pub = next(
            x
            for x in plan["files"]
            if x["archive_path"] == "publication156/PUBLICATION156.jsonl"
        )
        self.assertEqual(pub["source"], str(alternate / "PUBLICATION156.jsonl"))
        self.assertIn(str(alternate), [x["path"] for x in request["paths"]])
        self.assertIn(str(self.ext), [x["path"] for x in request["paths"]])

    def test_SSD_closure_contract_is_exact_in_both_consumers(self):
        value = dict(
            self.closure,
            schema="origin156_ssd_operational_closure/v1",
            status="twenty_stages_published_ssd_restore_verified_usb_copy_incomplete",
            backup_media={
                "checkpoint_path": str(self.hot),
                "independent_physical_device": False,
                "usb_completion": False,
            },
            pinned_full_restore_verified=True,
            actual_candidates=20,
            actual_empirical_events=9,
            final_weights={str(i): 0.05 for i in range(20)},
            source_pins={
                "restore156.py": {
                    "sha256": "afa53baa06f8a8da70b6103ee5ddd64bd43d013240ec8ae3cd4226c515619ab0"
                }
            },
            recovery_evidence={
                "STOP_V3_VERIFIED156.json": {
                    "sha256": "3b75746c111b71177812d982512d9cc532c07e6131fa8e3143610790298525e7"
                }
            },
            immutable_legacy_STATE={
                "sha256": "eeed6b94e2a2cb14dbfa416be62eec08b0c737173603b931a705e66630a36df2"
            },
            storage_policy={
                "declaration": {
                    "protocol": "origin156_explicit_same_device_ssd_checkpoint/v1"
                }
            },
            restored={
                **self.closure["restored"],
                "paths": 1,
                "file_modes_and_sizes_verified": 1,
                "post_probe_paths_verified": 1,
            },
        )
        with self.boundaries(), patch.object(G, "BASE", self.base):
            self.assertEqual(
                A.validate_original_closure(value), G.validate_original_closure(value)
            )
            value["backup_media"]["independent_physical_device"] = True
            for validate in (A.validate_original_closure, G.validate_original_closure):
                with self.assertRaisesRegex(RuntimeError, "SSD media"):
                    validate(value)
            value["backup_media"]["independent_physical_device"] = False
            value["restored"]["post_probe_paths_verified"] = 0
            for validate in (A.validate_original_closure, G.validate_original_closure):
                with self.assertRaisesRegex(RuntimeError, "post-probe"):
                    validate(value)

    def test_exact_auxiliary_parent_does_not_allow_unlisted_neighbor(self):
        neighbor = self.auxroots[0].with_name("unrelated.pdf")
        self.put(neighbor, b"preserve")
        with patch.object(G, "AUXILIARY_RETIREMENT", self.auxroots):
            G.safe_targets([{"path": str(self.auxroots[0])}], allow_closed=True)
            with self.assertRaisesRegex(RuntimeError, "exact auxiliary"):
                G.safe_targets([{"path": str(neighbor)}], allow_closed=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
