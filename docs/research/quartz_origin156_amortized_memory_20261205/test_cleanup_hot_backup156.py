"""Actual temporary local cleanup fixtures; no live backup or Git access."""

import hashlib, json, os, shutil, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cleanup_hot_backup156 as c
from fixtures156 import make_package, state_for


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cleanup-hot156-test-")
        self.base = Path(self.temp.name)
        self.hot, self.ops, self.external = (
            self.base / n for n in ("hot", "ops", "external")
        )
        self.ops.mkdir()
        self.package = make_package(
            c.H,
            self.external,
            count=20,
            payloads=(b"current CAS", b"historical-only CAS"),
        )
        shutil.copytree(self.external, self.hot)
        self.rows = self.package["rows"]
        self.latest = self.package["latest"]
        self.bootstrap = {
            k: self.rows[9][k] for k in ("head", "tree", "manifest_sha", "bundle_sha")
        }
        self.bind = patch.multiple(
            c, HOT=self.hot, OPS=self.ops, EXTERNAL=self.external, LOGICAL=self.external
        )
        self.bind.start()
        self.hbind = patch.object(c.H, "BOOTSTRAP", self.bootstrap)
        self.hbind.start()
        current = set(self.package["manifests"]["C10"]["data"].values())
        union = set(self.package["sizes"])
        self.readback = dict(
            status="implementation_verified",
            stage="C10",
            head=self.latest["head"],
            tree=self.latest["tree"],
            manifest_sha256=self.latest["manifest_sha"],
            bundle_sha256=self.latest["bundle_sha"],
            publication=self.latest,
            backup_directory_used=str(self.external),
            cas_objects_checked=len(union),
            current_unique_cas_objects=len(current),
            historical_only_cas_objects_verified=len(union - current),
            historical_union_unique_bytes=sum(self.package["sizes"].values()),
            data_paths_restored=self.latest["data_files"],
            data_file_modes_and_sizes_verified=self.latest["data_files"],
            mathharness_sha256=self.latest["mathharness_sha"],
            historical_manifest_identities=[
                dict(
                    stage=r["stage"],
                    manifest=r["manifest"],
                    manifest_sha256=r["manifest_sha"],
                    data_paths=r["data_files"],
                    unique_cas_references=len(
                        set(self.package["manifests"][r["stage"]]["data"].values())
                    ),
                )
                for r in self.rows
            ],
            native_restore_probe=dict(status="implementation_verified", returncode=0),
            external_restore_probe=dict(status="implementation_verified", exit_code=0),
        )
        c.H.write_json(self.external / "READBACK-C10.json", self.readback)
        self.state = state_for(c.H, self.package, self.hot, self.external)
        c.H.write_json(self.ops / "STATE156.json", self.state)
        (self.ops / "CHECKPOINT-C09.json").write_text('{"preserve":"receipt"}\n')
        (self.ops / "failed_attempt.partial").write_bytes(
            b"preserve exact failed bytes"
        )
        (self.ops / "C10.execution.log").write_text("completed writer log\n")

    def tearDown(self):
        self.hbind.stop()
        self.bind.stop()
        self.temp.cleanup()

    def test_readback_strong_exact_stage_history_and_probes(self):
        c.check_readback(self.package, self.readback, self.external)
        cases = [
            ("status", "code_data_verified"),
            ("head", "0" * 40),
            ("manifest_sha256", "0" * 64),
            ("cas_objects_checked", 1),
            ("historical_only_cas_objects_verified", 0),
            ("historical_union_unique_bytes", 0),
            ("backup_directory_used", str(self.hot)),
            ("data_file_modes_and_sizes_verified", 0),
            (
                "native_restore_probe",
                dict(status="implementation_verified", returncode=1),
            ),
            (
                "external_restore_probe",
                dict(status="implementation_verified", exit_code=1),
            ),
        ]
        for key, bad in cases:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                c.check_readback(
                    self.package, dict(self.readback, **{key: bad}), self.external
                )

    def test_scope_and_new_unverified_paths_prevent_purge(self):
        snapshot = c.scan_tree(self.ops)
        with self.assertRaisesRegex(RuntimeError, "outside"):
            c.purge_exact(self.external, c.scan_tree(self.external))
        (self.ops / "new-unverified").write_text("keep")
        with self.assertRaisesRegex(RuntimeError, "changed before deletion"):
            c.purge_exact(self.ops, snapshot)
        self.assertTrue((self.ops / "STATE156.json").exists())

    def test_actual_open_writer_observed(self):
        with (self.ops / "live.log").open("w"):
            result = c.process_references((self.hot, self.ops))
            self.assertTrue(
                any(
                    x["pid"] == os.getpid()
                    and any(r[0] == "fd" for r in x["references"])
                    for x in result["observed_users"]
                )
            )
            self.assertFalse(result["complete_process_census"])

    def test_cleanup_archives_all_OPS_before_deleting_only_HOT_OPS(self):
        ops_before = {p.name: p.read_bytes() for p in self.ops.iterdir()}
        unrelated = self.base / "protected"
        unrelated.write_text("remain")
        no_users = dict(
            observed_users=[],
            protected_or_unreadable_processes=[],
            complete_process_census=False,
            root_controlled_writers_quiescent_acknowledged=True,
        )
        with patch.object(c, "process_references", return_value=no_users):
            result = c.cleanup()
        self.assertEqual(result["status"], "verified_duplicates_removed")
        self.assertEqual(result["removed_paths"], [str(self.hot), str(self.ops)])
        self.assertFalse(self.hot.exists())
        self.assertFalse(self.ops.exists())
        self.assertTrue(self.external.exists())
        self.assertFalse(self.external.is_symlink())
        archive = Path(result["archived_ops_directory"])
        self.assertEqual(
            {p.name: p.read_bytes() for p in archive.iterdir()}, ops_before
        )
        self.assertEqual(result["verification_counts"]["HOT_CAS_fully_hashed"], 2)
        self.assertEqual(
            result["verification_counts"]["OPS_files_archived_and_hashed"],
            len(ops_before),
        )
        self.assertTrue((archive.parent / "BEFORE_DELETE.json").is_file())
        self.assertTrue((archive.parent / "RESULT.json").is_file())
        self.assertEqual(unrelated.read_text(), "remain")

    def test_changed_external_CAS_blocks_cleanup(self):
        key = next(iter(self.package["sizes"]))
        (self.external / "objects" / key).write_bytes(b"X" * self.package["sizes"][key])
        with patch.object(
            c, "process_references", return_value=dict(observed_users=[])
        ):
            with self.assertRaisesRegex(RuntimeError, "external CAS changed"):
                c.cleanup()
        self.assertTrue(self.hot.exists())
        self.assertTrue(self.ops.exists())

    def test_wrong_R10_identity_or_weak_readback_blocks_cleanup(self):
        original = dict(self.state["bootstrap"])
        self.state["bootstrap"] = dict(original, head="0" * 40)
        c.H.write_json(self.ops / "STATE156.json", self.state)
        with self.assertRaisesRegex(RuntimeError, "R10 bootstrap provenance"):
            c.cleanup()
        self.state["bootstrap"] = original
        c.H.write_json(self.ops / "STATE156.json", self.state)
        c.H.write_json(
            self.external / "READBACK-C10.json",
            dict(self.readback, status="code_data_verified"),
        )
        with self.assertRaisesRegex(RuntimeError, "full C10 restore"):
            c.cleanup()
        self.assertTrue(self.hot.exists())
        self.assertTrue(self.ops.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
