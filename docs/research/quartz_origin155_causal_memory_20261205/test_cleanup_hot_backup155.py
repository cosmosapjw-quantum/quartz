"""Local cleanup fixtures only; no actual HOT/OPS or external archive is accessed."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location(
    "cleanup_hot155_tested", HERE / "cleanup_hot_backup155.py"
)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cleanup-hot155-test-")
        self.base = Path(self.temp.name)
        self.hot, self.ops, self.external = (
            self.base / x for x in ("hot", "ops", "external")
        )
        for p in (self.hot, self.ops, self.external):
            p.mkdir()
        self.logical = self.base / "logical"
        self.logical.symlink_to(self.external, target_is_directory=True)
        self.rows = []
        self.manifests = {}
        contents = (b"current CAS", b"historical-only CAS")
        self.sizes = {hashlib.sha256(b).hexdigest(): len(b) for b in contents}
        for root in (self.hot, self.external):
            (root / "objects").mkdir()
            for raw in contents:
                (root / "objects" / hashlib.sha256(raw).hexdigest()).write_bytes(raw)
        digests = list(self.sizes)
        for index, stage in enumerate(
            f"{k}{n:02}" for k in ("R", "C") for n in range(1, 11)
        ):
            row = dict(
                stage=stage,
                head=f"{index + 1:040x}",
                tree=f"{index + 101:040x}",
                manifest="MANIFEST-" + stage + ".json",
                manifest_sha=f"{index + 1:064x}",
                bundle=stage + ".bundle",
                bundle_sha=f"{index + 201:064x}",
                data_files=1,
                mathharness_sha="7" * 64,
            )
            if stage == "C08":
                row.update(c.H.C08)
            self.rows.append(row)
            self.manifests[stage] = {
                "data": {"payload": digests[1] if stage == "R01" else digests[0]}
            }
        self.publication = "".join(json.dumps(r) + "\n" for r in self.rows)
        self.pubsha = hashlib.sha256(self.publication.encode()).hexdigest()
        for root in (self.hot, self.external):
            (root / "PUBLICATION155.jsonl").write_text(self.publication)
        self.package = dict(
            rows=self.rows,
            latest=self.rows[-1],
            manifests=self.manifests,
            sizes=self.sizes,
            publication_text=self.publication,
            publication_sha=self.pubsha,
        )
        latest = self.rows[-1]
        self.readback = dict(
            status="implementation_verified",
            stage="C10",
            head=latest["head"],
            tree=latest["tree"],
            manifest_sha256=latest["manifest_sha"],
            bundle_sha256=latest["bundle_sha"],
            publication=latest,
            backup_directory_used=str(self.external),
            cas_objects_checked=2,
            current_unique_cas_objects=1,
            historical_only_cas_objects_verified=1,
            historical_union_unique_bytes=sum(self.sizes.values()),
            data_paths_restored=1,
            data_file_modes_and_sizes_verified=1,
            mathharness_sha256=latest["mathharness_sha"],
            historical_manifest_identities=[
                dict(
                    stage=r["stage"],
                    manifest=r["manifest"],
                    manifest_sha256=r["manifest_sha"],
                    data_paths=1,
                    unique_cas_references=1,
                )
                for r in self.rows
            ],
            native_restore_probe=dict(status="implementation_verified", returncode=0),
            external_restore_probe=dict(status="implementation_verified", exit_code=0),
        )
        c.H.write_json(self.external / "READBACK-C10.json", self.readback)
        c.H.write_json(
            self.ops / "STATE155.json",
            dict(
                hot_path=str(self.hot),
                external_path=str(self.external),
                last_external_stage="C10",
                external_publication_text=self.publication,
                external_publication_sha=self.pubsha,
                external_cas_stats={
                    digest: c.H.stamp(self.external / "objects" / digest)
                    for digest in self.sizes
                },
            ),
        )
        (self.ops / "CHECKPOINT-C09.json").write_text(
            '{"preserve":"unmirrored receipt"}\n'
        )
        (self.ops / "failed_attempt.partial").write_bytes(
            b"preserve exact failed bytes"
        )
        (self.ops / "C10.execution.log").write_text("completed writer log\n")

    def tearDown(self):
        self.temp.cleanup()

    def test_readback_binds_exact_stage_publication_and_history_count(self):
        c.check_readback(self.package, self.readback, self.external)
        for key, bad in (
            ("status", "failed"),
            ("head", "0" * 40),
            ("manifest_sha256", "0" * 64),
            ("cas_objects_checked", 1),
            ("historical_only_cas_objects_verified", 0),
            ("historical_union_unique_bytes", 0),
            ("backup_directory_used", str(self.hot)),
        ):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                c.check_readback(
                    self.package, {**self.readback, key: bad}, self.external
                )

    def test_scope_and_new_unverified_paths_prevent_purge(self):
        before = c.scan_tree(self.ops)
        with patch.multiple(c, HOT=self.hot, OPS=self.ops):
            with self.assertRaisesRegex(RuntimeError, "outside"):
                c.purge_exact(self.external, c.scan_tree(self.external))
            (self.ops / "new-unverified").write_text("keep")
            with self.assertRaisesRegex(RuntimeError, "changed before deletion"):
                c.purge_exact(self.ops, before)
        self.assertTrue((self.ops / "STATE155.json").exists())
        self.assertTrue((self.ops / "new-unverified").exists())

    def test_actual_open_OPS_writer_is_observed(self):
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

    def test_cleanup_archives_every_OPS_file_then_removes_only_fixed_duplicates(self):
        ops_before = {p.name: p.read_bytes() for p in self.ops.iterdir()}
        unrelated = self.base / "protected"
        unrelated.write_text("remain untouched")
        no_users = dict(
            observed_users=[],
            protected_or_unreadable_processes=[],
            complete_process_census=False,
            root_controlled_writers_quiescent_acknowledged=True,
        )
        with (
            patch.multiple(
                c,
                HOT=self.hot,
                OPS=self.ops,
                EXTERNAL=self.external,
                LOGICAL=self.logical,
            ),
            patch.object(c.H, "package", return_value=self.package),
            patch.object(c, "process_references", return_value=no_users),
        ):
            result = c.cleanup()
        self.assertEqual(result["status"], "verified_duplicates_removed")
        self.assertEqual(result["removed_paths"], [str(self.hot), str(self.ops)])
        self.assertFalse(self.hot.exists())
        self.assertFalse(self.ops.exists())
        archived = Path(result["archived_ops_directory"])
        self.assertEqual(
            {p.name: p.read_bytes() for p in archived.iterdir()}, ops_before
        )
        self.assertTrue((archived.parent / "BEFORE_DELETE.json").is_file())
        self.assertTrue((archived.parent / "RESULT.json").is_file())
        self.assertEqual(result["verification_counts"]["HOT_CAS_fully_hashed"], 2)
        self.assertEqual(
            result["verification_counts"]["OPS_files_archived_and_hashed"],
            len(ops_before),
        )
        self.assertEqual(self.logical.resolve(), self.external)
        self.assertEqual(unrelated.read_text(), "remain untouched")


if __name__ == "__main__":
    unittest.main(verbosity=2)
