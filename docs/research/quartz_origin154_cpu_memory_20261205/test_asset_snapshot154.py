"""Small corruption, alias and filesystem-boundary fixtures; no engines run."""

from pathlib import Path
import os
import stat
import tempfile
import unittest

import asset_snapshot154 as a


class AssetSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = self.root / "run"
        self.run.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def sources(self):
        first = self.root / "engine"
        first.write_bytes(b"fixture executable bytes\n")
        first.chmod(0o755)
        second = self.root / "engine-alias"
        second.symlink_to(first)
        return {
            str(p): {"expected_sha256": a.sha(first), "roles": ["fixture"]}
            for p in (first, second)
        }

    def fixture(self):
        sources = self.sources()
        rows, objects = a.snapshot_sources(sources, self.run)
        first = next(iter(sources))
        manifest = dict(
            source_to_snapshot=rows,
            objects=objects,
            runtime={
                "engine": {"source_path": first, "relative_to_runtime": "bin/engine"}
            },
            frozen_inputs={
                "model": {"source_path": first, "relative_to_run": "frozen/model.bin"}
            },
        )
        a.write_once(self.run / a.MANIFEST_REL, manifest)
        return manifest

    def test_alias_deduplicates_and_preserves_symlink_only_as_metadata(self):
        m = self.fixture()
        self.assertEqual(len(m["objects"]), 1)
        self.assertEqual(len(m["source_to_snapshot"]), 2)
        self.assertEqual(
            sum(r["source_is_symlink"] for r in m["source_to_snapshot"].values()), 1
        )
        obj = next(iter(m["objects"].values()))
        self.assertFalse((self.run / obj["relative_to_run"]).is_symlink())

    def test_runtime_mode_without_cas_mode_mutation_or_hardlink(self):
        m = self.fixture()
        result = a.materialize_runtime154(self.run, m)
        binary = Path(result["entries"]["engine"]["path"])
        obj = self.run / next(iter(m["objects"].values()))["relative_to_run"]
        self.assertEqual(stat.S_IMODE(binary.stat().st_mode), 0o755)
        self.assertEqual(stat.S_IMODE(obj.stat().st_mode), 0o444)
        self.assertNotEqual(binary.stat().st_ino, obj.stat().st_ino)
        a.runtime_paths(self.run)

    def test_declared_source_sha_mismatch_rejected(self):
        sources = self.sources()
        for value in sources.values():
            value["expected_sha256"] = "0" * 64
        with self.assertRaises(a.AssetError):
            a.snapshot_sources(sources, self.run)

    def test_snapshot_corruption_rejected(self):
        m = self.fixture()
        path = self.run / next(iter(m["objects"].values()))["relative_to_run"]
        path.chmod(0o644)
        path.write_bytes(b"corrupted")
        path.chmod(0o444)
        with self.assertRaises(a.AssetError):
            a.verify_snapshot(self.run, m)

    def test_runtime_corruption_is_not_silently_overwritten(self):
        m = self.fixture()
        result = a.materialize_runtime154(self.run, m)
        binary = Path(result["entries"]["engine"]["path"])
        binary.write_bytes(b"tampered runtime")
        with self.assertRaises(a.AssetError):
            a.materialize_runtime154(self.run, m)
        with self.assertRaises(a.AssetError):
            a.runtime_paths(self.run)

    def test_path_escape_rejected(self):
        for name in ("../outside", "/tmp/outside", "a/../../outside", ""):
            with self.subTest(name=name), self.assertRaises(a.AssetError):
                a.below(self.run, name)

    def test_symlink_parent_rejected(self):
        (self.run / "escape").symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(a.AssetError):
            a.below(self.run, "escape/engine")

    def test_changed_receipt_rejected(self):
        target = self.run / "receipt.json"
        a.write_once(target, {"sha": "one"})
        a.write_once(target, {"sha": "one"})
        with self.assertRaises(a.AssetError):
            a.write_once(target, {"sha": "two"})

    def test_privilege_mode_bits_rejected(self):
        for mode in (-1, 0o4755, 0o2775, True):
            with self.subTest(mode=mode), self.assertRaises(a.AssetError):
                a.file_mode(mode)


if __name__ == "__main__":
    unittest.main()
