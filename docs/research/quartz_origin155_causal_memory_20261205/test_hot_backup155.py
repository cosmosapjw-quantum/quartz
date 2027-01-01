"""Bounded local tests. No remote backup, RUN, Git publication or checkpoint runs."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "hot_backup155_tested", HERE / "hot_backup155.py"
)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


class HotStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hot155-test-")
        self.base = Path(self.temp.name)
        self.source = self.base / "source"
        self.source.write_bytes(b"original immutable fixture\n")
        self.digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.dest = self.base / "copy"

    def tearDown(self):
        self.temp.cleanup()

    def test_independent_regular_copy_does_not_migrate_source(self):
        before = h.stamp(self.source)
        row = h.copy_verified(self.source, self.dest, self.digest)
        self.assertEqual(h.stamp(self.source), before)
        self.assertEqual(self.dest.read_bytes(), self.source.read_bytes())
        self.assertFalse(self.dest.is_symlink())
        self.assertEqual(self.dest.stat().st_nlink, 1)
        self.assertNotEqual(self.dest.stat().st_ino, self.source.stat().st_ino)
        self.assertTrue(row["independent_regular_copy"])

    def test_wrong_sha_keeps_original_and_unpublished_partial(self):
        before = self.source.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "SHA differs"):
            h.copy_verified(self.source, self.dest, "0" * 64)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertFalse(self.dest.exists())
        self.assertTrue(self.dest.with_name("copy.partial").exists())

    def test_source_change_during_copy_is_rejected(self):
        with patch.object(
            h.os,
            "fsync",
            side_effect=lambda _: self.source.write_bytes(b"concurrent mutation"),
        ):
            with self.assertRaisesRegex(RuntimeError, "source changed during copy"):
                h.copy_verified(self.source, self.dest, self.digest)
        self.assertFalse(self.dest.exists())

    def test_publication_prefix_and_exact_one_stage_are_required(self):
        old = json.dumps({"stage": "C08"}) + "\n"
        new = old + json.dumps({"stage": "C09"}) + "\n"
        h.publication_extension(old, new, "C09")
        for invalid in (
            new.replace("C08", "R08"),
            old,
            new + json.dumps({"stage": "C10"}) + "\n",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(RuntimeError):
                h.publication_extension(old, invalid, "C09")
        pub = self.base / "PUBLICATION155.jsonl"
        pub.write_text("different\n")
        with self.assertRaisesRegex(RuntimeError, "publication changed"):
            h.replace_publication(pub, old, new)
        self.assertEqual(pub.read_text(), "different\n")

    def test_cleanup_cannot_target_base_latest_or_unlisted_files(self):
        old = [{"bundle": "C08-old.bundle", "head": "a" * 40, "bundle_sha": "1" * 64}]
        for name in (
            "BASE-old.bundle",
            "C09-new.bundle",
            "unlisted.bundle",
            "../C08-old.bundle",
        ):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                h.cleanup_candidates(
                    {"bundle": "C09-new.bundle", "removed": [name]}, old
                )
        self.assertEqual(
            h.cleanup_candidates(
                {"bundle": "C09-new.bundle", "removed": ["C08-old.bundle"]}, old
            ),
            old,
        )

    def test_mirror_repairs_missing_CAS_then_commits_ledger_and_removes_only_old_delta(
        self,
    ):
        hot, external, ops = (self.base / n for n in ("hot", "external", "operations"))
        for root in (hot, external):
            (root / "objects").mkdir(parents=True)
        ops.mkdir()
        logical = self.base / "logical"
        logical.symlink_to(external, target_is_directory=True)
        ext_inode = external.stat().st_ino
        contents = (b"old reused", b"old missing", b"new object")
        digests = [hashlib.sha256(x).hexdigest() for x in contents]
        for digest, raw in zip(digests, contents):
            (hot / "objects" / digest).write_bytes(raw)
        for digest, raw in zip(digests[:2], contents[:2]):
            (external / "objects" / digest).write_bytes(raw)
        old_stats = {
            digest: h.stamp(external / "objects" / digest) for digest in digests[:2]
        }
        (external / "objects" / digests[1]).unlink()
        old_bundle = b"old cumulative"
        new_bundle = b"new cumulative"
        base_bundle = b"base retained"
        old_row = dict(
            stage="C08",
            head="a" * 40,
            bundle="C08-old.bundle",
            bundle_sha=hashlib.sha256(old_bundle).hexdigest(),
        )
        latest = dict(
            stage="C09",
            head="b" * 40,
            bundle="C09-new.bundle",
            removed=["C08-old.bundle"],
        )
        previous = json.dumps(old_row) + "\n"
        new = previous + json.dumps(latest) + "\n"
        (external / "PUBLICATION155.jsonl").write_text(previous)
        (hot / "PUBLICATION155.jsonl").write_text(new)
        (external / "C08-old.bundle").write_bytes(old_bundle)
        for root in (hot, external):
            (root / "BASE-original.bundle").write_bytes(base_bundle)
        (external / "unlisted.bundle").write_bytes(b"preserve me")
        (hot / "C09-new.bundle").write_bytes(new_bundle)
        (hot / "MANIFEST-C09.json").write_text('{"stage":"C09"}\n')
        h.write_json(
            ops / "STATE155.json",
            dict(external_publication_text=previous, external_cas_stats=old_stats),
        )
        metadata = [
            Path(x)
            for x in (
                "PUBLICATION155.jsonl",
                "BASE-original.bundle",
                "C09-new.bundle",
                "MANIFEST-C09.json",
            )
        ]
        info = dict(
            publication_text=new,
            latest=latest,
            sizes=dict(zip(digests, map(len, contents))),
            authorities={str(rel): h.stable_sha(hot / rel)[0] for rel in metadata},
        )
        original_replace = h.replace_publication
        commits = []

        def commit_last(path, old, new_text):
            self.assertTrue(
                all((external / "objects" / digest).is_file() for digest in digests)
            )
            self.assertTrue((external / "MANIFEST-C09.json").is_file())
            self.assertTrue((external / "C09-new.bundle").is_file())
            self.assertTrue((external / "C08-old.bundle").is_file())
            commits.append("publication_after_bytes")
            original_replace(path, old, new_text)

        real_record = h.record_phase
        with (
            patch.multiple(h, HOT=hot, EXTERNAL=external, OPS=ops),
            patch.object(h, "package", return_value=info),
            patch.object(h, "metadata_files", return_value=metadata),
            patch.object(h, "verify_remote"),
            patch.object(h, "git", return_value=""),
            patch.object(h, "replace_publication", side_effect=commit_last),
        ):
            # The ledger may already be committed when an operational receipt
            # copy fails. Preserve the old state so mirror-only retry works.
            with patch.object(
                h, "record_phase", side_effect=OSError("injected receipt copy failure")
            ):
                with self.assertRaisesRegex(OSError, "injected receipt"):
                    h.mirror("C09")
            self.assertEqual(
                json.loads((ops / "STATE155.json").read_text())[
                    "external_publication_text"
                ],
                previous,
            )
            self.assertEqual((external / "PUBLICATION155.jsonl").read_text(), new)
            with patch.object(h, "record_phase", side_effect=real_record):
                h.mirror("C09")
        self.assertEqual(commits, ["publication_after_bytes"])
        self.assertEqual((external / "PUBLICATION155.jsonl").read_text(), new)
        self.assertFalse((external / "C08-old.bundle").exists())
        self.assertEqual((external / "BASE-original.bundle").read_bytes(), base_bundle)
        self.assertEqual((external / "unlisted.bundle").read_bytes(), b"preserve me")
        self.assertEqual(external.stat().st_ino, ext_inode)
        self.assertEqual(logical.resolve(), external)
        receipt = json.loads(next(ops.glob("MIRROR-C09-*.json")).read_text())
        self.assertEqual(receipt["reused_existing_CAS_not_rehashed"], [digests[0]])
        self.assertEqual(
            set(receipt["freshly_rehashed_existing_CAS"]), set(digests[1:])
        )
        self.assertEqual(
            json.loads((ops / "STATE155.json").read_text())[
                "external_publication_text"
            ],
            new,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
