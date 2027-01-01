"""Temp filesystem integration; physical separation/Git/process census are mocked.

No real RUN, remote device, Git mutation or external mount is accessed.
"""

import contextlib
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preseed_external_dedup156 as E
import hot_backup156 as H
from fixtures156 import COMMON_BYTES, make_package, state_for, write_stage


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return sha(path.read_bytes())


class DedupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="dedup156-test-")
        self.base = Path(self.tmp.name)
        self.repo, self.run, self.hot, self.ops, self.ext, self.parent = (
            self.base / name
            for name in ("repo", "run", "hot", "ops", "external", "parent")
        )
        self.docs = self.repo / "docs"
        self.docs.mkdir(parents=True)
        (self.docs / "common156.py").write_bytes(COMMON_BYTES)
        self.run.mkdir()
        self.ops.mkdir()
        self.parent.mkdir()
        (self.parent / "objects").mkdir()
        self.boot = {}
        self.stack = contextlib.ExitStack()
        self.stack.enter_context(
            patch.multiple(
                H,
                ROOT=self.repo,
                D=self.docs,
                RUN=self.run,
                HOT=self.hot,
                OPS=self.ops,
                EXTERNAL=self.ext,
                LOGICAL=self.ext,
                BOOTSTRAP=self.boot,
            )
        )
        self.stack.enter_context(
            patch.multiple(
                E,
                PARENT=self.parent,
                PARENT_HOT=self.base / "old-hot",
                PARENT_OPS=self.base / "old-ops",
            )
        )
        self.info = make_package(H, self.ext, 15, (b"old C05 independent object",))
        shutil.copytree(
            self.ext, self.hot
        )  # same publication bytes, distinct regular inodes
        r10 = self.info["rows"][9]
        self.boot.update(
            {k: r10[k] for k in ("head", "tree", "manifest_sha", "bundle_sha")}
        )
        self.stack.enter_context(
            patch.object(E, "C05_HEAD", self.info["latest"]["head"])
        )
        put(self.ops / "STATE156.json", state_for(H, self.info, self.hot, self.ext))
        receipt = dict(
            schema="origin156_hot_storage_phase/v1",
            phase="MIRROR-C05",
            status="external_stage_published",
            head=self.info["latest"]["head"],
            publication_sha256=self.info["publication_sha"],
            source_sha256=E.ADAPTER_SHA,
            publication_committed_after_material_verification=True,
        )
        put(self.ops / "MIRROR-C05-1.json", receipt)
        put(self.ext / "hot_operations156/MIRROR-C05-1.json", receipt)
        self.raw = b"parent model bytes copied to current RUN\x00\xff"
        self.digest = sha(self.raw)
        self.source = self.parent / "objects" / self.digest
        self.source.write_bytes(self.raw)
        (self.run / "asset.bin").write_bytes(self.raw)
        (self.run / "fresh.bin").write_bytes(b"current-only bytes")
        self.target = self.ext / "objects" / self.digest
        self.make_parent()

    def tearDown(self):
        self.stack.close()
        self.tmp.cleanup()

    def make_parent(self):
        other = b"parent-only bytes"
        other_digest = sha(other)
        (self.parent / "objects" / other_digest).write_bytes(other)
        data = {
            "models/current.bin": self.digest,
            "models/parent_only.bin": other_digest,
        }
        meta = {
            name: dict(
                bytes=len(self.raw if digest == self.digest else other),
                mode=0o640,
                restore_type="regular_file_from_verified_bytes",
            )
            for name, digest in data.items()
        }
        m = dict(
            stage="C10",
            head=H.BASE,
            tree="b" * 40,
            bundle="C10-final.bundle",
            bundle_sha="c" * 64,
            mathharness_sha="d" * 64,
            base="25db97642444e38c74facf7eca6fa0ad120a681f",
            data_meta_schema="origin155_run_file_metadata/v1",
            data=data,
            data_meta=meta,
        )
        manifest_sha = put(self.parent / "MANIFEST-C10.json", m)
        row = {
            k: m[k]
            for k in (
                "stage",
                "head",
                "tree",
                "bundle",
                "bundle_sha",
                "mathharness_sha",
            )
        }
        row.update(
            remote=H.BASE,
            manifest="MANIFEST-C10.json",
            manifest_sha=manifest_sha,
            data_files=len(data),
        )
        rows = [dict(stage=stage) for stage in H.ORDER[:-1]] + [row]
        pub = self.parent / "PUBLICATION155.jsonl"
        pub.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        rb = dict(
            status="implementation_verified",
            stage="C10",
            head=H.BASE,
            tree=m["tree"],
            manifest_sha256=manifest_sha,
            publication=row,
            backup_directory_used=str(self.parent),
        )
        readback_sha = put(self.parent / "READBACK-C10.json", rb)
        receipt = dict(
            schema="origin155_verified_HOT_duplicate_cleanup/v1",
            status="verified_duplicates_removed",
            head=H.BASE,
            tree=m["tree"],
            manifest_sha256=manifest_sha,
            readback_sha256=readback_sha,
            publication_sha256=sha(pub.read_bytes()),
            publication_stages=20,
            removed_paths=[str(E.PARENT_HOT), str(E.PARENT_OPS)],
        )
        put(self.parent / "hot_operations155/CLEANUP-C10-1/RESULT.json", receipt)
        self.stack.enter_context(
            patch.multiple(
                E, PARENT_MANIFEST_SHA=manifest_sha, PARENT_READBACK_SHA=readback_sha
            )
        )

    def mocked_boundary(self):
        # All bytes/inodes/hardlinks are real. Only fixed deployment paths,
        # different mounted devices, remote Git and external-process census mock.
        boundary = contextlib.ExitStack()
        real = E.directory

        def fake_directory(path):
            value = real(path)
            if (
                path == self.ext
                or self.ext in path.parents
                or path == self.parent
                or self.parent in path.parents
            ):
                value = dict(value, device=value["device"] + 100)
            return value

        boundary.enter_context(patch.object(E, "fixed_sources"))
        boundary.enter_context(patch.object(E, "directory", side_effect=fake_directory))
        boundary.enter_context(patch.object(H, "verify_remote"))
        boundary.enter_context(
            patch.object(
                E,
                "quiescence",
                return_value=dict(observed_users=[], complete_process_census=False),
            )
        )
        return boundary

    def plan(self):
        return E.plan_links(E.parent_final(), E.run_snapshot())

    def test_intersection_excludes_parent_only_and_unreferenced_orphan(self):
        orphan = b"present but not in parent manifest"
        digest = sha(orphan)
        (self.parent / "objects" / digest).write_bytes(orphan)
        (self.run / "orphan.bin").write_bytes(orphan)
        plans = self.plan()
        self.assertEqual([r["sha256"] for r in plans], [self.digest])
        self.assertEqual(plans[0]["parent_manifest_refs"], ["models/current.bin"])
        self.assertEqual(plans[0]["current_RUN_refs"], ["asset.bin"])
        self.assertFalse(self.target.exists())

    def test_real_hardlink_readback_retains_parent_name_and_records_shared_inode(self):
        before = H.stamp(self.source)
        row = E.link_one(self.plan()[0])
        self.assertEqual(self.target.read_bytes(), self.raw)
        self.assertEqual(self.source.read_bytes(), self.raw)
        self.assertEqual(self.target.stat().st_ino, self.source.stat().st_ino)
        self.assertEqual(self.source.stat().st_nlink, before["nlink"] + 1)
        self.assertTrue(row["shared_inode"])
        self.assertFalse(row["independent_backup"])
        self.assertEqual(row["source_before"], before)
        self.assertEqual(row["destination_after"], H.stamp(self.target))

    def test_parent_manifest_sha_and_completed_cleanup_required(self):
        path = self.parent / "MANIFEST-C10.json"
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with self.assertRaisesRegex(RuntimeError, "authority SHA"):
            E.parent_final()
        path.write_bytes(original)
        E.PARENT_HOT.mkdir()
        with self.assertRaisesRegex(RuntimeError, "cleanup must already"):
            E.parent_final()
        E.PARENT_HOT.rmdir()
        cleanup = self.parent / "hot_operations155/CLEANUP-C10-1/RESULT.json"
        value = json.loads(cleanup.read_text())
        value["status"] = "verified_before_deletion"
        put(cleanup, value)
        with self.assertRaisesRegex(RuntimeError, "exactly one completed"):
            E.parent_final()

    def test_parent_partial_ledger_refused(self):
        path = self.parent / "PUBLICATION155.jsonl"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[1:]) + "\n")
        with self.assertRaisesRegex(RuntimeError, "completed20-stage"):
            E.parent_final()

    def test_same_length_corrupt_source_and_size_disagreement_refused(self):
        self.source.write_bytes(b"X" * len(self.raw))
        with self.assertRaisesRegex(RuntimeError, "full SHA/size mismatch"):
            self.plan()
        self.assertFalse(self.target.exists())
        self.source.write_bytes(self.raw)
        parent = E.parent_final()
        parent["sizes"][self.digest] += 1
        with self.assertRaisesRegex(RuntimeError, "digest size conflict"):
            E.plan_links(parent, E.run_snapshot())

    def test_existing_destination_conflict_preserved_and_valid_copy_untouched(self):
        self.target.write_bytes(b"X" * len(self.raw))
        old = H.stamp(self.target)
        with self.assertRaisesRegex(RuntimeError, "destination conflict"):
            self.plan()
        self.assertEqual(H.stamp(self.target), old)
        self.target.write_bytes(self.raw)
        old = H.stamp(self.target)
        rows = self.plan()
        self.assertEqual(rows[0]["action"], "verified_existing_no_change")
        self.assertEqual(H.stamp(self.target), old)
        self.assertNotEqual(self.target.stat().st_ino, self.source.stat().st_ino)

    def test_partial_at_source_or_destination_is_retained(self):
        for path in (
            self.source.with_suffix(".partial"),
            self.target.with_suffix(".partial"),
        ):
            with self.subTest(path=path):
                path.write_bytes(b"preserve partial")
                with self.assertRaisesRegex(RuntimeError, "existing .partial"):
                    self.plan()
                self.assertEqual(path.read_bytes(), b"preserve partial")
                self.assertFalse(self.target.exists())
                path.unlink()  # disposable fixture only

    def test_symlink_source_destination_and_RUN_refused(self):
        other = self.base / "real"
        other.write_bytes(self.raw)
        self.source.unlink()
        self.source.symlink_to(other)
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            self.plan()
        self.source.unlink()
        self.source.write_bytes(self.raw)
        self.target.symlink_to(other)
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            self.plan()
        self.target.unlink()
        (self.run / "link").symlink_to(other)
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            E.run_snapshot()

    def test_RUN_partial_and_nonregular_file_refused(self):
        path = self.run / "pending.partial"
        path.write_bytes(b"pending")
        with self.assertRaisesRegex(RuntimeError, "unfinished RUN"):
            E.run_snapshot()
        path.unlink()
        os.mkfifo(self.run / "fifo")
        with self.assertRaisesRegex(RuntimeError, "not a regular"):
            E.run_snapshot()

    def test_changed_source_destination_race_and_cross_device_have_no_fallback(self):
        plan = self.plan()[0]
        self.source.write_bytes(b"X" * len(self.raw))
        with self.assertRaisesRegex(RuntimeError, "source changed"):
            E.link_one(plan)
        self.assertFalse(self.target.exists())
        self.source.write_bytes(self.raw)
        plan = self.plan()[0]
        self.target.write_bytes(b"race winner")
        with self.assertRaisesRegex(RuntimeError, "appeared after preflight"):
            E.link_one(plan)
        self.assertEqual(self.target.read_bytes(), b"race winner")
        self.target.unlink()
        with patch.object(
            E.os, "link", side_effect=OSError(errno.EXDEV, "cross-device")
        ):
            with self.assertRaises(OSError):
                E.link_one(plan)
        self.assertFalse(self.target.exists())

    def test_after_link_readback_failure_keeps_both_names(self):
        plan = self.plan()[0]
        real_sha = H.stable_sha

        def bad_sha(path, *args, **kwargs):
            result = real_sha(path, *args, **kwargs)
            return ("0" * 64, result[1]) if path == self.target else result

        with patch.object(H, "stable_sha", side_effect=bad_sha):
            with self.assertRaisesRegex(RuntimeError, "readback/identity"):
                E.link_one(plan)
        self.assertTrue(self.target.exists())
        self.assertEqual(self.source.read_bytes(), self.raw)
        self.assertEqual(self.source.stat().st_ino, self.target.stat().st_ino)

    def test_C05_must_have_complete_STATE_and_external_receipt(self):
        with self.mocked_boundary():
            context = E.completed_c05()
            self.assertEqual(context["latest"]["stage"], "C05")
            statepath = self.ops / "STATE156.json"
            original = statepath.read_bytes()
            value = json.loads(original)
            value["last_external_stage"] = "C04"
            put(statepath, value)
            with self.assertRaisesRegex(RuntimeError, "STATE publication order"):
                E.completed_c05()
            statepath.write_bytes(original)
            with patch.object(E, "C05_HEAD", "f" * 40):
                with self.assertRaisesRegex(RuntimeError, "C05 mirror/STATE"):
                    E.completed_c05()
            (self.ext / "hot_operations156/MIRROR-C05-1.json").unlink()
            with self.assertRaises(FileNotFoundError):
                E.completed_c05()

    def test_live_HEAD_refusal_occurs_before_linking(self):
        with (
            self.mocked_boundary(),
            patch.object(
                H, "verify_remote", side_effect=RuntimeError("live HEAD differs")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "live HEAD"):
                E.preseed()
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.ops.glob("EXTERNAL-DEDUP*")))

    def test_real_single_device_and_changed_fixed_path_refused(self):
        with patch.object(E, "fixed_sources"):
            with self.assertRaisesRegex(RuntimeError, "independent device"):
                E.completed_c05()
        with self.assertRaisesRegex(RuntimeError, "fixed156 paths"):
            E.fixed_sources()
        alias = self.base / "alias"
        alias.symlink_to(self.ext, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "exact real"):
            E.directory(alias)

    def test_observed_writer_refused(self):
        with patch.object(
            E.C, "process_references", return_value=dict(observed_users=[dict(pid=42)])
        ):
            with self.assertRaisesRegex(RuntimeError, "active RUN/storage"):
                E.quiescence()

    def test_full_fixture_receipt_has_no_STATE_publication_or_HOT_change(self):
        paths = [
            self.ops / "STATE156.json",
            self.ext / "PUBLICATION156.jsonl",
            self.hot / "PUBLICATION156.jsonl",
            self.parent / "PUBLICATION155.jsonl",
            self.parent / "MANIFEST-C10.json",
        ]
        before = {str(p): (p.read_bytes(), H.stamp(p)) for p in paths}
        with self.mocked_boundary(), contextlib.redirect_stdout(io.StringIO()):
            result = E.preseed()
        self.assertEqual(result["status"], "verified_external_dedup_only")
        self.assertEqual(result["linked_objects"], 1)
        self.assertEqual(result["linked_logical_bytes"], len(self.raw))
        self.assertEqual(result["deleted_or_overwritten_paths"], [])
        self.assertFalse(result["modified_ledgers_or_STATE"])
        self.assertFalse(result["directory_fsync_performed"])
        self.assertEqual({str(p): (p.read_bytes(), H.stamp(p)) for p in paths}, before)
        path = next(self.ops.glob("EXTERNAL-DEDUP-PRESEED*.json"))
        self.assertEqual(
            json.loads(path.read_text())["completed"][0][
                "full_destination_readback_sha256"
            ],
            self.digest,
        )
        events = [
            json.loads(line)["event"]
            for line in Path(result["journal"]).read_text().splitlines()
        ]
        self.assertEqual(
            events, ["preflight", "link_intent", "verified_result", "final"]
        )
        self.assertEqual(
            H.package(self.ext)["latest"]["stage"], "C05"
        )  # extra valid CAS permitted
        self.assertEqual(H.package(self.hot, full_cas=True)["latest"]["stage"], "C05")

    def test_RUN_changed_after_link_records_failure_without_rollback_deletion(self):
        real_link = E.link_one

        def changed(row):
            result = real_link(row)
            (self.run / "fresh.bin").write_bytes(b"new write violates freeze")
            return result

        with self.mocked_boundary(), patch.object(E, "link_one", side_effect=changed):
            with self.assertRaisesRegex(RuntimeError, "frozen RUN changed"):
                E.preseed()
        receipt = json.loads(
            next(self.ops.glob("EXTERNAL-DEDUP-PRESEED*.json")).read_text()
        )
        self.assertEqual(
            receipt["status"], "failed_existing_history_and_created_links_preserved"
        )
        self.assertTrue(self.target.exists())
        self.assertTrue(self.source.exists())
        self.assertEqual(len(receipt["completed"]), 1)

    def test_original_adapter_C06_rehashes_unknown_hardlink_and_keeps_HOT_independent(
        self,
    ):
        E.link_one(self.plan()[0])
        latest = write_stage(H, self.hot, 15, [self.raw], True)
        hot_target = self.hot / "objects" / self.digest
        self.assertEqual(hot_target.stat().st_nlink, 1)
        self.assertNotEqual(hot_target.stat().st_ino, self.target.stat().st_ino)
        with (
            patch.object(H, "verify_remote"),
            patch.object(H, "git", return_value=""),
            patch.object(H, "stable_sha", wraps=H.stable_sha) as checks,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            H.mirror("C06")
        self.assertIn(self.target, [call.args[0] for call in checks.call_args_list])
        self.assertEqual(H.load_state()["last_external_stage"], "C06")
        receipt = json.loads(next(self.ops.glob("MIRROR-C06-*.json")).read_text())
        self.assertIn(self.digest, receipt["freshly_rehashed_existing_CAS"])
        self.assertNotIn(self.digest, receipt["copied_CAS"])
        self.assertEqual(H.package(self.ext)["latest"], latest)
        self.assertEqual(H.package(self.hot, full_cas=True)["latest"], latest)
        self.assertEqual(self.source.stat().st_nlink, 2)

    def assert_post_readback_change_refused(
        self, where, change, existing=False, at_link_return=False
    ):
        if existing:
            self.target.write_bytes(
                self.raw
            )  # independent existing object; no link_one call
        target = self.source if where == "source" else self.target

        def mutate():
            if change == "bytes":
                target.write_bytes(
                    b"X" * len(self.raw)
                )  # same size, changed SHA/ctime/mtime
            elif change == "mode":
                target.chmod((target.stat().st_mode & 0o777) ^ 0o100)
            elif change == "unlink":
                target.unlink()
            else:
                self.fail("unknown mutation fixture")

        real_link, real_parent = E.link_one, E.parent_final
        calls = 0

        def after_parent():
            nonlocal calls
            result = real_parent()
            calls += 1
            if calls == 2:
                mutate()  # after last authority check, immediately before success gate
            return result

        def after_link(row):
            result = real_link(row)
            mutate()
            return result  # exact independent review counterexample

        hook = (
            patch.object(E, "link_one", side_effect=after_link)
            if at_link_return
            else patch.object(E, "parent_final", side_effect=after_parent)
        )
        with self.mocked_boundary(), hook, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "completed CAS"):
                E.preseed()
        receipt = json.loads(
            next(self.ops.glob("EXTERNAL-DEDUP-PRESEED*.json")).read_text()
        )
        self.assertEqual(
            receipt["status"], "failed_existing_history_and_created_links_preserved"
        )
        self.assertNotIn(
            "linked_objects", receipt
        )  # success-only claim was never emitted
        self.assertEqual(receipt["deleted_or_overwritten_paths"], [])
        self.assertEqual((self.run / "asset.bin").read_bytes(), self.raw)
        if change != "unlink":
            self.assertTrue(self.source.exists())
            self.assertTrue(self.target.exists())

    def test_new_source_same_size_change_after_link_readback_refused(self):
        self.assert_post_readback_change_refused("source", "bytes", at_link_return=True)

    def test_new_destination_same_size_change_before_success_refused(self):
        self.assert_post_readback_change_refused("destination", "bytes")

    def test_new_source_mode_change_before_success_refused(self):
        self.assert_post_readback_change_refused("source", "mode")

    def test_new_destination_mode_change_before_success_refused(self):
        self.assert_post_readback_change_refused("destination", "mode")

    def test_new_source_unlink_before_success_refused(self):
        self.assert_post_readback_change_refused("source", "unlink")

    def test_new_destination_unlink_before_success_refused(self):
        self.assert_post_readback_change_refused("destination", "unlink")

    def test_existing_source_same_size_change_before_success_refused(self):
        self.assert_post_readback_change_refused("source", "bytes", existing=True)

    def test_existing_destination_same_size_change_before_success_refused(self):
        self.assert_post_readback_change_refused("destination", "bytes", existing=True)

    def test_existing_source_mode_change_before_success_refused(self):
        self.assert_post_readback_change_refused("source", "mode", existing=True)

    def test_existing_destination_mode_change_before_success_refused(self):
        self.assert_post_readback_change_refused("destination", "mode", existing=True)

    def test_existing_source_unlink_before_success_refused(self):
        self.assert_post_readback_change_refused("source", "unlink", existing=True)

    def test_existing_destination_unlink_before_success_refused(self):
        self.assert_post_readback_change_refused("destination", "unlink", existing=True)


if __name__ == "__main__":
    unittest.main()
