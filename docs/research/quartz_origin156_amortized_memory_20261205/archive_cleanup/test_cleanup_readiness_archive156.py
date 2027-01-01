"""Real temporary files/deletion; Git, fixed deployment and device boundary mocked."""

import contextlib
import copy
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cleanup_readiness_archive156 as A
from fixtures156 import COMMON_BYTES, make_package

H = A.H


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return sha(path.read_bytes())


class ArchiveCleanupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="archive-cleanup156-test-")
        self.base = Path(self.tmp.name)
        self.repo, self.ops, self.ext, self.run = (
            self.base / n for n in ("repo", "ops", "external", "run")
        )
        self.docs = self.repo / "docs"
        self.docs.mkdir(parents=True)
        self.run.mkdir()
        self.ops.mkdir()
        self.archive = self.ops / "readiness_snapshot/C06_READINESS156.tar.gz"
        self.archive.parent.mkdir()
        (self.docs / "common156.py").write_bytes(COMMON_BYTES)
        self.stack = contextlib.ExitStack()
        self.stack.enter_context(
            patch.multiple(
                H,
                ROOT=self.repo,
                D=self.docs,
                RUN=self.run,
                EXTERNAL=self.ext,
                LOGICAL=self.ext,
            )
        )
        self.stack.enter_context(
            patch.multiple(A, OPS=self.ops, ARCHIVE=self.archive, MEMBER_COUNT=3)
        )
        make_package(H, self.ext, 20, ())
        self.raw = {
            "run/frozen.dat": b"frozen run bytes",
            "sources/tool.py": b"shared source bytes",
            "native/alias.rs": b"shared source bytes",
        }
        self.modes = {
            "run/frozen.dat": 0o600,
            "sources/tool.py": 0o755,
            "native/alias.rs": 0o640,
        }
        with tarfile.open(self.archive, "w:gz") as tar:
            for name, raw in self.raw.items():
                info = tarfile.TarInfo(name)
                info.size = len(raw)
                info.mode = self.modes[name]
                tar.addfile(info, io.BytesIO(raw))
        self.stack.enter_context(
            patch.multiple(
                A,
                ARCHIVE_SHA=sha(self.archive.read_bytes()),
                ARCHIVE_BYTES=self.archive.stat().st_size,
            )
        )
        snapshot = dict(
            schema="origin156_quiescent_readiness_snapshot/v1",
            status="local_full_byte_verified",
            files_verified=3,
            archive=str(self.archive),
            archive_sha256=A.ARCHIVE_SHA,
            archive_bytes=A.ARCHIVE_BYTES,
            data={
                name: dict(sha256=sha(raw), bytes=len(raw), mode=self.modes[name])
                for name, raw in self.raw.items()
            },
        )
        self.snapshot_path = self.docs / "C06_READINESS_SNAPSHOT156.json"
        snapshot_sha = put(self.snapshot_path, snapshot)
        projection = dict(
            schema="origin156_readiness_member_projection/v1",
            status="all_archive_members_byte_verified_in_run_carriers",
            archive_deleted=False,
            archive_path=str(self.archive),
            archive_sha256=A.ARCHIVE_SHA,
            archive_bytes=A.ARCHIVE_BYTES,
            snapshot_index_sha256=snapshot_sha,
            members={},
        )
        mpath = self.ext / "MANIFEST-C10.json"
        manifest = json.loads(mpath.read_text())
        for name, raw in self.raw.items():
            digest = sha(raw)
            carrier = (
                name.removeprefix("run/")
                if name.startswith("run/")
                else "verification156/readiness_snapshot/objects/" + digest
            )
            projection["members"][name] = dict(
                carrier=carrier,
                sha256=digest,
                bytes=len(raw),
                original_mode=self.modes[name],
            )
            manifest["data"][carrier] = digest
            manifest["data_meta"][carrier] = dict(
                bytes=len(raw),
                mode=0o444,
                source_type="regular_file",
                symlink_target=None,
                restore_type="regular_file_from_verified_bytes",
            )
            (self.ext / "objects" / digest).write_bytes(raw)
            path = self.run / carrier
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(raw)
                path.chmod(0o444)
        self.projection_path = self.docs / "READINESS_PROJECTION156.json"
        put(self.projection_path, projection)
        pub = self.ext / "PUBLICATION156.jsonl"
        rows = [json.loads(line) for line in pub.read_text().splitlines()]
        rows[-1].update(
            manifest_sha=put(mpath, manifest),
            data_files=len(manifest["data"]),
            cas_unique_objects_verified=len(set(manifest["data"].values())),
        )
        pub.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        self.package = H.package(self.ext)
        self.latest = self.package["latest"]
        self.manifest = manifest
        sizes = self.package["sizes"]
        current = set(manifest["data"].values())
        self.readback = dict(
            status="implementation_verified",
            stage="C10",
            head=self.latest["head"],
            tree=self.latest["tree"],
            manifest_sha256=self.latest["manifest_sha"],
            bundle_sha256=self.latest["bundle_sha"],
            publication=self.latest,
            backup_directory_used=str(self.ext),
            cas_objects_checked=len(sizes),
            current_unique_cas_objects=len(current),
            historical_only_cas_objects_verified=len(set(sizes) - current),
            historical_union_unique_bytes=sum(sizes.values()),
            data_paths_restored=self.latest["data_files"],
            data_file_modes_and_sizes_verified=self.latest["data_files"],
            post_probe_all_restored_files_verified=self.latest["data_files"],
            mathharness_sha256=self.latest["mathharness_sha"],
            historical_manifest_identities=[
                dict(
                    stage=row["stage"],
                    manifest=row["manifest"],
                    manifest_sha256=row["manifest_sha"],
                    data_paths=row["data_files"],
                    unique_cas_references=len(
                        set(self.package["manifests"][row["stage"]]["data"].values())
                    ),
                )
                for row in self.package["rows"]
            ],
            native_restore_probe=dict(status="implementation_verified", returncode=0),
            external_restore_probe=dict(status="implementation_verified", exit_code=0),
        )
        self.readback_path = self.ext / "READBACK-C10.json"
        put(self.readback_path, self.readback)
        self.committed = {
            str(p.relative_to(self.repo)): p.read_bytes()
            for p in (self.projection_path, self.snapshot_path)
        }
        self.keep = self.archive.parent / "C06_READINESS156.json"
        self.keep.write_bytes(b"original receipt must remain")
        self.other = self.ops / "unrelated.tar.gz"
        self.other.write_bytes(b"unrelated archive must remain")

    def tearDown(self):
        self.stack.close()
        self.tmp.cleanup()

    def boundary(self):
        stack = contextlib.ExitStack()
        real_dir = A.directory

        def directory(path):
            value = real_dir(path)
            return (
                dict(value, device=value["device"] + 100)
                if path == self.ext or self.ext in path.parents
                else value
            )

        def git_show(args, cwd, timeout):
            self.assertEqual(args[:2], ["git", "show"])
            self.assertEqual(cwd, self.repo)
            head, rel = args[2].split(":", 1)
            self.assertEqual(head, self.latest["head"])
            return self.committed[rel]

        stack.enter_context(patch.object(A, "fixed_sources"))
        stack.enter_context(patch.object(A, "directory", side_effect=directory))
        stack.enter_context(patch.object(H, "verify_remote"))
        stack.enter_context(
            patch.object(A.subprocess, "check_output", side_effect=git_show)
        )
        stack.enter_context(
            patch.object(
                A,
                "quiescence",
                return_value=dict(observed_users=[], complete_process_census=False),
            )
        )
        return stack

    def saved(self):
        paths = [
            self.keep,
            self.other,
            self.projection_path,
            self.snapshot_path,
            self.ext / "PUBLICATION156.jsonl",
            self.readback_path,
        ]
        paths += list(self.ext.glob("objects/*")) + [
            p for p in self.run.rglob("*") if p.is_file()
        ]
        return {str(p): (p.read_bytes(), H.stamp(p)) for p in paths}

    def test_exact_archive_only_deleted_both_receipt_copies_verify_and_modes_distinct(
        self,
    ):
        before = self.saved()
        with self.boundary(), contextlib.redirect_stdout(io.StringIO()):
            result = A.cleanup()
        self.assertFalse(self.archive.exists())
        self.assertEqual(result["removed_paths"], [str(self.archive)])
        self.assertEqual(self.saved(), before)
        local_after = Path(result["receipt"]["local_path"])
        external_after = Path(result["receipt"]["external_path"])
        self.assertEqual(local_after.read_bytes(), external_after.read_bytes())
        self.assertEqual(sha(local_after.read_bytes()), result["receipt"]["sha256"])
        local_before = Path(result["before"]["local_path"])
        external_before = Path(result["before"]["external_path"])
        self.assertEqual(local_before.read_bytes(), external_before.read_bytes())
        evidence = json.loads(local_before.read_text())["evidence"]
        self.assertEqual(evidence["members"], 3)
        self.assertEqual(evidence["carrier_count"], 2)
        self.assertEqual(
            {v["carrier_mode"] for v in evidence["carriers"].values()}, {0o444}
        )
        self.assertEqual(len(evidence["fresh_CAS"]), 2)
        self.assertTrue(self.other.exists())
        self.assertTrue(self.keep.exists())

    def test_incomplete_restore_counts_and_runtime_failures_refuse(self):
        cases = [
            ("status", "code_data_verified"),
            ("post_probe_all_restored_files_verified", 0),
            ("cas_objects_checked", 99),
            ("data_file_modes_and_sizes_verified", 0),
            (
                "native_restore_probe",
                dict(status="implementation_verified", returncode=1),
            ),
            (
                "external_restore_probe",
                dict(status="implementation_verified", exit_code=1),
            ),
            ("historical_manifest_identities", []),
        ]
        for key, value in cases:
            with self.subTest(key=key), self.boundary():
                put(self.readback_path, dict(self.readback, **{key: value}))
                with self.assertRaises(RuntimeError):
                    A.cleanup()
                self.assertTrue(self.archive.exists())
        put(self.readback_path, self.readback)

    def test_nonfinal_ledger_and_changed_live_HEAD_refuse(self):
        pub = self.ext / "PUBLICATION156.jsonl"
        raw = pub.read_bytes()
        pub.write_bytes(b"\n".join(raw.splitlines()[:-1]) + b"\n")
        with self.boundary(), self.assertRaises((RuntimeError, FileNotFoundError)):
            A.cleanup()
        pub.write_bytes(raw)
        with (
            self.boundary(),
            patch.object(
                H, "verify_remote", side_effect=RuntimeError("live HEAD differs")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "live HEAD"):
                A.cleanup()
        self.assertTrue(self.archive.exists())

    def test_working_projection_semantic_equal_but_byte_changed_refuses(self):
        self.projection_path.write_bytes(self.projection_path.read_bytes() + b" ")
        with (
            self.boundary(),
            self.assertRaisesRegex(RuntimeError, "committed JSON bytes"),
        ):
            A.cleanup()
        self.assertTrue(self.archive.exists())

    def test_projection_snapshot_identity_refuses(self):
        projection = json.loads(self.projection_path.read_text())
        projection["snapshot_index_sha256"] = "0" * 64
        put(self.projection_path, projection)
        self.committed[str(self.projection_path.relative_to(self.repo))] = (
            self.projection_path.read_bytes()
        )
        with (
            self.boundary(),
            self.assertRaisesRegex(RuntimeError, "projection/snapshot byte"),
        ):
            A.cleanup()
        self.assertTrue(self.archive.exists())

    def test_member_alias_digest_size_mode_path_and_population_refuse(self):
        projection = json.loads(self.projection_path.read_text())
        snapshot = json.loads(self.snapshot_path.read_text())
        cases = [
            ("carrier", "../outside"),
            ("carrier", "unmapped"),
            ("sha256", "0" * 64),
            ("bytes", 987),
            ("original_mode", 0o444),
        ]
        for key, value in cases:
            altered = copy.deepcopy(projection)
            altered["members"]["sources/tool.py"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError):
                A.projection_carriers(altered, snapshot, self.manifest)
        altered = copy.deepcopy(projection)
        altered["members"].pop("native/alias.rs")
        with self.assertRaisesRegex(RuntimeError, "member coverage"):
            A.projection_carriers(altered, snapshot, self.manifest)
        altered_manifest = copy.deepcopy(self.manifest)
        first = next(iter(altered_manifest["data"]))
        altered_manifest["data"][first] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "carrier absent or changed"):
            A.projection_carriers(projection, snapshot, altered_manifest)

    def test_wrong_pinned_archive_sha_and_symlink_preserve_archive(self):
        original = self.archive.read_bytes()
        self.archive.write_bytes(b"X" * len(original))
        with (
            self.boundary(),
            self.assertRaisesRegex(RuntimeError, "current archive SHA"),
        ):
            A.cleanup()
        self.assertTrue(self.archive.exists())
        self.archive.write_bytes(original)
        other = self.base / "same-archive"
        other.write_bytes(original)
        self.archive.unlink()
        self.archive.symlink_to(other)
        with self.boundary(), self.assertRaisesRegex(RuntimeError, "symlink"):
            A.cleanup()
        self.assertTrue(self.archive.is_symlink())
        self.assertEqual(other.read_bytes(), original)

    def test_current_carrier_CAS_full_hash_mismatch_refuses(self):
        path = next(self.ext.glob("objects/*"))
        path.write_bytes(b"X" * path.stat().st_size)
        with self.boundary(), self.assertRaisesRegex(RuntimeError, "carrier CAS SHA"):
            A.cleanup()
        self.assertTrue(self.archive.exists())

    def assert_changed_after_before_receipt_refused(self, target):
        real = A.receipt_pair

        def changed(local, external, value):
            result = real(local, external, value)
            if local.name == "BEFORE_DELETE.json":
                target.write_bytes(b"X" * target.stat().st_size)
            return result

        with self.boundary(), patch.object(A, "receipt_pair", side_effect=changed):
            with self.assertRaises(RuntimeError):
                A.cleanup()
        self.assertTrue(self.archive.exists())
        failure = json.loads(
            next(
                (self.ops / "readiness_archive_cleanup156").glob("*/FAILURE.json")
            ).read_text()
        )
        self.assertEqual(failure["status"], "failed_archive_retained")
        self.assertEqual(failure["removed_paths"], [])

    def test_CAS_changed_after_fresh_hash_before_delete_refuses(self):
        self.assert_changed_after_before_receipt_refused(
            next(self.ext.glob("objects/*"))
        )

    def test_archive_changed_after_fresh_hash_before_delete_refuses(self):
        self.assert_changed_after_before_receipt_refused(self.archive)

    def test_projection_changed_after_verified_BEFORE_receipts_refuses(self):
        self.assert_changed_after_before_receipt_refused(self.projection_path)

    def test_before_external_receipt_copy_failure_retains_archive(self):
        with (
            self.boundary(),
            patch.object(
                H, "copy_verified", side_effect=OSError("external before unavailable")
            ),
        ):
            with self.assertRaisesRegex(OSError, "external before"):
                A.cleanup()
        self.assertTrue(self.archive.exists())
        failure = json.loads(
            next(
                (self.ops / "readiness_archive_cleanup156").glob("*/FAILURE.json")
            ).read_text()
        )
        self.assertEqual(failure["status"], "failed_archive_retained")
        self.assertTrue(failure["archive_path_exists"])
        self.assertTrue(
            list(
                (self.ops / "readiness_archive_cleanup156").glob("*/BEFORE_DELETE.json")
            )
        )

    def test_after_external_receipt_copy_failure_records_actual_deletion_locally(self):
        real = H.copy_verified

        def fail_after(source, destination, *args, **kwargs):
            if source.name == "AFTER_DELETE.json":
                raise OSError("external after unavailable")
            return real(source, destination, *args, **kwargs)

        with self.boundary(), patch.object(H, "copy_verified", side_effect=fail_after):
            with self.assertRaisesRegex(OSError, "external after"):
                A.cleanup()
        self.assertFalse(self.archive.exists())
        self.assertTrue(self.keep.exists())
        self.assertTrue(self.other.exists())
        audit = next((self.ops / "readiness_archive_cleanup156").iterdir())
        self.assertTrue((audit / "BEFORE_DELETE.json").exists())
        self.assertTrue((audit / "AFTER_DELETE.json").exists())
        failure = json.loads((audit / "FAILURE.json").read_text())
        self.assertEqual(failure["status"], "failed_after_delete")
        self.assertEqual(failure["removed_paths"], [str(self.archive)])
        self.assertFalse(failure["archive_path_exists"])

    def test_same_device_or_changed_fixed_path_refuses(self):
        with (
            patch.object(A, "fixed_sources"),
            self.assertRaisesRegex(RuntimeError, "independent devices"),
        ):
            A.validate()
        with self.assertRaisesRegex(RuntimeError, "fixed paths"):
            A.fixed_sources()

    def test_actual_open_archive_reader_is_observed(self):
        with (
            self.archive.open("rb"),
            self.assertRaisesRegex(RuntimeError, "users still active"),
        ):
            A.quiescence()

    def test_receipt_directory_ancestry_fsynced_before_archive_unlink(self):
        events = []
        real_sync, real_unlink, real_copy = A.os.fsync, A.os.unlink, H.copy_verified

        def sync(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                events.append(
                    ("directory_fsync", Path(os.readlink("/proc/self/fd/" + str(fd))))
                )
            return real_sync(fd)

        def unlink(path, *args, **kwargs):
            events.append(("unlink", path))
            return real_unlink(path, *args, **kwargs)

        def copied(source, target, *args, **kwargs):
            events.append(("copy", source.name))
            return real_copy(source, target, *args, **kwargs)

        with (
            self.boundary(),
            patch.object(A.os, "fsync", side_effect=sync),
            patch.object(A.os, "unlink", side_effect=unlink),
            patch.object(H, "copy_verified", side_effect=copied),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = A.cleanup()
        local_tag = Path(result["before"]["local_path"]).parent
        external_tag = Path(result["before"]["external_path"]).parent
        unlink_index = next(i for i, event in enumerate(events) if event[0] == "unlink")
        synced_before = {
            event[1] for event in events[:unlink_index] if event[0] == "directory_fsync"
        }
        self.assertTrue(
            {
                local_tag,
                local_tag.parent,
                self.ops,
                external_tag,
                external_tag.parent,
                self.ext,
            }
            <= synced_before
        )
        first_copy = next(
            i
            for i, event in enumerate(events)
            if event == ("copy", "BEFORE_DELETE.json")
        )
        self.assertIn(("directory_fsync", local_tag), events[:first_copy])
        self.assertEqual(
            [event for event in events if event[0] == "unlink"],
            [("unlink", self.archive.name)],
        )

    def test_create_json_fsyncs_file_parent_namespace(self):
        synced = []
        real = A.os.fsync

        def sync(fd):
            synced.append(
                (
                    stat.S_ISDIR(os.fstat(fd).st_mode),
                    Path(os.readlink("/proc/self/fd/" + str(fd))),
                )
            )
            return real(fd)

        path = self.ops / "new-receipt.json"
        with patch.object(A.os, "fsync", side_effect=sync):
            A.create_json(path, {"fixture": True})
        self.assertEqual(synced, [(False, path), (True, self.ops)])

    def test_external_directory_fsync_unsupported_fails_before_unlink(self):
        real = A.os.fsync

        def sync(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                path = Path(os.readlink("/proc/self/fd/" + str(fd)))
                if path == self.ext or self.ext in path.parents:
                    raise OSError(errno.EINVAL, "external directory fsync unsupported")
            return real(fd)

        with (
            self.boundary(),
            patch.object(A.os, "fsync", side_effect=sync),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(OSError, "directory fsync unsupported"):
                A.cleanup()
        self.assertTrue(self.archive.exists())
        self.assertTrue(self.other.exists())
        failure = json.loads(
            next(
                (self.ops / "readiness_archive_cleanup156").glob("*/FAILURE.json")
            ).read_text()
        )
        self.assertEqual(failure["status"], "failed_archive_retained")
        self.assertEqual(failure["removed_paths"], [])

    def test_local_directory_fsync_unsupported_fails_before_unlink(self):
        real = A.os.fsync

        def sync(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                path = Path(os.readlink("/proc/self/fd/" + str(fd)))
                if path == self.ops or self.ops in path.parents:
                    raise OSError(errno.EINVAL, "local directory fsync unsupported")
            return real(fd)

        with (
            self.boundary(),
            patch.object(A.os, "fsync", side_effect=sync),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(OSError, "directory fsync unsupported"):
                A.cleanup()
        self.assertTrue(self.archive.exists())
        self.assertTrue(self.other.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
