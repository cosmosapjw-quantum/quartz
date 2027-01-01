"""Real temp copies/renameat2/readbacks; syncfs, deployment, Git and census mocked."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import bulk_preseed_c06_156 as B
from fixtures156 import COMMON_BYTES, make_package, state_for, write_stage

H = B.H


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return sha(path.read_bytes())


class BulkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="bulk156-test-")
        self.base = Path(self.tmp.name)
        self.repo, self.hot, self.hops, self.ops, self.ext, self.run = (
            self.base / n for n in ("repo", "hot", "hops", "ops", "external", "run")
        )
        self.docs = self.repo / "docs"
        self.docs.mkdir(parents=True)
        (self.docs / "common156.py").write_bytes(COMMON_BYTES)
        self.ops.mkdir()
        self.hops.mkdir()
        self.run.mkdir()
        self.stack = contextlib.ExitStack()
        self.boot = {}
        self.stack.enter_context(
            patch.multiple(
                H,
                ROOT=self.repo,
                D=self.docs,
                HOT=self.hot,
                OPS=self.hops,
                RUN=self.run,
                EXTERNAL=self.ext,
                LOGICAL=self.ext,
                BOOTSTRAP=self.boot,
            )
        )
        self.stack.enter_context(patch.object(B, "OPS", self.ops))
        self.old = make_package(H, self.ext, 15, (b"published old CAS",))
        shutil.copytree(self.ext, self.hot)
        self.boot.update(
            {
                k: self.old["rows"][9][k]
                for k in ("head", "tree", "manifest_sha", "bundle_sha")
            }
        )
        put(self.hops / "STATE156.json", state_for(H, self.old, self.hot, self.ext))
        self.raw = b"new owned C06 source bytes"
        self.digest = sha(self.raw)
        self.latest = write_stage(H, self.hot, 15, [self.raw], True)
        self.stack.enter_context(
            patch.multiple(
                B,
                C06={k: self.latest[k] for k in ("head", "tree", "manifest_sha")},
                DATA_FILES=1,
                CAS_COUNT=2,
            )
        )
        self.source = self.hot / "objects" / self.digest
        self.target = self.ext / "objects" / self.digest
        self.partial = self.target.with_name(self.digest + ".partial")
        self.partial.write_bytes(self.raw)
        owner = self.ops / "run_C06_checkpoint_retry156.py"
        waiter = self.ops / "wait_C06_then_publish156.py"
        owner.write_bytes(b"fixture exited owner\n")
        waiter.write_bytes(b"fixture exited waiter\n")
        interrupt = dict(
            schema="origin156_owned_storage_interrupt/v1",
            unix_ns=1,
            head=self.latest["head"],
            external_published_stage="C05",
            HOT_published_stage="C06",
            controlled_processes=[
                dict(
                    pid=1000000000,
                    owned_script=str(waiter),
                    script_sha256=sha(waiter.read_bytes()),
                    signal="SIGTERM",
                    open_files=[],
                ),
                dict(
                    pid=1000000001,
                    owned_script=str(owner),
                    script_sha256=sha(owner.read_bytes()),
                    signal="SIGINT",
                    open_files=[
                        dict(fd="3", target=str(self.source)),
                        dict(fd="4", target=str(self.partial)),
                    ],
                ),
            ],
            data_or_partial_deleted=False,
            STATE_or_ledger_or_adapter_changed=False,
            interruption_is_not_success=True,
        )
        info = H.stamp(self.partial)
        inventory = dict(
            schema="origin156_post_interrupt_partial_inventory/v1",
            unix_ns=2,
            owned_writers_exited=True,
            interrupt_receipt=str(self.ops / "C06_MIRROR_INTERRUPT156.json"),
            files_mutated=False,
            partial_files=[
                dict(
                    path=str(self.partial),
                    relative=str(self.partial.relative_to(self.ext)),
                    sha256=self.digest,
                    **{
                        k: info[k]
                        for k in ("bytes", "device", "inode", "mtime_ns", "ctime_ns")
                    },
                    HOT_target=str(self.source),
                    matches_complete_HOT=True,
                    matches_HOT_prefix=True,
                )
            ],
        )
        inputs = {
            "C06_MIRROR_INTERRUPT156.json": put(
                self.ops / "C06_MIRROR_INTERRUPT156.json", interrupt
            ),
            "C06_POST_INTERRUPT_PARTIALS156.json": put(
                self.ops / "C06_POST_INTERRUPT_PARTIALS156.json", inventory
            ),
        }
        self.stack.enter_context(patch.object(B, "INPUTS", inputs))

    def tearDown(self):
        self.stack.close()
        self.tmp.cleanup()

    def boundary(self):
        stack = contextlib.ExitStack()
        real = B.directory

        def directory(path):
            info = real(path)
            return (
                dict(info, device=info["device"] + 100)
                if path in (self.hot, self.ops)
                else info
            )

        stack.enter_context(patch.object(B, "fixed_sources"))
        stack.enter_context(patch.object(B, "directory", side_effect=directory))
        stack.enter_context(
            patch.object(
                B,
                "quiescence",
                return_value=dict(observed_users=[], complete_process_census=False),
            )
        )
        stack.enter_context(patch.object(H, "verify_remote"))
        stack.enter_context(patch.object(H, "git", return_value=""))
        stack.enter_context(patch.object(B, "syncfs_barrier"))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        return stack

    def authority(self):
        return {
            str(p): (p.read_bytes(), H.stamp(p))
            for p in (
                self.hops / "STATE156.json",
                self.ext / "PUBLICATION156.jsonl",
                self.hot / "PUBLICATION156.jsonl",
                self.ext / "objects" / next(iter(self.old["sizes"])),
            )
        }

    def result(self):
        return json.loads(
            next((self.ops / "bulk_preseed156").glob("*/RESULT.json")).read_text()
        )

    def test_success_single_barrier_no_external_file_fsync_and_original_authority_unchanged(
        self,
    ):
        before = self.authority()
        events = []
        real = B.os.fsync
        real_hash = H.stable_sha

        def sync(fd):
            path = Path(os.readlink("/proc/self/fd/" + str(fd)))
            if path == self.ext or self.ext in path.parents:
                events.append(
                    (
                        "dirsync"
                        if stat.S_ISDIR(os.fstat(fd).st_mode)
                        else "external_file_fsync",
                        str(path),
                    )
                )
            return real(fd)

        def barrier(root):
            events.append(("syncfs", str(root)))

        def hashed(path, *args, **kwargs):
            if path == self.target:
                events.append(("destination_readback", str(path)))
            return real_hash(path, *args, **kwargs)

        with (
            self.boundary(),
            patch.object(B, "syncfs_barrier", side_effect=barrier),
            patch.object(B.os, "fsync", side_effect=sync),
            patch.object(H, "stable_sha", side_effect=hashed),
        ):
            result = B.run()
        self.assertEqual(
            result["status"], "unpublished_staging_barrier_and_readback_verified"
        )
        self.assertEqual(result["syncfs_calls"], 1)
        self.assertEqual(self.authority(), before)
        self.assertEqual(self.target.read_bytes(), self.raw)
        self.assertFalse(self.partial.exists())
        q = Path(result["quarantined"][0]["destination"])
        self.assertEqual(q.read_bytes(), self.raw)
        self.assertEqual(q.stat().st_ino, result["quarantined"][0]["before"]["inode"])
        self.assertEqual(self.source.stat().st_nlink, 1)
        self.assertNotEqual(self.source.stat().st_ino, self.target.stat().st_ino)
        self.assertEqual(sum(e[0] == "syncfs" for e in events), 1)
        self.assertFalse(any(e[0] == "external_file_fsync" for e in events))
        barrier_index = next(i for i, e in enumerate(events) if e[0] == "syncfs")
        self.assertTrue(
            all(
                i > barrier_index
                for i, e in enumerate(events)
                if e[0] in ("dirsync", "destination_readback")
            )
        )
        self.assertFalse(result["publication_or_STATE_modified"])
        self.assertFalse(result["mirror_invoked"])
        self.assertEqual(result["deleted_files"], [])

    def test_original_mirror_rehashes_unknown_CAS_and_accepts_staged_metadata(self):
        with self.boundary():
            B.run()
        with (
            patch.object(H, "verify_remote"),
            patch.object(H, "git", return_value=""),
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(H, "stable_sha", wraps=H.stable_sha) as hashes,
            patch.object(H, "copy_verified", wraps=H.copy_verified) as copies,
        ):
            H.mirror("C06")
        self.assertIn(self.target, [c.args[0] for c in hashes.call_args_list])
        self.assertTrue(
            all("hot_operations156" in c.args[1].parts for c in copies.call_args_list)
        )
        receipt = json.loads(next(self.hops.glob("MIRROR-C06-*.json")).read_text())
        self.assertIn(self.digest, receipt["freshly_rehashed_existing_CAS"])
        self.assertEqual(receipt["copied_CAS"], [])
        self.assertEqual(H.load_state()["last_external_stage"], "C06")
        self.assertEqual(H.package(self.ext)["latest"], self.latest)
        self.assertEqual(H.package(self.hot, full_cas=True)["latest"], self.latest)

    def test_unknown_partial_refuses_before_any_mutation(self):
        before = self.authority()
        unknown = self.ext / "objects" / ("a" * 64 + ".partial")
        unknown.write_bytes(b"unknown preserve")
        with (
            self.boundary(),
            self.assertRaisesRegex(RuntimeError, "unknown or missing active partial"),
        ):
            B.run()
        self.assertEqual(self.authority(), before)
        self.assertEqual(unknown.read_bytes(), b"unknown preserve")
        self.assertTrue(self.partial.exists())
        self.assertFalse((self.ops / "bulk_preseed156").exists())

    def test_owned_partial_stat_hash_change_refuses_before_quarantine(self):
        self.partial.write_bytes(b"X" * len(self.raw))
        before = self.authority()
        with (
            self.boundary(),
            self.assertRaisesRegex(RuntimeError, "owned partial bytes/stat changed"),
        ):
            B.run()
        self.assertTrue(self.partial.exists())
        self.assertEqual(self.authority(), before)

    def test_existing_destination_conflict_is_never_overwritten(self):
        self.target.write_bytes(b"X" * len(self.raw))
        before = H.stamp(self.target)
        with (
            self.boundary(),
            self.assertRaisesRegex(RuntimeError, "existing destination SHA"),
        ):
            B.run()
        self.assertEqual(H.stamp(self.target), before)
        self.assertTrue(self.partial.exists())

    def test_actual_rename_no_replace_preserves_both_files(self):
        source = self.base / "rename-source"
        target = self.base / "rename-target"
        source.write_bytes(b"source")
        target.write_bytes(b"target")
        with self.assertRaises(OSError):
            B.rename_no_replace(source, target)
        self.assertEqual(source.read_bytes(), b"source")
        self.assertEqual(target.read_bytes(), b"target")

    def test_syncfs_failure_preserves_staged_quarantine_and_authority(self):
        before = self.authority()
        with (
            self.boundary(),
            patch.object(
                B, "syncfs_barrier", side_effect=OSError("syncfs fixture failure")
            ),
        ):
            with self.assertRaisesRegex(OSError, "syncfs fixture failure"):
                B.run()
        result = self.result()
        self.assertEqual(
            result["status"], "failed_all_staged_and_quarantined_evidence_retained"
        )
        self.assertEqual(self.authority(), before)
        self.assertEqual(self.target.read_bytes(), self.raw)
        self.assertEqual(
            Path(result["quarantined"][0]["destination"]).read_bytes(), self.raw
        )
        self.assertEqual(result["syncfs_calls"], 1)

    def test_directory_barrier_failure_preserves_all_material(self):
        real = B.fsync_directory
        before = self.authority()

        def sync(path):
            if path == self.ext or self.ext in path.parents:
                raise OSError("external dirsync fixture failure")
            return real(path)

        with self.boundary(), patch.object(B, "fsync_directory", side_effect=sync):
            with self.assertRaisesRegex(OSError, "dirsync fixture failure"):
                B.run()
        self.assertEqual(self.authority(), before)
        self.assertTrue(self.target.exists())
        self.assertEqual(len(self.result()["quarantined"]), 1)

    def test_post_barrier_corruption_refuses_without_deleting_evidence(self):
        before = self.authority()

        def corrupt(root):
            self.target.write_bytes(b"X" * len(self.raw))

        with self.boundary(), patch.object(B, "syncfs_barrier", side_effect=corrupt):
            with self.assertRaisesRegex(RuntimeError, "post-barrier destination"):
                B.run()
        self.assertEqual(self.authority(), before)
        self.assertEqual(self.target.read_bytes(), b"X" * len(self.raw))
        self.assertEqual(
            Path(self.result()["quarantined"][0]["destination"]).read_bytes(), self.raw
        )

    def test_destination_changed_after_readback_is_caught_by_final_stat(self):
        real = H.stable_sha
        before = self.authority()

        def late(path, *args, **kwargs):
            result = real(path, *args, **kwargs)
            if path == self.target:
                self.target.write_bytes(b"X" * len(self.raw))
            return result

        with self.boundary(), patch.object(H, "stable_sha", side_effect=late):
            with self.assertRaisesRegex(RuntimeError, "source/destination changed"):
                B.run()
        self.assertEqual(self.authority(), before)
        self.assertEqual(
            self.result()["status"],
            "failed_all_staged_and_quarantined_evidence_retained",
        )

    def test_HOT_changed_after_destination_readback_is_caught_by_final_stat(self):
        real = B.context
        count = 0

        def late():
            nonlocal count
            result = real()
            count += 1
            if count == 3:
                self.source.write_bytes(b"X" * len(self.raw))
            return result

        with self.boundary(), patch.object(B, "context", side_effect=late):
            with self.assertRaisesRegex(RuntimeError, "source/destination changed"):
                B.run()
        self.assertTrue(self.target.exists())
        self.assertEqual(
            self.result()["status"],
            "failed_all_staged_and_quarantined_evidence_retained",
        )

    def test_actual_receipt_pin_and_live_PID_refuse(self):
        p = self.ops / "C06_MIRROR_INTERRUPT156.json"
        raw = p.read_bytes()
        p.write_bytes(raw + b" ")
        with self.assertRaisesRegex(RuntimeError, "authority SHA"):
            B.owned_inputs()
        value = json.loads(raw)
        value["controlled_processes"][0]["pid"] = os.getpid()
        B.INPUTS[p.name] = put(p, value)
        with self.assertRaisesRegex(RuntimeError, "recorded PID exists"):
            B.owned_inputs()
        self.assertTrue(self.partial.exists())

    def test_wrong_stage_or_changed_HEAD_gate_prevents_mutation(self):
        with self.boundary(), patch.object(B, "C06", dict(B.C06, head="f" * 40)):
            with self.assertRaisesRegex(RuntimeError, "interrupted C05/C06"):
                B.run()
        with (
            self.boundary(),
            patch.object(
                H, "verify_remote", side_effect=RuntimeError("live HEAD differs")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "live HEAD"):
                B.run()
        self.assertTrue(self.partial.exists())
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
