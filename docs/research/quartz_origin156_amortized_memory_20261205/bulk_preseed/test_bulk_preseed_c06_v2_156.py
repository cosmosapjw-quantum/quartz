"""Only V2 delta checks. Reuse V1 fixture construction, not its 13-test suite."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import bulk_preseed_c06_v2_156 as V
import test_bulk_preseed_c06_156 as F

H = V.H


class V2DeltaTests(unittest.TestCase):
    def setUp(self):
        self.f = F.BulkTests()
        self.f.setUp()
        self.stack = contextlib.ExitStack()
        self.stack.enter_context(
            patch.multiple(
                V,
                OPS=self.f.ops,
                C06=dict(F.B.C06),
                DATA_FILES=1,
                CAS_COUNT=2,
                INPUTS=dict(F.B.INPUTS),
            )
        )
        self.old_digest = next(iter(self.f.old["sizes"]))
        self.old_target = self.f.ext / "objects" / self.old_digest
        self.old_source = self.f.hot / "objects" / self.old_digest
        wrapper = self.f.ops / "v1-wrapper.py"
        wrapper.write_bytes(b"fixture original wrapper unchanged")
        self.stop = dict(
            schema="origin156_bulk_v1_prewrite_stop/v1",
            source_sha256=V.V1_SHA,
            head=V.C06["head"],
            phase="plan",
            helper_write_bytes_before_signal=0,
            no_PLAN_or_audit=True,
            no_quarantine=True,
            original_partial_unchanged=True,
            no_scientific_inputs_or_objects_deleted=True,
            publication_and_STATE_unchanged=dict(
                PUBLICATION=H.stable_sha(self.f.ext / "PUBLICATION156.jsonl")[0],
                STATE=H.stable_sha(self.f.hops / "STATE156.json")[0],
            ),
            controlled_processes=[
                dict(
                    pid=1704797,
                    exited=True,
                    script=str(wrapper),
                    script_sha256=H.stable_sha(wrapper)[0],
                ),
                dict(
                    pid=1704805,
                    exited=True,
                    script=str(Path(F.B.__file__)),
                    script_sha256=V.V1_SHA,
                ),
            ],
            V1_dispatch=dict(
                helper_sha256=V.V1_SHA,
                exit_code=-2,
                mirror_or_checkpoint_invoked=False,
                candidate_admitted=False,
            ),
        )
        self.stop_path = self.f.ops / "C06_BULK_V1_STOP156.json"
        self.stack.enter_context(
            patch.object(V, "V1_STOP_SHA", F.put(self.stop_path, self.stop))
        )

    def tearDown(self):
        self.stack.close()
        self.f.tearDown()

    def boundary(self):
        stack = contextlib.ExitStack()
        real = V.directory

        def directory(path):
            row = real(path)
            return (
                dict(row, device=row["device"] + 100)
                if path in (self.f.hot, self.f.ops)
                else row
            )

        for obj, name, value in [
            (V, "fixed_sources", None),
            (V, "quiescence", None),
            (V, "syncfs_barrier", None),
            (H, "verify_remote", None),
        ]:
            stack.enter_context(
                patch.object(
                    obj,
                    name,
                    return_value=dict(observed_users=[])
                    if name == "quiescence"
                    else value,
                )
            )
        stack.enter_context(patch.object(H, "git", return_value=""))
        stack.enter_context(patch.object(V, "directory", side_effect=directory))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        return stack

    def result(self):
        return json.loads(
            next((self.f.ops / "bulk_preseed156_v2").glob("*/RESULT.json")).read_text()
        )

    def test_exact_C05_reuse_skips_source_and_destination_hashes_with_honest_sets(self):
        before = self.f.authority()
        with (
            self.boundary(),
            patch.object(H, "stable_sha", wraps=H.stable_sha) as hashes,
        ):
            result = V.run()
        paths = [c.args[0] for c in hashes.call_args_list]
        self.assertNotIn(self.old_source, paths)
        self.assertNotIn(self.old_target, paths)
        self.assertNotIn(
            self.f.source, paths
        )  # missing-source SHA is computed in the real copy stream
        self.assertIn(self.f.target, paths)
        self.assertEqual(self.f.authority(), before)
        self.assertEqual(result["schema"], "origin156_C06_bulk_preseed/v2")
        self.assertEqual(result["source_CAS_fully_hashed"], 1)
        self.assertEqual(result["source_CAS_covered_by_manifest"], 2)
        self.assertEqual(result["source_CAS_stream_hashed"], [self.f.digest])
        self.assertEqual(
            result["source_CAS_deferred_to_original_mirror"], [self.old_digest]
        )
        self.assertEqual(
            result["destination_CAS_reused_published_C05"], [self.old_digest]
        )
        self.assertEqual(
            result["destination_CAS_fully_hashed_after_barrier"], [self.f.digest]
        )
        self.assertTrue(
            result["full_HOT_source_validation_deferred_to_original_H_mirror"]
        )
        self.assertEqual(result["syncfs_calls"], 1)
        self.assertFalse(result["mirror_invoked"])

    def test_unindexed_existing_external_fullhashes_source_deferred_and_original_mirror_gates_remain(
        self,
    ):
        raw = b"existing unindexed bytes"
        digest = hashlib.sha256(raw).hexdigest()
        src = self.f.hot / "objects" / digest
        dst = self.f.ext / "objects" / digest
        src.write_bytes(raw)
        dst.write_bytes(raw)
        path = self.f.hot / "MANIFEST-C06.json"
        m = json.loads(path.read_text())
        rel = "unindexed.dat"
        m["data"][rel] = digest
        m["data_meta"][rel] = dict(
            bytes=len(raw),
            mode=0o644,
            source_type="regular_file",
            symlink_target=None,
            restore_type="regular_file_from_verified_bytes",
        )
        msha = F.put(path, m)
        pub = self.f.hot / "PUBLICATION156.jsonl"
        rows = [json.loads(s) for s in pub.read_text().splitlines()]
        rows[-1].update(manifest_sha=msha, data_files=2, cas_unique_objects_verified=3)
        pub.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        with (
            patch.multiple(
                V, C06=dict(V.C06, manifest_sha=msha), DATA_FILES=2, CAS_COUNT=3
            ),
            self.boundary(),
            patch.object(H, "stable_sha", wraps=H.stable_sha) as hashes,
        ):
            result = V.run()
        paths = [c.args[0] for c in hashes.call_args_list]
        self.assertEqual(paths.count(dst), 2)
        self.assertNotIn(src, paths)
        self.assertEqual(result["destination_CAS_fresh_existing_pre_barrier"], [digest])
        self.assertEqual(
            set(result["source_CAS_deferred_to_original_mirror"]),
            {self.old_digest, digest},
        )
        self.assertEqual(
            set(result["destination_CAS_fully_hashed_after_barrier"]),
            {self.f.digest, digest},
        )
        with (
            patch.object(H, "verify_remote"),
            patch.object(H, "git", return_value=""),
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(H, "stable_sha", wraps=H.stable_sha) as final_hashes,
        ):
            H.mirror("C06")
        final_paths = [c.args[0] for c in final_hashes.call_args_list]
        self.assertIn(src, final_paths)
        self.assertIn(self.old_source, final_paths)
        self.assertIn(dst, final_paths)
        self.assertEqual(H.load_state()["last_external_stage"], "C06")

    def test_corrupt_deferred_HOT_is_not_falsely_verified_and_original_mirror_refuses(
        self,
    ):
        self.old_source.write_bytes(b"X" * self.old_source.stat().st_size)
        before = self.f.authority()
        with self.boundary():
            result = V.run()
        self.assertIn(self.old_digest, result["source_CAS_deferred_to_original_mirror"])
        self.assertNotIn(self.old_digest, result["source_CAS_stream_hashed"])
        with (
            patch.object(H, "verify_remote"),
            patch.object(H, "git", return_value=""),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "HOT CAS identity"):
                H.mirror("C06")
        self.assertEqual(self.f.authority(), before)
        self.assertEqual(H.load_state()["last_external_stage"], "C05")

    def test_C05_reuse_stat_change_after_barrier_refuses_with_all_evidence_retained(
        self,
    ):
        before_state = (self.f.hops / "STATE156.json").read_bytes()
        before_pub = (self.f.ext / "PUBLICATION156.jsonl").read_bytes()

        def change(root):
            self.old_target.chmod((self.old_target.stat().st_mode & 0o777) ^ 0o100)

        with self.boundary(), patch.object(V, "syncfs_barrier", side_effect=change):
            with self.assertRaisesRegex(RuntimeError, "published C05 CAS changed"):
                V.run()
        result = self.result()
        self.assertEqual(
            result["status"], "failed_all_staged_and_quarantined_evidence_retained"
        )
        self.assertTrue(self.f.target.exists())
        self.assertTrue(Path(result["quarantined"][0]["destination"]).exists())
        self.assertEqual((self.f.hops / "STATE156.json").read_bytes(), before_state)
        self.assertEqual((self.f.ext / "PUBLICATION156.jsonl").read_bytes(), before_pub)

    def test_V1_stop_proof_phase_live_PID_and_fresh_boundary_required(self):
        altered = dict(self.stop, phase="copy")
        new_sha = F.put(self.stop_path, altered)
        with self.boundary(), patch.object(V, "V1_STOP_SHA", new_sha):
            with self.assertRaisesRegex(RuntimeError, "V1 stop/no-write"):
                V.run()
        F.put(self.stop_path, self.stop)
        real = Path.exists

        def exists(path):
            return True if str(path) == "/proc/1704805" else real(path)

        with self.boundary(), patch.object(Path, "exists", exists):
            with self.assertRaisesRegex(RuntimeError, "recorded V1 PID"):
                V.run()
        (self.f.ops / "bulk_preseed156").mkdir()
        with self.boundary(), self.assertRaisesRegex(RuntimeError, "V1 audit appeared"):
            V.run()
        self.assertTrue(self.f.partial.exists())
        self.assertFalse(self.f.target.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
