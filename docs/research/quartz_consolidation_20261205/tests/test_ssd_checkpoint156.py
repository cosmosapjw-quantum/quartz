#!/usr/bin/env python3
"""Bounded local orchestration failure fixtures; no scientific or remote work."""

from pathlib import Path
import contextlib
import importlib.util
import io
import json
import tempfile
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "ssd_checkpoint156", HERE.parent / "ssd_checkpoint156.py"
)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


class Checks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ssd_fixture_", dir=HERE)
        self.root = Path(self.temp.name)
        self.hot, self.epoch, self.raw = (
            self.root / x for x in ("hot", "epoch", "raw")
        )
        for p in (self.hot, self.epoch, self.raw):
            p.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def adapter_context(self, barrier_error=None, full_error=None):
        events = []
        h = types.SimpleNamespace(
            latest={"stage": "C06", "head": "6" * 40, "tree": "a" * 40}
        )

        def package(path, full_cas=False):
            self.assertEqual(path, self.hot)
            events.append(("package", full_cas))
            if full_cas and full_error:
                raise full_error
            return {
                "latest": dict(h.latest),
                "publication_sha": "1" * 64,
                "sizes": {"2" * 64: 5},
            }

        def checkpoint(stage, note, extra=()):
            events.append(("common", stage))
            h.latest = {"stage": stage, "head": "7" * 40, "tree": "b" * 40}
            return dict(h.latest)

        def barrier():
            events.append(("syncfs", True))
            if barrier_error:
                raise barrier_error
            return {"syncfs_calls": 1}

        def forbidden(*args, **kwargs):
            raise AssertionError("legacy USB/state/mirror call is forbidden")

        h.package = package
        h.preseed_run = lambda: (
            events.append(("preseed", True)) or {"unique_RUN_digests": 1}
        )
        h.verify_remote = lambda latest: events.append(("remote", latest["stage"]))
        h.load_state = h.mirror = h.external_identity = forbidden
        common = types.SimpleNamespace(BACKUP=self.hot, checkpoint=checkpoint)
        stack = contextlib.ExitStack()
        for name, value in [
            ("HOT", self.hot),
            ("EPOCH", self.epoch),
            ("RAW", self.raw),
        ]:
            stack.enter_context(patch.object(M, name, value))
        stack.enter_context(
            patch.object(M, "source_pins", return_value={"fixture": "pinned"})
        )
        stack.enter_context(patch.object(M, "sequence"))
        stack.enter_context(patch.object(M, "legacy_unchanged"))
        stack.enter_context(patch.object(M, "quiescent", return_value=[]))
        stack.enter_context(patch.object(M, "sync_hot", side_effect=barrier))
        adapter = M.SSDCheckpoint(
            h, common, {"fixture": "pinned"}, "p" * 64, "o" * 64, dict(h.latest)
        )
        return stack, adapter, h, events

    def test_success_requires_barrier_and_full_readback_without_legacy_call(self):
        stack, adapter, h, events = self.adapter_context()
        with stack:
            result = adapter("C07", "original definition")
        self.assertEqual(result["stage"], "C07")
        self.assertLess(
            events.index(("preseed", True)), events.index(("common", "C07"))
        )
        self.assertLess(events.index(("common", "C07")), events.index(("syncfs", True)))
        self.assertLess(events.index(("syncfs", True)), events.index(("package", True)))
        state = json.loads((self.epoch / "STATE-C07.json").read_text())
        self.assertFalse(state["usb_copy_complete"])
        self.assertFalse(state["full_restore_completed"])
        self.assertTrue(state["same_device_failure_domain"])

    def test_post_commit_barrier_failure_keeps_observed_commit_without_success_receipt(
        self,
    ):
        stack, adapter, h, events = self.adapter_context(
            barrier_error=OSError("injected syncfs EIO")
        )
        with stack, self.assertRaisesRegex(OSError, "syncfs"):
            adapter("C07", "one admission")
        self.assertEqual(h.latest["stage"], "C07")
        self.assertEqual(adapter.latest["stage"], "C06")
        self.assertFalse((self.epoch / "STATE-C07.json").exists())
        self.assertEqual(events.count(("common", "C07")), 1)
        self.assertNotIn(("package", True), events)

    def test_full_CAS_failure_cannot_mark_checkpoint_complete(self):
        stack, adapter, h, events = self.adapter_context(
            full_error=RuntimeError("corrupted CAS")
        )
        with stack, self.assertRaisesRegex(RuntimeError, "corrupted CAS"):
            adapter("C07", "one admission")
        self.assertFalse((self.epoch / "STATE-C07.json").exists())
        self.assertEqual(h.latest["stage"], "C07")
        self.assertEqual(adapter.latest["stage"], "C06")

    def test_stage_skip_is_rejected_before_common(self):
        stack, adapter, h, events = self.adapter_context()
        with stack, self.assertRaisesRegex(RuntimeError, "stage order"):
            adapter("C08", "must not skip C07")
        self.assertEqual(events, [])

    def test_failed_USB_receipt_cannot_be_relabelled_completed(self):
        finish = {
            "phase": "failed_preserve_all_evidence",
            "completed": False,
            "automatic_retry": False,
            "last_returncode": 241,
        }
        observed = {
            "schema": "origin156_usb_copy_stop_observation/v1",
            "status": "preseed_and_parent_drivers_terminated_failure_preserved",
            "processes_present": {str(p): False for p in M.STOPPED},
            "finish": finish,
            "finish_sha256": M.EVIDENCE_PINS["FINISH_OPERATIONS_V3_156.json"],
        }
        stop = {
            "schema": "origin156_controlled_usb_copy_stop/v1",
            "status": "exact_child_identity_verified_before_SIGTERM",
            "pid": 1881777,
            "signal": "SIGTERM",
            "other_processes_signalled": False,
            "scientific_trials_modified": False,
        }
        M.check_stop(stop, observed, finish)
        finish["completed"] = True
        with self.assertRaisesRegex(RuntimeError, "must remain failed"):
            M.check_stop(stop, observed, finish)

    def test_evidence_copy_is_exclusive_and_source_pin_enforced(self):
        source, target = self.root / "source", self.root / "target"
        source.write_bytes(b"private failure evidence")
        expected = M.identity(source)["sha256"]
        M.copy_private(source, target, expected)
        source.write_bytes(b"changed source")
        with self.assertRaisesRegex(RuntimeError, "identity differs"):
            M.copy_private(source, self.root / "other", expected)
        with self.assertRaises(FileExistsError):
            M.save_bytes(target, b"overwrite refused")
        self.assertEqual(target.read_bytes(), b"private failure evidence")

    def test_loop_stops_after_failure_and_uses_original_C10_callback_only(self):
        rows = [
            ("C" + str(i).zfill(2), "title", "definition", ["lineage"])
            for i in range(7, 11)
        ]
        publisher = types.SimpleNamespace(STAGES=rows)
        finalizer = types.SimpleNamespace(close=lambda: None)
        calls = []

        def stage(label, title, definition, lineage, **kwargs):
            calls.append((label, kwargs["before_checkpoint"]))
            if label == "C08":
                raise RuntimeError("actual stage failed; preserve admission")
            M.save(self.epoch / ("STATE-" + label + ".json"), {"stage": label})
            return {"stage": label}

        M.save(self.epoch / "STATE-C06.json", {"stage": "C06"})
        with (
            patch.object(M, "EPOCH", self.epoch),
            patch.object(M, "RAW", self.raw),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "actual stage failed"):
                M.run_stages(
                    types.SimpleNamespace(stage=stage), publisher, finalizer, None
                )
        self.assertEqual(calls, [("C07", None), ("C08", None)])
        self.assertFalse((self.epoch / "C09.log").exists())
        self.assertFalse((self.epoch / "C10.log").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
