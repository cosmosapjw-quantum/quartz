"""Local fake-process tests. No real process signal is sent by this suite."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "qmc_guard156", Path(__file__).with_name("qmc_guard156.py")
)
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


class GuardTests(unittest.TestCase):
    def fake(self):
        parent = dict(
            pid=100,
            startticks=1000,
            ppid=99,
            uid=os.getuid(),
            state="S",
            cmdline_sha256="a",
            script_argument="/fixture/" + G.SCRIPT,
            ancestors=[],
        )
        ancestor = {k: parent[k] for k in ("pid", "startticks", "ppid", "uid")}
        child = dict(
            parent, pid=101, startticks=1001, ppid=100, state="R", ancestors=[ancestor]
        )
        stopped = dict(child, pid=102, startticks=1002, state="T")
        rows = [parent, child, stopped]
        guardian = G.Guardian.__new__(G.Guardian)
        guardian.plan = dict(
            parent_pid=100,
            parent_startticks=1000,
            boot_id="fixture",
            initial_processes=copy.deepcopy(rows),
        )
        guardian.admitted = {G.key(row): copy.deepcopy(row) for row in rows}
        guardian.owned, guardian.skipped, guardian.events = {}, set(), 0
        guardian.journal_errors = []
        events, live, sent = [], {row["pid"]: copy.deepcopy(row) for row in rows}, []
        guardian.event = lambda kind, **fields: events.append((kind, fields))
        guardian.check_release = lambda: None

        def proc(pid, command=False):
            return copy.deepcopy(live.get(pid))

        def send(fd, sig, info, flags):
            events.append(("kernel_signal", dict(pid=fd, signal=sig)))
            sent.append((fd, sig))
            live[fd]["state"] = "T" if sig == signal.SIGSTOP else "R"

        return guardian, live, sent, events, proc, send

    def signals(self, proc, send):
        return (
            patch.object(G, "proc", proc),
            patch.object(G.os, "pidfd_open", lambda pid, flags: pid),
            patch.object(G.signal, "pidfd_send_signal", send),
            patch.object(G.os, "close", lambda fd: None),
        )

    def test_parent_first_closure_and_original_stop_never_resumed(self):
        g, live, sent, events, proc, send = self.fake()
        a, b, c, d = self.signals(proc, send)
        with (
            a,
            b,
            c,
            d,
            patch.object(G, "tree", lambda *args: copy.deepcopy(list(live.values()))),
            patch.object(G.time, "sleep", lambda x: None),
        ):
            g.pause_closure()
            self.assertEqual(sent, [(100, signal.SIGSTOP), (101, signal.SIGSTOP)])
            result = g.resume_owned()
        self.assertEqual(sent[-2:], [(101, signal.SIGCONT), (100, signal.SIGCONT)])
        self.assertEqual(live[102]["state"], "T")
        self.assertTrue(
            all(x["status"] == "SIGCONT_sent_running_state_observed" for x in result)
        )
        for index, (kind, fields) in enumerate(events):
            if kind == "kernel_signal" and fields["signal"] == signal.SIGSTOP:
                self.assertTrue(
                    any(
                        k == "sigstop_intent" and v["target"]["pid"] == fields["pid"]
                        for k, v in events[:index]
                    )
                )

    def test_pid_reuse_rejected_before_any_signal(self):
        g, live, sent, events, proc, send = self.fake()
        live[100]["startticks"] += 1
        a, b, c, d = self.signals(proc, send)
        with a, b, c, d:
            with self.assertRaisesRegex(RuntimeError, "identity"):
                g.pause_one(g.plan["initial_processes"][0])
            self.assertEqual(g.resume_owned(), [])
        self.assertEqual(sent, [])

    def test_failed_stop_send_is_not_owned_for_continue(self):
        g, live, sent, events, proc, send = self.fake()

        def failure(*args):
            raise PermissionError("fixture send failure")

        a, b, c, d = self.signals(proc, failure)
        with a, b, c, d:
            with self.assertRaises(PermissionError):
                g.pause_one(g.plan["initial_processes"][0])
            result = g.resume_owned()
        self.assertEqual(result[0]["status"], "SIGSTOP_not_sent_no_SIGCONT")

    def test_post_stop_journal_failure_still_continues_owned(self):
        g, live, sent, events, proc, send = self.fake()
        original = g.event

        def fail_ack(kind, **fields):
            if kind == "sigstop_sent":
                raise OSError("fixture journal failure after successful STOP")
            return original(kind, **fields)

        g.event = fail_ack
        a, b, c, d = self.signals(proc, send)
        with a, b, c, d:
            with self.assertRaises(OSError):
                g.pause_one(g.plan["initial_processes"][0])
            result = g.resume_owned()
        self.assertEqual(sent, [(100, signal.SIGSTOP), (100, signal.SIGCONT)])
        self.assertEqual(result[0]["state"], "R")

    def test_new_descendant_gets_immutable_extension(self):
        g, live, sent, events, proc, send = self.fake()
        new = dict(live[101], pid=103, startticks=1003)
        live[103] = new
        a, b, c, d = self.signals(proc, send)
        with (
            a,
            b,
            c,
            d,
            patch.object(G, "tree", lambda *args: copy.deepcopy(list(live.values()))),
            patch.object(G.time, "sleep", lambda x: None),
        ):
            g.pause_closure()
            self.assertIn((103, signal.SIGSTOP), sent)
            g.resume_owned()
        self.assertTrue(
            any(
                kind == "immutable_plan_extension"
                and fields["original_process"]["pid"] == 103
                for kind, fields in events
            )
        )

    def test_stale_lease_and_absolute_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            ops = Path(directory)
            base = ops / "qmc_guard156"
            path = base / "fixture"
            path.mkdir(parents=True)
            g = G.Guardian.__new__(G.Guardian)
            g.path, g.plan_sha, g.cancel = path, "digest", None
            g.plan = dict(
                session="fixture",
                boot_id="boot",
                created_boottime_ns=100,
                created_unix_ns=1,
            )
            with patch.object(G, "OPS", ops), patch.object(G, "BASE", base):
                G.save(
                    path / "LEASE.json",
                    dict(
                        plan_sha256="digest",
                        session="fixture",
                        boot_id="boot",
                        boottime_ns=100,
                    ),
                )
                with patch.object(G, "clock", lambda: 100 + G.LEASE_NS):
                    with self.assertRaisesRegex(G.Release, "lease_stale"):
                        g.check_release()
                with patch.object(G, "clock", lambda: 100 + G.MAX_NS):
                    with self.assertRaisesRegex(G.Release, "two_hour"):
                        g.check_release()

    def test_only_new_matching_v3_finish_or_explicit_release(self):
        with tempfile.TemporaryDirectory() as directory:
            ops = Path(directory)
            base = ops / "qmc_guard156"
            path = base / "fixture"
            path.mkdir(parents=True)
            g = G.Guardian.__new__(G.Guardian)
            g.path, g.plan_sha, g.cancel = path, "digest", None
            g.plan = dict(
                session="fixture",
                boot_id="boot",
                created_boottime_ns=100,
                created_unix_ns=1,
            )
            value = dict(
                qmc_guard_session="fixture",
                observed_unix_ns=5,
                phase="failed_preserve_all_evidence",
            )
            (ops / "FINISH_OPERATIONS156.json").write_text(json.dumps(value))
            with (
                patch.object(G, "OPS", ops),
                patch.object(G, "BASE", base),
                patch.object(G, "clock", lambda: 200),
            ):
                G.save(
                    path / "LEASE.json",
                    dict(
                        plan_sha256="digest",
                        session="fixture",
                        boot_id="boot",
                        boottime_ns=100,
                    ),
                )
                g.check_release()  # The already-failed old FINISH cannot trigger a release.
                (ops / G.FINISH).write_text(json.dumps(value))
                with self.assertRaisesRegex(G.Release, "V3_failed"):
                    g.check_release()
                G.save(
                    path / "RELEASE.json", dict(plan_sha256="digest", session="fixture")
                )
                with self.assertRaisesRegex(G.Release, "explicit_release"):
                    g.check_release()


if __name__ == "__main__":
    unittest.main(verbosity=2)
