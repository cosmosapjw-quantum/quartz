import os
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter import Gate, ranking, certified


class Contract(unittest.TestCase):
    def test_validation(self):
        for bad in (
            [(1, float("nan"))],
            [(1, 1.0), (1, 0)],
            [(1, 0)],
            [(True, 1)],
            [(3, 1)],
        ):
            with self.assertRaises(ValueError):
                ranking(1, [1, 2], bad)
        self.assertEqual(ranking(2, [0, 1, 2, 3], [(1, 0.5), (2, 0.5)]), [2, 1, 0, 3])
        self.assertIsNone(certified([[0, -1, 1], [1, 0, 0]]))
        self.assertEqual(certified([[0, -1, -1], [1, -1, -1]]), 0)

    @unittest.skipUnless(os.getenv("GQ4_BIN"), "build the Rust executable first")
    def test_real(self):
        with Gate(os.environ["GQ4_BIN"]) as gate:
            for bad in ([-1], [True], [64], [0, 0]):
                with self.assertRaises(ValueError):
                    gate.choose("gomoku7", bad, lambda: self.fail())
            self.assertEqual(
                gate.choose("gomoku7", [22, 0, 23, 7], lambda: self.fail()).action, 24
            )
            r = gate.choose("gomoku7", [], lambda: (17, [(17, 1)]))
            self.assertEqual(r.action, 17)
            self.assertFalse(r.skipped)
            self.assertEqual(r.probes[0][0], 17)


class Transport(unittest.TestCase):
    def test_invalid_time(self):
        for sec in [0, -1, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                Gate(__file__, timeout=sec)

    @unittest.skipUnless(os.name == "posix", "POSIX pipes")
    def test_stall(self):
        import tempfile

        with tempfile.TemporaryDirectory() as path:
            worker = Path(path) / "bad"
            worker.write_text("#!/bin/sh\nprintf '[1,'\nexec sleep 8\n")
            worker.chmod(0o700)
            with Gate(worker, timeout=0.1) as g:
                with self.assertRaises(TimeoutError):
                    g.query("hex5", [])
                with self.assertRaises(RuntimeError):
                    g.query("hex5", [])
