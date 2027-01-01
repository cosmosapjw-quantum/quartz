import unittest, copy, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/research"))
from quartz_mutation_harness import record, generate, stage_event


def fixture():
    return {
        "seq131_proposal": {"masses": {"M": 100.0, "R": 80.0, "V": 70.0}},
        "seq132_proposal": {
            "masses": {"M": 100.0, "S": 100.0, "G": 90.0, "T": 90.0, "F": 75.0}
        },
    }


def row(f="a"):
    return dict(
        candidate="S",
        baseline="M",
        family=f,
        score=0.5,
        candidate_moves=4,
        baseline_moves=4,
        candidate_nn=8,
        baseline_nn=16,
        candidate_cpu=3,
        baseline_cpu=4,
        candidate_proof=0,
        baseline_proof=0,
    )


class Test(unittest.TestCase):
    def test_typed_credit(self):
        w = fixture()
        self.assertTrue(record(w, "C7", "arena", "X1", "a" * 64, [row()]))
        m = copy.deepcopy(w["seq132_proposal"]["masses"])
        self.assertGreater(m["S"], 100.0)
        self.assertFalse(record(w, "C8", "arena", "X1", "b" * 64, [row()]))
        self.assertEqual(m, w["seq132_proposal"]["masses"])
        x = row()
        x["candidate_nn"] = 7
        with self.assertRaises(AssertionError):
            record(w, "C8", "arena", "X1", "b" * 64, [x])
        self.assertTrue(
            record(
                w, "C8", "calibration", "X1", "c" * 64, diagnostic={"probe_brier": 0.1}
            )
        )
        self.assertEqual(m, w["seq132_proposal"]["masses"])
        with self.assertRaises(AssertionError):
            record(w, "C8", "train", "X1", "d" * 64, [row("b")])

    def test_stage_checkpoint_neutral(self):
        w = fixture()
        m = copy.deepcopy(w["seq132_proposal"]["masses"])
        self.assertTrue(
            stage_event(w, "seq132_proposal", "R01", "contract", {"a": "b"}, "c" * 64)
        )
        self.assertFalse(
            stage_event(w, "seq132_proposal", "R01", "contract", {"a": "b"}, "c" * 64)
        )
        self.assertEqual(m, w["seq132_proposal"]["masses"])
        with self.assertRaises(AssertionError):
            stage_event(w, "seq132_proposal", "R01", "different", {"a": "b"}, "c" * 64)

    def test_mutations(self):
        g = generate(fixture())
        self.assertEqual(set(g), {"M", "S", "G", "T", "F"})
        self.assertEqual(g["T"]["mode"], 13)


if __name__ == "__main__":
    unittest.main()
