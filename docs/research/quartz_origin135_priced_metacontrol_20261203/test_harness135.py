import sys, unittest, copy
from checkpoint135 import ROOT

sys.path.insert(0, str(ROOT / "scripts/research"))
from quartz_mutation_harness_v5 import credit


class Harness(unittest.TestCase):
    def setUp(self):
        self.w = {
            "bank": {"original": 16384},
            "seq135_proposal": {
                "masses": dict.fromkeys(
                    ("B", "A", "D", "AD", "V", "AV", "E", "N"), 1.0
                ),
                "credited": {},
                "events": [],
            },
        }
        self.b = dict(
            moves=2,
            physical=12,
            visits=10,
            extra_queries=4,
            logical133=8,
            cpu_ms=20.0,
            wall_ms=30.0,
        )
        self.r = {"model": "frozen", "cap": 32}

    def row(self, a="A", b="B", x=None, y=None, score=None):
        r = dict(family="f1", candidate=a, control=b, a=x or self.b, b=y or self.b)
        if score is not None:
            r["score"] = score
        return r

    def test_cost_sign_and_dedup(self):
        r = self.row(x=dict(self.b, cpu_ms=10.0, wall_ms=15.0))
        self.assertTrue(credit(self.w, "technical", self.r, [r], "0" * 64))
        self.assertGreater(self.w["seq135_proposal"]["masses"]["A"], 1)
        old = copy.deepcopy(self.w)
        r["a"]["cpu_ms"] = 9.0
        self.assertFalse(credit(self.w, "technical", self.r, [r], "1" * 64))
        self.assertEqual(self.w, old)

    def test_policy_score_and_alias(self):
        r = self.row("V", x=dict(self.b, extra_queries=1, logical133=4), score=0.5)
        self.assertTrue(credit(self.w, "policy", self.r, [r], "0" * 64))
        self.assertGreater(self.w["seq135_proposal"]["masses"]["V"], 1)
        with self.assertRaises(AssertionError):
            credit(self.w, "policy", self.r, [self.row("AV", score=0.5)], "1" * 64)
        self.assertEqual(self.w["bank"], {"original": 16384})

    def test_technical_semantic_mismatch(self):
        with self.assertRaises(AssertionError):
            credit(
                self.w,
                "technical",
                self.r,
                [self.row(x=dict(self.b, physical=11))],
                "0" * 64,
            )

    def test_conflicting_duplicate(self):
        r = self.row("N", score=0.5)
        credit(self.w, "policy", self.r, [r], "0" * 64)
        r["score"] = 1.0
        with self.assertRaises(AssertionError):
            credit(self.w, "policy", self.r, [r], "1" * 64)


if __name__ == "__main__":
    unittest.main()
