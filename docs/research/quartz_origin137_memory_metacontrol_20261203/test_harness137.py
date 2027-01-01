import copy, unittest, sys
from checkpoint137 import ROOT

sys.path.insert(0, str(ROOT / "scripts/research"))
from quartz_mutation_harness_v7 import credit


class Harness(unittest.TestCase):
    def setUp(self):
        self.w = {
            "bank": {"old": 16384},
            "seq137_proposal": {
                "masses": dict.fromkeys(
                    (
                        "N",
                        "L10",
                        "M0300",
                        "T",
                        "U",
                        "Learned",
                        "Resident",
                        "Q",
                        "AQ",
                        "K",
                        "AK",
                        "D",
                        "B",
                    ),
                    1.0,
                ),
                "events": [],
                "credited": {},
            },
        }
        self.reg = {"model": "locked", "epoch": 137}

    def root(self, y=0.1):
        return dict(
            family="f",
            candidate="T",
            control="N",
            states=[
                dict(
                    state="s",
                    a=dict(y=y, paid=1, logical=8),
                    b=dict(y=0.0, paid=0, logical=0),
                )
            ],
        )

    def test_signed_dedup(self):
        r = self.root()
        self.assertTrue(credit(self.w, "root_holdout", self.reg, [r], "0" * 64))
        self.assertGreater(self.w["seq137_proposal"]["masses"]["T"], 1)
        x = copy.deepcopy(self.w)
        self.assertFalse(credit(self.w, "root_holdout", self.reg, [r], "1" * 64))
        self.assertEqual(self.w, x)

    def test_conflict_and_cap(self):
        credit(self.w, "root_holdout", self.reg, [self.root()], "0" * 64)
        with self.assertRaises(AssertionError):
            credit(self.w, "root_holdout", self.reg, [self.root(-0.1)], "1" * 64)
        r = self.root()
        r["family"] = "new"
        r["states"][0]["a"]["logical"] = 17
        with self.assertRaises(AssertionError):
            credit(self.w, "root_holdout", self.reg, [r], "0" * 64)

    def test_memory_distinct(self):
        r = self.root()
        r["candidate"] = "Resident"
        r["control"] = "M0300"
        self.assertTrue(credit(self.w, "memory_holdout", self.reg, [r], "0" * 64))
        self.assertGreater(self.w["seq137_proposal"]["masses"]["Resident"], 1)
        self.assertEqual(self.w["bank"], {"old": 16384})

    def test_technical_mismatch(self):
        b = dict(moves=2, physical=8, visits=7, cpu_ms=10.0, wall_ms=15.0)
        r = dict(family="f", candidate="Q", control="B", a=dict(b, cpu_ms=8.0), b=b)
        self.assertTrue(credit(self.w, "technical", self.reg, [r], "0" * 64))
        r["a"]["physical"] = 9
        r["family"] = "new"
        with self.assertRaises(AssertionError):
            credit(self.w, "technical", self.reg, [r], "0" * 64)


if __name__ == "__main__":
    unittest.main()
