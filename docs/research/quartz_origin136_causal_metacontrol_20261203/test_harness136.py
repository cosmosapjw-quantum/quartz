import copy, unittest, sys
from checkpoint136 import ROOT

sys.path.insert(0, str(ROOT / "scripts/research"))
from quartz_mutation_harness_v6 import credit


class Harness(unittest.TestCase):
    def setUp(self):
        self.w = {
            "bank": {"old": 16384},
            "seq136_proposal": {
                "masses": dict.fromkeys(
                    (
                        "F00",
                        "F10",
                        "F01",
                        "F11",
                        "R10",
                        "R01",
                        "L10",
                        "L01",
                        "M",
                        "K",
                        "AK",
                        "B",
                    ),
                    1.0,
                ),
                "credited": {},
                "events": [],
            },
        }
        self.reg = {"model": "locked", "epoch": 136}

    def causal(self, y=0.1):
        return dict(
            family="f",
            candidate="L10",
            control="F00",
            states=[
                dict(
                    state="s",
                    buy=dict(y=y, paid=1, logical=8),
                    skip=dict(y=0.0, paid=0, logical=0),
                )
            ],
        )

    def test_signed_and_no_recredit(self):
        r = self.causal()
        self.assertTrue(credit(self.w, "causal_holdout", self.reg, [r], "0" * 64))
        self.assertGreater(self.w["seq136_proposal"]["masses"]["L10"], 1)
        x = copy.deepcopy(self.w)
        self.assertFalse(credit(self.w, "causal_holdout", self.reg, [r], "1" * 64))
        self.assertEqual(self.w, x)

    def test_conflict(self):
        credit(self.w, "causal_holdout", self.reg, [self.causal()], "0" * 64)
        with self.assertRaises(AssertionError):
            credit(self.w, "causal_holdout", self.reg, [self.causal(-0.1)], "1" * 64)

    def test_caps(self):
        r = self.causal()
        r["states"][0]["buy"]["logical"] = 17
        with self.assertRaises(AssertionError):
            credit(self.w, "causal_holdout", self.reg, [r], "0" * 64)

    def test_technical_identity_and_bank(self):
        b = dict(moves=2, physical=8, visits=7, cpu_ms=10.0, wall_ms=15.0)
        r = dict(family="f", candidate="K", control="B", a=dict(b, cpu_ms=9.0), b=b)
        self.assertTrue(credit(self.w, "technical", self.reg, [r], "0" * 64))
        self.assertEqual(self.w["bank"], {"old": 16384})
        r["a"]["physical"] = 9
        with self.assertRaises(AssertionError):
            credit(self.w, "technical", self.reg, [r], "1" * 64)


if __name__ == "__main__":
    unittest.main()
