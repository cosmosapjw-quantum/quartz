import copy, unittest, sys
from checkpoint134 import ROOT

sys.path.insert(0, str(ROOT / "scripts/research"))
from quartz_mutation_harness_v4 import record_cost


class Harness(unittest.TestCase):
    def setUp(self):
        self.w = {
            "bank": {"retained": 16384},
            "seq134_proposal": {
                "masses": dict.fromkeys(("B", "W", "H", "WH"), 1.0),
                "credited": {},
                "events": [],
            },
        }
        b = dict(
            moves=2,
            physical=10,
            visits=10,
            extra_queries=2,
            logical133=4,
            cpu_ms=10.0,
            wall_ms=20.0,
        )
        self.t = {
            "family": {
                "B": b,
                "W": dict(b, cpu_ms=8.0, wall_ms=16.0),
                "H": dict(b, cpu_ms=12.0, wall_ms=24.0),
                "WH": dict(b),
            }
        }
        self.r = {"game": "free7", "budget": [16, 32, 64], "model": "locked"}

    def test_sign_and_preserve(self):
        assert record_cost(self.w, self.r, self.t, "0" * 64)
        m = self.w["seq134_proposal"]["masses"]
        assert (
            m["W"] > 1 > m["H"]
            and m["WH"] == m["B"] == 1
            and self.w["bank"] == {"retained": 16384}
        )

    def test_replay_no_credit(self):
        assert record_cost(self.w, self.r, self.t, "0" * 64)
        x = copy.deepcopy(self.w)
        self.t["family"]["W"]["cpu_ms"] = 1.0
        assert not record_cost(self.w, self.r, self.t, "1" * 64) and self.w == x

    def test_mismatch_rejected(self):
        self.t["family"]["W"]["physical"] = 9
        with self.assertRaises(AssertionError):
            record_cost(self.w, self.r, self.t, "0" * 64)

    def test_two_families_distinct(self):
        self.t["second"] = copy.deepcopy(self.t["family"])
        assert record_cost(self.w, self.r, self.t, "0" * 64)
        assert len(self.w["seq134_proposal"]["credited"]) == 6


if __name__ == "__main__":
    unittest.main()
