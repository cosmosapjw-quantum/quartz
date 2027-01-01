import sys, unittest, copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/research"))
from quartz_mutation_harness_v3 import *


def fixture():
    return {
        "seq132_proposal": {"masses": {"M": 100.0, "S": 100.0, "G": 90.0}},
        "seq133_proposal": {
            "masses": {
                "M": 100.0,
                "S": 100.0,
                "G": 90.0,
                "P": 100.0,
                "Z": 100.0,
                "C": 90.0,
                "W": 90.0,
                "L": 94.5,
            }
        },
    }


REG = dict(
    model_sha="1" * 64,
    game="gomoku7",
    nn_cap=33,
    proof_cap=16,
    rules="k4_free",
    policy_epoch=133,
)


def row(f="a", q=1):
    return dict(
        candidate="P",
        baseline="M",
        family=f,
        score=0.5,
        candidate_moves=1,
        baseline_moves=1,
        candidate_nn=8,
        baseline_nn=8,
        candidate_cpu=3,
        baseline_cpu=4,
        candidate_proof=q,
        baseline_proof=0,
    )


class Test(unittest.TestCase):
    def test_debit(self):
        self.assertEqual(proof_delta(1, 0, 16), -1 / 16)
        self.assertEqual(proof_delta(16, 0, 16), -1)
        self.assertGreater(proof_delta(1, 0, 16), proof_delta(16, 0, 16))
        a, b = fixture(), fixture()
        record(a, "arena", REG, "a" * 64, [row(q=1)])
        record(b, "arena", REG, "b" * 64, [row(q=16)])
        self.assertGreater(
            a["seq133_proposal"]["masses"]["P"], b["seq133_proposal"]["masses"]["P"]
        )

    def test_family_identity(self):
        w = fixture()
        self.assertTrue(record(w, "arena", REG, "a" * 64, [row()]))
        p = copy.deepcopy(w["seq133_proposal"]["masses"])
        r = row()
        r["candidate_cpu"] = 40
        self.assertFalse(record(w, "arena", REG, "b" * 64, [r]))
        self.assertEqual(p, w["seq133_proposal"]["masses"])
        with self.assertRaises(AssertionError):
            record(w, "arena", REG, "c" * 64, [row(q=2)])
        self.assertTrue(record(w, "timing", REG, "d" * 64, diagnostic={"n": 2}))
        self.assertEqual(p, w["seq133_proposal"]["masses"])
        with self.assertRaises(AssertionError):
            record(w, "dev", REG, "e" * 64, [row("b")])

    def test_repair_priority(self):
        w = fixture()
        arena = {"P__M": {"physical_ratio": 1.0}}
        shadow = {
            "seed_hits": 10,
            "cost_model": {"skill": True},
            "totals": {
                "C": {"planner_ns": 30, "probe_ns": 4, "paid": 10, "regret_gain": 2},
                "W": {"planner_ns": 25, "probe_ns": 8, "paid": 6, "regret_gain": 2},
                "L": {"planner_ns": 40, "probe_ns": 5, "paid": 8, "regret_gain": 1},
            },
        }
        z = next_mutations(w, arena, shadow, {})
        self.assertEqual(z[0]["name"], "W134")
        self.assertGreater(
            next(x["priority"] for x in z if x["name"] == "H134"),
            next(x["priority"] for x in z if x["name"] == "L134"),
        )
        self.assertEqual(
            w["seq133_proposal"]["masses"], fixture()["seq133_proposal"]["masses"]
        )

    def test_lineage(self):
        self.assertEqual(generate(fixture())["L"]["mode"], 19)


if __name__ == "__main__":
    unittest.main()
