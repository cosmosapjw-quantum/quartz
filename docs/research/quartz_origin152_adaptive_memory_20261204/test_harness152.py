import unittest, tempfile, copy, json, math
from pathlib import Path
import harness152 as h


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.oldpath, self.oldd = h.PATH, h.D
        h.D = Path(self.tmp.name)
        h.PATH = h.D / "h.json"
        self.art = h.D / "raw.json"
        self.art.write_text('{"raw":"fixture"}\n')
        self.base = {
            "candidates": {},
            "evidence_ledger": {},
            "stage_history": [],
            "prior151": {"preserved": "exact prior fixture"},
            "contracts": {},
        }
        h.write(h.PATH, copy.deepcopy(self.base))

    def tearDown(self):
        h.PATH, h.D = self.oldpath, self.oldd
        self.tmp.cleanup()

    def add(self, n="a", stage="Ctest"):
        return h.update(stage, {"id": n}, "scope", self.art)

    def test_admission_is_not_strength_and_prior_survives(self):
        x = self.add()
        self.assertEqual(x["prior151"], self.base["prior151"])
        self.assertFalse(
            next(iter(x["evidence_ledger"].values()))["performance_credit"]
        )

    def test_duplicate_raw_evidence_rejected_across_artifact_revision(self):
        self.add()
        ctx = {"experiment": "toy", "model_sha": "one", "metric": "score"}
        h.credit("C08", "a", ctx, ["game1"], self.art, 0.2, {"score": 0.2})
        before = h.sha(h.PATH)
        self.art.write_text('{"raw":"same game repackaged"}\n')
        with self.assertRaisesRegex(ValueError, "already credited"):
            h.credit("C10", "a", ctx, ["game1"], self.art, 0.2, {"score": 0.2})
        self.assertEqual(before, h.sha(h.PATH))

    def test_duplicate_component_in_one_packet_rejected(self):
        self.add()
        with self.assertRaisesRegex(ValueError, "duplicate raw"):
            h.credit("C08", "a", {"context": 1}, ["x", "x"], self.art, 1, {})

    def test_changed_authenticated_context_is_separate(self):
        self.add()
        h.credit(
            "C08", "a", {"model_sha": "one"}, ["actual_raw_one"], self.art, 0.1, {}
        )
        h.credit(
            "C08", "a", {"model_sha": "two"}, ["actual_raw_two"], self.art, -0.1, {}
        )
        self.assertEqual(len(h.read(h.PATH)["empirical_components"]), 2)

    def test_floor_and_finite_rejection(self):
        for i in range(5):
            h.update(
                "C" + str(i), {"id": str(i)}, "scope", self.art, score=100 * (-1) ** i
            )
        x = h.read(h.PATH)
        self.assertAlmostEqual(
            sum(v["proposal_weight"] for v in x["candidates"].values()), 1
        )
        self.assertTrue(
            all(v["proposal_weight"] >= 0.2 / 5 for v in x["candidates"].values())
        )
        before = h.sha(h.PATH)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            h.credit("C08", "0", {"x": 1}, ["new"], self.art, float("nan"), {})
        self.assertEqual(before, h.sha(h.PATH))

    def test_stage_cannot_be_applied_twice(self):
        self.add()
        before = h.sha(h.PATH)
        with self.assertRaisesRegex(ValueError, "already updated"):
            self.add()
        self.assertEqual(before, h.sha(h.PATH))


if __name__ == "__main__":
    unittest.main()
