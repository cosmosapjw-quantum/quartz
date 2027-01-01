import copy
import unittest
import harness156 as H


class Harness156Tests(unittest.TestCase):
    def fixture(self):
        h = {
            "candidates": {"A": {"log_priority": 0.0}, "B": {"log_priority": -4.0}},
            "components": {},
            "evidence": {},
        }
        context = {
            k: "1" * 64
            for k in (
                "plan_sha256",
                "binary_sha256",
                "scoring_sha256",
                "panel_sha256",
                "rules_sha256",
            )
        }
        context.update(
            namespace="cost",
            contrast="A/B",
            resource_estimand="fixed_logical_allin_cpu",
        )
        return h, context, {"cell": "2" * 64}, {"sha256": "3" * 64}

    def test_complete_cost_and_zero_guards(self):
        self.assertEqual(H.cost_utility(5, 10), 1.0)
        self.assertEqual(H.cost_utility(20, 10), -1.0)
        with self.assertRaises(AssertionError):
            H.cost_utility(0, 10)

    def test_learning_correlated_metrics_and_zero_baseline(self):
        self.assertEqual(H.learning_utility(2, 4, 0, 0), 0.25)
        self.assertEqual(H.relative_gain(1, 0), -1.0)
        self.assertEqual(H.relative_gain(0, 0), 0.0)

    def test_unknown_strength_cannot_become_positive_credit(self):
        self.assertEqual(H.strength_utility(-0.2, 0.6), 0.0)
        self.assertEqual(H.strength_utility(0.1, 0.7), 0.1)
        self.assertEqual(H.strength_utility(-0.8, -0.1), -0.1)

    def test_macro_preserves_family_and_lane_mass(self):
        rows = [{"family": "f1", "lane": "a", "x": x} for x in (1.0, 1.0)]
        rows += [
            {"family": "f1", "lane": "b", "x": 0.0},
            {"family": "f2", "lane": "c", "x": -1.0},
        ]
        self.assertEqual(H.macro(rows, "x", ("f1", "f2"))[0], -0.25)
        with self.assertRaises(AssertionError):
            H.macro(rows, "x", ("f1", "f2", "missing"))

    def test_duplicate_relabel_and_raw_hash_changes_rejected(self):
        h, c, raw, art = self.fixture()
        H.register(h, "A", c, raw, art, 0.5, {})
        changed = dict(c, contrast="renamed")
        with self.assertRaises(AssertionError):
            H.register(h, "B", changed, {"cell": "4" * 64}, art, 0.5, {})
        self.assertEqual(len(h["evidence"]), 1)

    def test_distinct_namespaces_are_explicit_and_prior_preserved(self):
        h, c, raw, art = self.fixture()
        H.register(h, "A", c, raw, art, 0.5, {})
        H.register(
            h,
            "A",
            dict(c, namespace="learning", resource_estimand="test_loss"),
            raw,
            art,
            -0.25,
            {},
        )
        self.assertEqual(h["candidates"]["A"]["log_priority"], 0.25)
        self.assertEqual(h["candidates"]["B"]["log_priority"], -4.0)
        self.assertAlmostEqual(
            sum(v["proposal_weight"] for v in h["candidates"].values()), 1.0
        )
        self.assertTrue(
            all(v["proposal_weight"] >= 0.1 for v in h["candidates"].values())
        )

    def test_invalid_digest_and_nonfinite_score_rejected(self):
        h, c, raw, art = self.fixture()
        with self.assertRaises(AssertionError):
            H.register(copy.deepcopy(h), "A", c, {"cell": "bad"}, art, 0.1, {})
        with self.assertRaises(AssertionError):
            H.register(copy.deepcopy(h), "A", c, raw, art, float("nan"), {})


if __name__ == "__main__":
    unittest.main()
