"""Semantic controls for the prospective policy-to-native deployment bridge."""

import unittest
import copy
import numpy as np
import head_deploy158 as d


class DeploymentControls(unittest.TestCase):
    def test_cast_preserves_exact_rounded_weight_and_bias_layout(self):
        w = np.array(
            [[1 + 2**-24 + 2**-52, -1 / 3, 7 / 13], [2**-149, -(2**-150), 0]],
            dtype="<f8",
        )
        result = d.project_policy(w, (2, 3))
        self.assertEqual(result.dtype.str, "<f4")
        self.assertEqual(result.tobytes(), w.astype("<f4").tobytes())
        self.assertEqual(result[0, 0], np.nextafter(np.float32(1), np.float32(2)))
        self.assertEqual(result[:, -1].tobytes(), w[:, -1].astype("<f4").tobytes())

    def test_invalid_source_representation_is_rejected(self):
        for value, shape in [
            (np.ones((2, 3), dtype="<f4"), (2, 3)),
            (np.ones((2, 3), dtype="<f8"), (3, 2)),
            (np.array([[np.nan]], dtype="<f8"), (1, 1)),
            (np.array([[np.inf]], dtype="<f8"), (1, 1)),
            (np.array([[1e300]], dtype="<f8"), (1, 1)),
        ]:
            with self.subTest(shape=shape, dtype=value.dtype):
                with self.assertRaises(ValueError):
                    d.project_policy(value, shape)

    def test_typed_alias_does_not_collapse_distinct_native_actions(self):
        proxy = dict(
            qstar=0.8,
            typed=[
                dict(move_id=101, policy_idx=3, qhat=0.8, imputed=False),
                dict(move_id=102, policy_idx=3, qhat=-0.4, imputed=True),
            ],
        )
        self.assertEqual(
            d.typed_choice(proxy, dict(move_id=101, policy_idx=3)), (0.0, False)
        )
        regret, imputed = d.typed_choice(proxy, dict(move_id=102, policy_idx=3))
        self.assertAlmostEqual(regret, 1.2)
        self.assertTrue(imputed)
        with self.assertRaises(ValueError):
            d.typed_choice(proxy, dict(move_id=101, policy_idx=4))
        proxy["typed"].append(proxy["typed"][0])
        with self.assertRaises(ValueError):
            d.typed_choice(proxy, dict(move_id=101, policy_idx=3))

    def test_nonfinite_or_inconsistent_reference_rejected(self):
        for q in (float("nan"), -0.1):
            proxy = dict(
                qstar=q, typed=[dict(move_id=0, policy_idx=0, qhat=0.0, imputed=False)]
            )
            with self.assertRaises(ValueError):
                d.typed_choice(proxy, dict(move_id=0, policy_idx=0))

    def test_equal_family_hierarchy_and_null_coverage(self):
        rows = []
        # FamilyA has two lanes and many roots; neither inflates its family weight.
        for lane, gain in [("a0", 0.0), ("a1", 2.0)]:
            for seed in (1, 2, 3):
                for _ in range(8):
                    rows.append(dict(family="A", lane=lane, seed=seed, gain=gain))
        rows.append(dict(family="B", lane="b0", seed=1, gain=3.0))
        result = d.aggregate(rows)
        self.assertEqual(result["families"], dict(A=1.0, B=3.0))
        self.assertEqual(result["value"], 2.0)
        self.assertFalse(result["eligible_six_family"])
        self.assertIsNone(d.aggregate([])["value"])
        self.assertEqual(d.aggregate([])["family_coverage"], 0)

    def test_seed_means_not_root_count_control_the_lane_mean(self):
        rows = [dict(family="A", lane="a", seed=1, gain=0.0) for _ in range(8)]
        rows.append(dict(family="A", lane="a", seed=2, gain=2.0))
        self.assertEqual(d.aggregate(rows)["value"], 1.0)

    def test_valid_other_deployment_cannot_replace_observed_consumer(self):
        row = dict(
            lane="chess",
            family="chess",
            seed=1585101,
            mode="fixed",
            arm="uniform4",
            model=dict(path="/models/chess/u4.bin", sha256="a" * 64, bytes=128),
        )
        source = dict(row, window=0)
        d.bind_deployment(row, source)
        # Each replacement could be a valid separately generated deployment.
        for key, replacement in [
            ("lane", "chess960"),
            ("seed", 1585103),
            ("mode", "cpu"),
            ("arm", "cv_adaptive1"),
            ("window", 1),
            ("model", dict(path="/models/chess/cv.bin", sha256="b" * 64, bytes=128)),
        ]:
            changed = copy.deepcopy(source)
            changed[key] = replacement
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    d.bind_deployment(row, changed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
