"""Finite unit tests for harness159 (R09 accounting rules). Standard library only."""

import copy
import math
import random
import unittest

import harness159 as H

SHA_A, SHA_B = "a" * 64, "b" * 64


def base_event(**kw):
    e = dict(
        namespace="decision",
        unit="typed_regret_difference_vs_width32_student",
        semantic_consumer="student159:width",
        candidate_id="N159-R01",
        comparison="w8_F minus w32_F",
        estimand="typed regret",
        resource_contract="equal_logical_iterations_N32",
        workload_contract="23 lanes",
        panel=dict(gain=0.002, lower=-0.003, upper=0.007),
        raw_components=[
            dict(path="x", sha256=SHA_A, role="r"),
            dict(path="y", sha256=SHA_B, role="s"),
        ],
        diagnostic=False,
        evidence_status="finite_empirical_panel",
        correlation_group="width_family",
    )
    e.update(kw)
    return e


class EventIdentity(unittest.TestCase):
    def test_order_and_duplicates_do_not_change_identity(self):
        a = H.validate_event(base_event())
        b = base_event()
        b["raw_components"] = list(reversed(b["raw_components"])) + [
            copy.deepcopy(b["raw_components"][0])
        ]
        self.assertEqual(a["event_id"], H.validate_event(b)["event_id"])

    def test_resource_contract_changes_identity(self):
        a = H.validate_event(base_event())
        b = H.validate_event(
            base_event(resource_contract="equal_logical_iterations_N128")
        )
        self.assertNotEqual(a["event_id"], b["event_id"])

    def test_size_must_be_diagnostic(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(namespace="size", unit="byte_ratio_vs_width32"))

    def test_wrong_consumer_rejected(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(candidate_id="N159-R02"))

    def test_interval_must_contain_point(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(panel=dict(gain=0.1, lower=-0.01, upper=0.01)))


class Scoring(unittest.TestCase):
    def test_clip(self):
        e = H.validate_event(base_event(panel=dict(gain=0.9, lower=0.8, upper=1.0)))
        e["active_state"] = "admitted"
        self.assertEqual(H.event_score(e)[0], H.SCORE_LIMIT)

    def test_strength_needs_interval_off_zero(self):
        e = H.validate_event(
            base_event(
                namespace="strength",
                unit="expected_score_difference",
                panel=dict(gain=0.05, lower=-0.01, upper=0.1),
            )
        )
        self.assertEqual(H.event_score(e)[0], 0.0)
        e = H.validate_event(
            base_event(
                namespace="strength",
                unit="expected_score_difference",
                panel=dict(gain=0.05, lower=0.01, upper=0.1),
            )
        )
        self.assertAlmostEqual(H.event_score(e)[0], 0.01)

    def test_one_score_per_contract_is_a_mean(self):
        events = [
            base_event(
                comparison=f"w{w}_F minus w32_F",
                panel=dict(gain=g, lower=g - 0.01, upper=g + 0.01),
            )
            for w, g in ((2, 0.01), (4, 0.03))
        ]
        ledger, _ = H.admit(events, {"N159-R01"})
        cands = {"N159-R01": dict(lineage=[])}
        parent = dict(candidates={})
        H.typed_priorities(cands, parent, ledger)
        slot = cands["N159-R01"]["namespace_priorities"]["decision"][
            "typed_regret_difference_vs_width32_student"
        ]
        self.assertAlmostEqual(
            slot["equal_logical_iterations_N32"]["empirical_score"], 0.02
        )


class DriftBound(unittest.TestCase):
    def test_kl_bound_random_rosters(self):
        rng = random.Random(1595)
        worst = -1.0
        for _ in range(5000):
            n = rng.randint(2, 30)
            prior = {i: rng.uniform(-0.5, 0.5) for i in range(n)}
            inc = {i: rng.uniform(-H.SCORE_LIMIT, H.SCORE_LIMIT) for i in range(n)}
            q0 = H.scheduling_distribution(prior)
            q1 = H.scheduling_distribution({i: prior[i] + inc[i] for i in range(n)})
            kl = math.fsum(q1[i] * math.log(q1[i] / q0[i]) for i in range(n))
            worst = max(worst, kl - H.KL_BOUND)
        self.assertLessEqual(worst, 1e-12)


if __name__ == "__main__":
    unittest.main()
