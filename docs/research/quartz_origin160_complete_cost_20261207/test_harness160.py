"""Finite unit tests for harness160 (R09 accounting rules). Standard library only.

Adapted from test_harness159.py; the base event is an Origin160 equal-CPU decision event, and two
tests cover the new units (complete-iteration cost is distinct from the Origin159 kernel unit;
exact clock counts are diagnostic-only)."""

import copy
import math
import random
import unittest

import harness160 as H

SHA_A, SHA_B = "a" * 64, "b" * 64


def base_event(**kw):
    e = dict(
        namespace="decision",
        unit="typed_regret_difference_V_on_minus_off",
        semantic_consumer="packageV:equal_cpu_decisions",
        candidate_id="N160-R01",
        comparison="V_on minus V_off, w32, N32",
        estimand="minus typed regret difference",
        resource_contract="equal_search_cpu",
        workload_contract="23 lanes x 128 test roots",
        panel=dict(gain=0.002, lower=-0.003, upper=0.007),
        raw_components=[
            dict(path="x", sha256=SHA_A, role="r"),
            dict(path="y", sha256=SHA_B, role="s"),
        ],
        diagnostic=False,
        evidence_status="finite_empirical_panel",
        correlation_group="package_V",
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
        b = H.validate_event(base_event(resource_contract="equal_search_cpu_N128"))
        self.assertNotEqual(a["event_id"], b["event_id"])

    def test_complete_cost_unit_differs_from_kernel_unit(self):
        kw = dict(
            namespace="cost",
            semantic_consumer="packageV:complete_cost",
            candidate_id="N160-R02",
            resource_contract="same_decisions_fixed_N128",
        )
        a = H.validate_event(base_event(unit="complete_iteration_cpu_saving", **kw))
        b = H.validate_event(base_event(unit="relative_iteration_cpu_saving", **kw))
        self.assertNotEqual(a["event_id"], b["event_id"])

    def test_size_must_be_diagnostic(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(namespace="size", unit="byte_ratio_vs_width32"))

    def test_clock_count_is_diagnostic_without_credit(self):
        e = H.validate_event(
            base_event(
                namespace="cost",
                unit="clock_reads_per_search",
                semantic_consumer="deadline:clock_reads",
                candidate_id="N160-R03",
                panel=None,
                diagnostic=True,
                evidence_status="exact_property",
            )
        )
        e["active_state"] = "diagnostic"
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_wrong_consumer_rejected(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(candidate_id="N160-R02"))

    def test_interval_must_contain_point(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(panel=dict(gain=0.1, lower=-0.01, upper=0.01)))


class Scoring(unittest.TestCase):
    def test_clip(self):
        e = H.validate_event(base_event(panel=dict(gain=0.9, lower=0.8, upper=1.0)))
        e["active_state"] = "admitted"
        self.assertEqual(H.event_score(e)[0], H.SCORE_LIMIT)

    def test_strength_needs_interval_off_zero(self):
        kw = dict(
            namespace="strength",
            unit="score_rate",
            semantic_consumer="games:V_on_vs_V_off",
        )
        e = H.validate_event(
            base_event(panel=dict(gain=0.05, lower=-0.01, upper=0.1), **kw)
        )
        self.assertEqual(H.event_score(e)[0], 0.0)
        e = H.validate_event(
            base_event(panel=dict(gain=0.05, lower=0.01, upper=0.1), **kw)
        )
        self.assertAlmostEqual(H.event_score(e)[0], 0.01)

    def test_one_score_per_contract_is_a_mean(self):
        events = [
            base_event(
                comparison=f"V_on minus V_off, w{w}",
                panel=dict(gain=g, lower=g - 0.01, upper=g + 0.01),
            )
            for w, g in ((2, 0.01), (32, 0.03))
        ]
        ledger, _ = H.admit(events, {"N160-R01"})
        cands = {"N160-R01": dict(lineage=[])}
        parent = dict(candidates={})
        H.typed_priorities(cands, parent, ledger)
        slot = cands["N160-R01"]["namespace_priorities"]["decision"][
            "typed_regret_difference_V_on_minus_off"
        ]
        self.assertAlmostEqual(slot["equal_search_cpu"]["empirical_score"], 0.02)


class ParentPrior(unittest.TestCase):
    def test_per_contract_and_flat_parent_slots(self):
        parent = dict(
            candidates={
                "N159-A": dict(
                    namespace_priorities=dict(
                        decision=dict(
                            u=dict(c1=dict(log_priority=0.2), c2=dict(log_priority=0.4))
                        )
                    )
                ),
                "N159-B": dict(
                    namespace_priorities=dict(decision=dict(u=dict(log_priority=-0.2)))
                ),
                "N159-C": dict(namespace_priorities=dict(size=dict(u={}))),
            }
        )
        p = H.compatible_prior(
            dict(lineage=["N159-A", "N159-B", "N159-C"]), parent, "decision", "u"
        )
        self.assertAlmostEqual(p["log_prior"], H.PRIOR_FACTOR * (0.3 - 0.2) / 2)
        self.assertEqual(
            [x["candidate_id"] for x in p["compatible_parents"]], ["N159-A", "N159-B"]
        )
        q = H.compatible_prior(dict(lineage=["N159-C"]), parent, "size", "u")
        self.assertEqual(q["log_prior"], 0.0)
        self.assertEqual(q["fallback"], "no_compatible_parent_namespace_zero")


class DriftBound(unittest.TestCase):
    def test_kl_bound_random_rosters(self):
        rng = random.Random(1605)
        worst = -1.0
        for _ in range(5000):
            n = rng.randint(2, 40)
            prior = {i: rng.uniform(-0.5, 0.5) for i in range(n)}
            inc = {i: rng.uniform(-H.SCORE_LIMIT, H.SCORE_LIMIT) for i in range(n)}
            q0 = H.scheduling_distribution(prior)
            q1 = H.scheduling_distribution({i: prior[i] + inc[i] for i in range(n)})
            kl = math.fsum(q1[i] * math.log(q1[i] / q0[i]) for i in range(n))
            worst = max(worst, kl - H.KL_BOUND)
        self.assertLessEqual(worst, 1e-12)


if __name__ == "__main__":
    unittest.main()
