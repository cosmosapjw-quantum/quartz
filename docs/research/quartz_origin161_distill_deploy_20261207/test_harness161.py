"""Finite unit tests for harness161 (R09 accounting rules, C10). Standard library only.

Adapted from test_harness160.py; the base event is an Origin161 student-decision event (C07). New tests: the
deploy namespace is diagnostic only; stage judgments are validated and never change a weight; the budget-tail
unit is distinct from the inherited overshoot q99 unit."""

import copy
import math
import random
import unittest

import harness161 as H

SHA_A, SHA_B = "a" * 64, "b" * 64


def base_event(**kw):
    e = dict(
        namespace="decision",
        unit="typed_regret_difference_vs_L_same_width",
        semantic_consumer="learning:stake_weight",
        candidate_id="N161-R05",
        comparison="LW minus L, widths 2-8, N32",
        estimand="minus typed regret difference",
        resource_contract="equal_logical_iterations_N32",
        workload_contract="23 lanes x 256 test roots x 3 seeds",
        panel=dict(gain=0.002, lower=-0.003, upper=0.007),
        raw_components=[
            dict(path="x", sha256=SHA_A, role="r"),
            dict(path="y", sha256=SHA_B, role="s"),
        ],
        diagnostic=False,
        evidence_status="finite_empirical_panel",
        correlation_group="students",
    )
    e.update(kw)
    return e


def judged(**kw):
    j = dict(
        novelty="N1",
        significance="S2",
        deploy="D0",
        convergence="narrowing",
        rationale="r",
    )
    j.update(kw)
    return dict(lineage=[], judgment=j)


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

    def test_budget_tail_unit_differs_from_inherited_q99_unit(self):
        kw = dict(
            namespace="regime",
            semantic_consumer="deadline:robust_budget_tail",
            candidate_id="N161-R02",
            resource_contract="origin160_C08_budgets",
        )
        a = H.validate_event(
            base_event(unit="overshoot_share_reduction_over_1_5", **kw)
        )
        b = H.validate_event(base_event(unit="overshoot_ratio_q99", **kw))
        self.assertNotEqual(a["event_id"], b["event_id"])

    def test_size_must_be_diagnostic(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(namespace="size", unit="byte_ratio_vs_width32"))

    def test_deploy_level_must_be_diagnostic(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(
                base_event(
                    namespace="deploy",
                    unit="gate_level",
                    semantic_consumer="gate:deploy_level",
                    candidate_id="N161-R08",
                )
            )
        e = H.validate_event(
            base_event(
                namespace="deploy",
                unit="gate_level",
                semantic_consumer="gate:deploy_level",
                candidate_id="N161-R08",
                panel=None,
                diagnostic=True,
                evidence_status="diagnostic",
            )
        )
        e["active_state"] = "diagnostic"
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_clock_count_is_diagnostic_without_credit(self):
        e = H.validate_event(
            base_event(
                namespace="cost",
                unit="clock_reads_per_search",
                semantic_consumer="deadline:clock_reads",
                candidate_id="N161-R02",
                panel=None,
                diagnostic=True,
                evidence_status="exact_property",
            )
        )
        e["active_state"] = "diagnostic"
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_wrong_consumer_rejected(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(candidate_id="N161-R06"))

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
            semantic_consumer="games:V2_vs_V_frozen32",
            candidate_id="N161-R08",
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
                comparison=f"LW minus L, w{w}",
                panel=dict(gain=g, lower=g - 0.01, upper=g + 0.01),
            )
            for w, g in ((2, 0.01), (8, 0.03))
        ]
        ledger, _ = H.admit(events, {"N161-R05"})
        cands = {"N161-R05": dict(lineage=[])}
        H.typed_priorities(cands, dict(candidates={}), ledger)
        slot = cands["N161-R05"]["namespace_priorities"]["decision"][
            "typed_regret_difference_vs_L_same_width"
        ]
        self.assertAlmostEqual(
            slot["equal_logical_iterations_N32"]["empirical_score"], 0.02
        )

    def test_judgments_are_metadata(self):
        a = H.judgment_metadata(
            {
                "N161-R05": judged(),
                "N161-R06": judged(deploy="D2", convergence="converging"),
            }
        )
        self.assertFalse(a["enters_scores"])
        self.assertEqual(a["counts"]["deploy"], {"D0": 1, "D2": 1})
        with self.assertRaises(H.ContractError):
            H.judgment_metadata({"N161-R05": judged(deploy="D5")})
        events = [base_event()]
        ledger, _ = H.admit(events, {"N161-R05"})
        w = []
        for j in (
            judged(),
            judged(
                novelty="N3", significance="S3", deploy="D3", convergence="converged"
            ),
        ):
            cands = {"N161-R05": copy.deepcopy(j)}
            H.typed_priorities(cands, dict(candidates={}), ledger)
            w.append(
                cands["N161-R05"]["namespace_priorities"]["decision"][
                    "typed_regret_difference_vs_L_same_width"
                ]
            )
        self.assertEqual(w[0], w[1])


class ParentPrior(unittest.TestCase):
    def test_per_contract_and_flat_parent_slots(self):
        parent = dict(
            candidates={
                "N160-A": dict(
                    namespace_priorities=dict(
                        decision=dict(
                            u=dict(c1=dict(log_priority=0.2), c2=dict(log_priority=0.4))
                        )
                    )
                ),
                "N160-B": dict(
                    namespace_priorities=dict(decision=dict(u=dict(log_priority=-0.2)))
                ),
                "N160-C": dict(namespace_priorities=dict(size=dict(u={}))),
            }
        )
        p = H.compatible_prior(
            dict(lineage=["N160-A", "N160-B", "N160-C"]), parent, "decision", "u"
        )
        self.assertAlmostEqual(p["log_prior"], H.PRIOR_FACTOR * (0.3 - 0.2) / 2)
        self.assertEqual(
            [x["candidate_id"] for x in p["compatible_parents"]], ["N160-A", "N160-B"]
        )
        q = H.compatible_prior(dict(lineage=["N160-C"]), parent, "size", "u")
        self.assertEqual(q["log_prior"], 0.0)
        self.assertEqual(q["fallback"], "no_compatible_parent_namespace_zero")


class DriftBound(unittest.TestCase):
    def test_kl_bound_random_rosters(self):
        rng = random.Random(1615)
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
