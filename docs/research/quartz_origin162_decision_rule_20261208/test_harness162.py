"""Finite unit tests for harness162 (R09 accounting rules). Standard library only.

Adapted from test_harness161.py; the base event is an Origin162 rule event (C06: hybrid rule minus the engine's own
move on frozen networks). New tests: rule events read from one search share raw components but not an identity;
the lazy-bucket complete-cost and entry units are distinct and a diagnostic entry ratio scores nothing; the
identity-mismatch count is diagnostic only; an unregistered unit is rejected; the candidate registry must be the
admitted stage prefix; an event of a candidate outside the registry is deferred. Added at package time after the
C10 close; the C10 materialization is unchanged."""

import copy
import math
import random
import unittest

import harness162 as H

SHA_A, SHA_B = "a" * 64, "b" * 64


def base_event(**kw):
    e = dict(
        namespace="decision",
        unit="typed_regret_difference_rule_minus_last",
        semantic_consumer="rule:hybrid_frozen",
        candidate_id="N162-R02",
        comparison="hybrid minus engine move, N32",
        estimand="minus typed regret difference",
        resource_contract="equal_logical_iterations_N32",
        workload_contract="23 lanes x 256 test roots, frozen hidden-32",
        panel=dict(gain=0.002, lower=-0.003, upper=0.007),
        raw_components=[
            dict(path="x", sha256=SHA_A, role="r"),
            dict(path="y", sha256=SHA_B, role="s"),
        ],
        diagnostic=False,
        evidence_status="finite_empirical_panel",
        correlation_group="rules",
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

    def test_rule_events_share_components_not_identity(self):
        a = base_event()
        b = base_event(
            semantic_consumer="rule:prior_frozen",
            comparison="prior minus engine move, N32",
        )
        ledger, atoms = H.admit([a, b], {"N162-R02"})
        self.assertEqual(len(ledger), 2)
        self.assertEqual(len(atoms), 2)
        for atom in atoms.values():
            self.assertTrue(atom["shared_component"])
            self.assertEqual(len(atom["event_ids"]), 2)
            self.assertIsNone(atom["independent_replication_count"])

    def test_lazy_complete_and_entry_units_differ(self):
        kw = dict(
            namespace="cost",
            semantic_consumer="lazy:complete_cost",
            candidate_id="N162-R03",
            comparison="V2 over lazy, N32",
            resource_contract="fixed_N32_same_decisions",
        )
        a = H.validate_event(base_event(unit="complete_cpu_saving_lazy_vs_V2", **kw))
        b = H.validate_event(base_event(unit="entry_cpu_ratio_lazy_vs_V2", **kw))
        self.assertNotEqual(a["event_id"], b["event_id"])

    def test_diagnostic_entry_ratio_scores_nothing(self):
        e = H.validate_event(
            base_event(
                namespace="cost",
                unit="entry_cpu_ratio_lazy_vs_V2",
                semantic_consumer="lazy:entry_segment",
                candidate_id="N162-R03",
                panel=dict(gain=3.0, lower=2.9, upper=4.0),
                diagnostic=True,
                evidence_status="diagnostic",
            )
        )
        e["active_state"] = "diagnostic"
        self.assertEqual(H.event_score(e)[0], 0.0)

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
                    candidate_id="N162-R08",
                )
            )
        e = H.validate_event(
            base_event(
                namespace="deploy",
                unit="gate_level",
                semantic_consumer="gate:deploy_level",
                candidate_id="N162-R08",
                panel=None,
                diagnostic=True,
                evidence_status="diagnostic",
            )
        )
        e["active_state"] = "diagnostic"
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_identity_mismatch_count_is_diagnostic(self):
        kw = dict(
            unit="identity_mismatches",
            semantic_consumer="identity:panels_and_E4",
            candidate_id="N162-R04",
            panel=None,
            evidence_status="exact_property",
        )
        e = H.validate_event(base_event(diagnostic=True, **kw))
        e["active_state"] = "diagnostic"
        self.assertEqual(H.event_score(e)[0], 0.0)
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(diagnostic=False, **kw))

    def test_wrong_consumer_rejected(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(candidate_id="N162-R06"))

    def test_unregistered_unit_rejected(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(
                base_event(unit="typed_regret_difference_rule_minus_native")
            )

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
            semantic_consumer="games:V3_vs_V2_frozen32",
            candidate_id="N162-R08",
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
                comparison=f"hybrid minus engine move, {family}",
                panel=dict(gain=g, lower=g - 0.01, upper=g + 0.01),
            )
            for family, g in (("chess", 0.01), ("gomoku", 0.03))
        ]
        ledger, _ = H.admit(events, {"N162-R02"})
        cands = {"N162-R02": dict(lineage=[])}
        H.typed_priorities(cands, dict(candidates={}), ledger)
        slot = cands["N162-R02"]["namespace_priorities"]["decision"][
            "typed_regret_difference_rule_minus_last"
        ]
        self.assertAlmostEqual(
            slot["equal_logical_iterations_N32"]["empirical_score"], 0.02
        )

    def test_judgments_are_metadata(self):
        a = H.judgment_metadata(
            {
                "N162-R02": judged(),
                "N162-R03": judged(deploy="D2", convergence="converging"),
            }
        )
        self.assertFalse(a["enters_scores"])
        self.assertEqual(a["counts"]["deploy"], {"D0": 1, "D2": 1})
        with self.assertRaises(H.ContractError):
            H.judgment_metadata({"N162-R02": judged(deploy="D5")})
        events = [base_event()]
        ledger, _ = H.admit(events, {"N162-R02"})
        w = []
        for j in (
            judged(),
            judged(
                novelty="N3", significance="S3", deploy="D3", convergence="converged"
            ),
        ):
            cands = {"N162-R02": copy.deepcopy(j)}
            H.typed_priorities(cands, dict(candidates={}), ledger)
            w.append(
                cands["N162-R02"]["namespace_priorities"]["decision"][
                    "typed_regret_difference_rule_minus_last"
                ]
            )
        self.assertEqual(w[0], w[1])


class Registry(unittest.TestCase):
    def test_registry_must_be_stage_prefix(self):
        with self.assertRaises(H.ContractError):
            H.materialize(
                dict(candidates={"N162-R01": judged()}),
                dict(candidates={}),
                dict(entries=[]),
                [],
                "R02",
            )

    def test_event_of_unadmitted_candidate_is_deferred(self):
        ledger, _ = H.admit([base_event()], {"N162-R01"})
        (event,) = ledger.values()
        self.assertEqual((event["active_state"], event["score"]), ("deferred", 0.0))


class ParentPrior(unittest.TestCase):
    def test_per_contract_and_flat_parent_slots(self):
        parent = dict(
            candidates={
                "N161-A": dict(
                    namespace_priorities=dict(
                        decision=dict(
                            u=dict(c1=dict(log_priority=0.2), c2=dict(log_priority=0.4))
                        )
                    )
                ),
                "N161-B": dict(
                    namespace_priorities=dict(decision=dict(u=dict(log_priority=-0.2)))
                ),
                "N161-C": dict(namespace_priorities=dict(size=dict(u={}))),
            }
        )
        p = H.compatible_prior(
            dict(lineage=["N161-A", "N161-B", "N161-C"]), parent, "decision", "u"
        )
        self.assertAlmostEqual(p["log_prior"], H.PRIOR_FACTOR * (0.3 - 0.2) / 2)
        self.assertEqual(
            [x["candidate_id"] for x in p["compatible_parents"]], ["N161-A", "N161-B"]
        )
        q = H.compatible_prior(dict(lineage=["N161-C"]), parent, "size", "u")
        self.assertEqual(q["log_prior"], 0.0)
        self.assertEqual(q["fallback"], "no_compatible_parent_namespace_zero")


class DriftBound(unittest.TestCase):
    def test_kl_bound_random_rosters(self):
        rng = random.Random(1625)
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
