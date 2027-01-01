"""Finite unit tests for harness163 (R09 accounting rules). Standard library only.

Adapted from test_harness162.py using Origin163 units and registered direct consumers.
Added at package-support time after the C10 close; C10 materialization is unchanged.
"""

import copy
import math
import random
import unittest

import harness163 as H

SHA_A, SHA_B = "a" * 64, "b" * 64


def base_event(**kw):
    e = dict(
        namespace="decision",
        unit="typed_regret_difference_rule_minus_last",
        semantic_consumer="rule:hybrid_repaired",
        candidate_id="N163-R05",
        comparison="repaired23 hybrid minus override-corrected engine move, N32",
        estimand="minus typed regret difference",
        resource_contract="equal_logical_iterations_N32",
        workload_contract="23 lanes x 256 test roots, repaired23",
        panel=dict(gain=0.0079, lower=0.0046, upper=0.0112),
        raw_components=[
            dict(path="x", sha256=SHA_A, role="r"),
            dict(path="y", sha256=SHA_B, role="s"),
        ],
        diagnostic=False,
        evidence_status="finite_empirical_panel",
        correlation_group="repair_eval",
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

    def test_rule_and_top1_events_share_components_not_identity(self):
        a = base_event()
        b = base_event(
            unit="q_minus_prior_at_top1_repaired",
            semantic_consumer="rule:q_vs_prior_top1_repaired",
            comparison="repaired23 q minus prior at n* <= 1, N32",
        )
        ledger, atoms = H.admit([a, b], {"N163-R05"})
        self.assertEqual(len(ledger), 2)
        self.assertEqual(len(atoms), 2)
        for atom in atoms.values():
            self.assertTrue(atom["shared_component"])
            self.assertEqual(len(atom["event_ids"]), 2)
            self.assertIsNone(atom["independent_replication_count"])

    def test_reuse_complete_and_entry_units_differ(self):
        kw = dict(
            namespace="cost",
            semantic_consumer="reuse:complete_cost",
            candidate_id="N163-R03",
            comparison="V2 over reuse, N32",
            resource_contract="same_decisions_fixed_N32",
        )
        a = H.validate_event(base_event(unit="complete_cpu_saving_reuse_vs_V2", **kw))
        b = H.validate_event(base_event(unit="entry_cpu_ratio_reuse_vs_V2", **kw))
        self.assertNotEqual(a["event_id"], b["event_id"])

    def test_diagnostic_entry_ratio_scores_nothing(self):
        e = H.validate_event(
            base_event(
                namespace="cost",
                unit="entry_cpu_ratio_reuse_vs_V2",
                semantic_consumer="reuse:entry_segment",
                candidate_id="N163-R03",
                panel=dict(gain=3.0, lower=2.9, upper=4.0),
                diagnostic=True,
                evidence_status="diagnostic",
            )
        )
        e["active_state"] = "diagnostic"
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_diagnostic_selection_stability_scores_nothing(self):
        e = H.validate_event(
            base_event(
                namespace="selection",
                unit="bootstrap_seed_width_flip_rate",
                semantic_consumer="selection:holm_20k_stability",
                candidate_id="N163-R06",
                panel=None,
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
                    candidate_id="N163-R08",
                )
            )
        e = H.validate_event(
            base_event(
                namespace="deploy",
                unit="gate_level",
                semantic_consumer="gate:deploy_level",
                candidate_id="N163-R08",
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
            candidate_id="N163-R04",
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
            H.validate_event(base_event(candidate_id="N163-R06"))

    def test_unregistered_unit_rejected(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(unit="unregistered_origin163_unit"))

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
            semantic_consumer="games:V4_rep_vs_V2_frozen32_23",
            candidate_id="N163-R08",
        )
        e = H.validate_event(
            base_event(panel=dict(gain=0.05, lower=-0.01, upper=0.1), **kw)
        )
        self.assertEqual(H.event_score(e)[0], 0.0)
        e = H.validate_event(
            base_event(panel=dict(gain=0.05, lower=0.022, upper=0.073), **kw)
        )
        self.assertAlmostEqual(H.event_score(e)[0], 0.022)

    def test_one_score_per_contract_is_a_mean(self):
        events = [
            base_event(
                comparison=f"repaired hybrid, {family}",
                panel=dict(gain=g, lower=g - 0.01, upper=g + 0.01),
            )
            for family, g in (("chess", 0.01), ("gomoku", 0.03))
        ]
        ledger, _ = H.admit(events, {"N163-R05"})
        cands = {"N163-R05": dict(lineage=[])}
        H.typed_priorities(cands, dict(candidates={}), ledger)
        slot = cands["N163-R05"]["namespace_priorities"]["decision"][
            "typed_regret_difference_rule_minus_last"
        ]
        self.assertAlmostEqual(
            slot["equal_logical_iterations_N32"]["empirical_score"], 0.02
        )

    def test_judgments_are_metadata(self):
        a = H.judgment_metadata(
            {
                "N163-R05": judged(),
                "N163-R03": judged(deploy="D3", convergence="converging"),
            }
        )
        self.assertFalse(a["enters_scores"])
        self.assertEqual(a["counts"]["deploy"], {"D0": 1, "D3": 1})
        with self.assertRaises(H.ContractError):
            H.judgment_metadata({"N163-R05": judged(deploy="D5")})
        events = [base_event()]
        ledger, _ = H.admit(events, {"N163-R05"})
        w = []
        for j in (
            judged(),
            judged(
                novelty="N3", significance="S3", deploy="D3", convergence="converged"
            ),
        ):
            cands = {"N163-R05": copy.deepcopy(j)}
            H.typed_priorities(cands, dict(candidates={}), ledger)
            w.append(
                cands["N163-R05"]["namespace_priorities"]["decision"][
                    "typed_regret_difference_rule_minus_last"
                ]
            )
        self.assertEqual(w[0], w[1])


class Registry(unittest.TestCase):
    def test_registry_must_be_stage_prefix(self):
        with self.assertRaises(H.ContractError):
            H.materialize(
                dict(candidates={"N163-R01": judged()}),
                dict(candidates={}),
                dict(entries=[]),
                [],
                "R02",
            )

    def test_event_of_unadmitted_candidate_is_deferred(self):
        ledger, _ = H.admit([base_event()], {"N163-R01"})
        (event,) = ledger.values()
        self.assertEqual((event["active_state"], event["score"]), ("deferred", 0.0))


class ParentPrior(unittest.TestCase):
    def test_per_contract_and_flat_parent_slots(self):
        parent = dict(
            candidates={
                "N162-A": dict(
                    namespace_priorities=dict(
                        decision=dict(
                            u=dict(c1=dict(log_priority=0.2), c2=dict(log_priority=0.4))
                        )
                    )
                ),
                "N162-B": dict(
                    namespace_priorities=dict(decision=dict(u=dict(log_priority=-0.2)))
                ),
                "N162-C": dict(namespace_priorities=dict(size=dict(u={}))),
            }
        )
        p = H.compatible_prior(
            dict(lineage=["N162-A", "N162-B", "N162-C"]), parent, "decision", "u"
        )
        self.assertAlmostEqual(p["log_prior"], H.PRIOR_FACTOR * (0.3 - 0.2) / 2)
        self.assertEqual(
            [x["candidate_id"] for x in p["compatible_parents"]], ["N162-A", "N162-B"]
        )
        q = H.compatible_prior(dict(lineage=["N162-C"]), parent, "size", "u")
        self.assertEqual(q["log_prior"], 0.0)
        self.assertEqual(q["fallback"], "no_compatible_parent_namespace_zero")


class DriftBound(unittest.TestCase):
    def test_kl_bound_random_rosters(self):
        rng = random.Random(1635)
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
