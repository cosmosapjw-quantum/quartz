"""Finite unit tests for harness165 (R09 accounting rules). Standard library only.

Adapted from test_harness164.py using Origin165 units and registered direct consumers.
"""

import copy
import math
import random
import unittest

import harness165 as H

SHA_A, SHA_B = "a" * 64, "b" * 64


def base_event(**kw):
    e = dict(
        namespace="decision",
        unit="typed_regret_difference_eb_minus_last",
        semantic_consumer="rule:eb_repaired165",
        candidate_id="N165-R05",
        comparison="repaired16_165 universal eb minus override-corrected engine move, N32",
        estimand="minus typed regret difference",
        resource_contract="equal_logical_iterations_N32",
        workload_contract="23 lanes x 256 test roots, repaired16_165",
        panel=dict(gain=0.00646, lower=0.00336, upper=0.00980),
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
        novelty="N2",
        significance="S2",
        deploy="D1",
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

    def test_abinitio_and_eb_events_share_components_not_identity(self):
        a = base_event()
        b = base_event(
            unit="typed_regret_abinitio_gen3_vs_gen0",
            semantic_consumer="abinitio:regret_gen3_vs_gen0",
            candidate_id="N165-R03",
            comparison="AbInitio w16 Gen3 minus Gen0, N32",
            resource_contract="abinitio_N32_w16",
        )
        ledger, atoms = H.admit([a, b], {"N165-R05", "N165-R03"})
        self.assertEqual(len(ledger), 2)
        self.assertEqual(len(atoms), 2)
        for atom in atoms.values():
            self.assertTrue(atom["shared_component"])
            self.assertEqual(len(atom["event_ids"]), 2)
            self.assertIsNone(atom["independent_replication_count"])

    def test_reuse_complete_and_g5d_audit_units_differ(self):
        a = H.validate_event(
            base_event(
                namespace="cost",
                unit="complete_cpu_saving_reuse_vs_V2",
                semantic_consumer="reuse165:complete_cost",
                candidate_id="N165-R05",
                comparison="V2 over reuse165, N32",
                resource_contract="same_decisions_fixed_N32",
            )
        )
        b = H.validate_event(
            base_event(
                namespace="cost",
                unit="server_lifecycle_g5d_audit",
                semantic_consumer="reuse165:server_g5d",
                candidate_id="N165-R05",
                comparison="4600-query multi-TypeId audit",
                resource_contract="server_lifecycle_4600_queries",
                panel=None,
                diagnostic=True,
                evidence_status="diagnostic",
            )
        )
        self.assertNotEqual(a["event_id"], b["event_id"])

    def test_diagnostic_g5d_server_audit_scores_nothing(self):
        e = H.validate_event(
            base_event(
                namespace="cost",
                unit="server_lifecycle_g5d_audit",
                semantic_consumer="reuse165:server_g5d",
                candidate_id="N165-R05",
                panel=None,
                diagnostic=True,
                evidence_status="diagnostic",
            )
        )
        e["active_state"] = "diagnostic"
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_diagnostic_external_8engine_scores_nothing(self):
        e = H.validate_event(
            base_event(
                namespace="learning",
                unit="hetero_external_8engine_diag",
                semantic_consumer="external:hetero_8engine_segregated165",
                candidate_id="N165-R06",
                panel=None,
                diagnostic=True,
                evidence_status="diagnostic",
            )
        )
        e["active_state"] = "diagnostic"
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_diagnostic_abinitio_i9_scores_nothing(self):
        e = H.validate_event(
            base_event(
                namespace="learning",
                unit="abinitio_selfplay_convergence_diag",
                semantic_consumer="abinitio:selfplay_and_i9_diag",
                candidate_id="N165-R03",
                panel=None,
                diagnostic=True,
                evidence_status="diagnostic",
            )
        )
        e["active_state"] = "diagnostic"
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_diagnostic_roofline_velocity_scores_nothing(self):
        e = H.validate_event(
            base_event(
                namespace="cost",
                unit="abinitio_roofline_velocity_diag",
                semantic_consumer="cost:abinitio_roofline_velocity",
                candidate_id="N165-R04",
                panel=None,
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
                semantic_consumer="selection:holm_20k_stability165",
                candidate_id="N165-R07",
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
                    semantic_consumer="gate:deploy_level165",
                    candidate_id="N165-R08",
                )
            )
        e = H.validate_event(
            base_event(
                namespace="deploy",
                unit="gate_level",
                semantic_consumer="gate:deploy_level165",
                candidate_id="N165-R08",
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
            semantic_consumer="identity:panels_i1_i9_and_c08",
            candidate_id="N165-R07",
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
            H.validate_event(base_event(candidate_id="N165-R06"))

    def test_unregistered_unit_rejected(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(unit="unregistered_origin165_unit"))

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
            semantic_consumer="games:AbInitio_w16_G3_V5eb_vs_V2_frozen32",
            candidate_id="N165-R04",
        )
        e = H.validate_event(
            base_event(panel=dict(gain=0.005, lower=-0.025, upper=0.036), **kw)
        )
        self.assertEqual(H.event_score(e)[0], 0.0)
        e = H.validate_event(
            base_event(panel=dict(gain=0.172, lower=0.134, upper=0.208), **kw)
        )
        self.assertAlmostEqual(H.event_score(e)[0], 0.134)

    def test_one_score_per_contract_is_a_mean(self):
        events = [
            base_event(
                comparison=f"repaired165 eb, {family}",
                panel=dict(gain=g, lower=g - 0.01, upper=g + 0.01),
            )
            for family, g in (("chess", 0.01), ("gomoku", 0.03))
        ]
        ledger, _ = H.admit(events, {"N165-R05"})
        cands = {"N165-R05": dict(lineage=[])}
        H.typed_priorities(cands, dict(candidates={}), ledger)
        slot = cands["N165-R05"]["namespace_priorities"]["decision"][
            "typed_regret_difference_eb_minus_last"
        ]
        self.assertAlmostEqual(
            slot["equal_logical_iterations_N32"]["empirical_score"], 0.02
        )

    def test_judgments_are_metadata(self):
        a = H.judgment_metadata(
            {
                "N165-R05": judged(),
                "N165-R03": judged(deploy="D2", convergence="exploring"),
            }
        )
        self.assertFalse(a["enters_scores"])
        self.assertEqual(a["counts"]["deploy"], {"D1": 1, "D2": 1})
        with self.assertRaises(H.ContractError):
            H.judgment_metadata({"N165-R05": judged(deploy="D5")})
        events = [base_event()]
        ledger, _ = H.admit(events, {"N165-R05"})
        w = []
        for j in (
            judged(),
            judged(
                novelty="N3", significance="S3", deploy="D3", convergence="converged"
            ),
        ):
            cands = {"N165-R05": copy.deepcopy(j)}
            H.typed_priorities(cands, dict(candidates={}), ledger)
            w.append(
                cands["N165-R05"]["namespace_priorities"]["decision"][
                    "typed_regret_difference_eb_minus_last"
                ]
            )
        self.assertEqual(w[0], w[1])


class Registry(unittest.TestCase):
    def test_registry_must_be_stage_prefix(self):
        with self.assertRaises(H.ContractError):
            H.materialize(
                dict(candidates={"N165-R01": judged()}),
                dict(candidates={}),
                dict(entries=[]),
                [],
                "R02",
            )

    def test_event_of_unadmitted_candidate_is_deferred(self):
        ledger, _ = H.admit([base_event()], {"N165-R01"})
        (event,) = ledger.values()
        self.assertEqual((event["active_state"], event["score"]), ("deferred", 0.0))


class ParentPrior(unittest.TestCase):
    def test_kl_bound_respected(self):
        rng = random.Random(165)
        cands = {f"N165-R{i:02d}": judged() for i in range(1, 11)}
        events = [
            base_event(
                candidate_id="N165-R05", panel=dict(gain=0.25, lower=0.20, upper=0.30)
            ),
            base_event(
                unit="typed_regret_abinitio_gen3_vs_gen0",
                semantic_consumer="abinitio:regret_gen3_vs_gen0",
                candidate_id="N165-R03",
                resource_contract="abinitio_N32_w16",
                panel=dict(gain=0.18, lower=0.12, upper=0.24),
            ),
        ]
        ledger, _ = H.admit(events, set(cands))
        _, drift = H.typed_priorities(cands, dict(candidates={}), ledger)
        for d in drift.values():
            self.assertLessEqual(d["kl_current_to_prior"], H.KL_BOUND + 1e-12)
        self.assertTrue(
            all(math.isfinite(d["kl_current_to_prior"]) for d in drift.values())
        )
        _ = rng.random()

    def test_historical_registry_preserves_parent_contexts(self):
        parent_mut = dict(entries=[dict(context_id=f"c{i}") for i in range(1231)])
        parent_mh = dict(
            candidates={f"N164-{s}": dict(stage=s, log_priority=0.1) for s in H.ORDER}
        )
        cur_cands = {f"N165-{s}": judged() for s in H.ORDER}
        mut = H.historical_registry(parent_mut, parent_mh, cur_cands, {})
        self.assertEqual(mut["context_accounting"]["retained165_contexts"], 1251)
        self.assertEqual(len(mut["entries"]), 1251)


if __name__ == "__main__":
    unittest.main()
