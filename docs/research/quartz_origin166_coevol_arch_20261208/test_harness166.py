"""Finite unit tests for harness166 (25 tests, standard library only)."""

import copy
import math
import unittest

import harness166 as H

SHA_A, SHA_B = "a" * 64, "b" * 64


def base_event(**kw):
    e = dict(
        namespace="learning",
        unit="observer_pinball_reduction_vs_stat",
        semantic_consumer="observer:exp_b_pinball_vs_stat",
        candidate_id="N166-C04",
        comparison="Plastic-CTM vs StatObserver held-out pinball",
        estimand="relative pinball loss reduction",
        resource_contract="exp_b_heldout_7fam",
        workload_contract="176 held-out test sequences",
        panel=dict(gain=0.143, lower=0.113, upper=0.173),
        raw_components=[
            dict(path="x", sha256=SHA_A, role="r"),
            dict(path="y", sha256=SHA_B, role="s"),
        ],
        diagnostic=False,
        evidence_status="finite_empirical_panel",
        correlation_group="exp_b",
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


class EventIdentity166(unittest.TestCase):
    def test_01_order_and_duplicates_preserve_identity(self):
        a = H.validate_event(base_event())
        b = base_event()
        b["raw_components"] = list(reversed(b["raw_components"])) + [
            copy.deepcopy(b["raw_components"][0])
        ]
        self.assertEqual(a["event_id"], H.validate_event(b)["event_id"])

    def test_02_resource_contract_changes_identity(self):
        a = H.validate_event(base_event())
        b = H.validate_event(base_event(resource_contract="exp_b_7fold_lofgo"))
        self.assertNotEqual(a["event_id"], b["event_id"])

    def test_03_shared_components_tracked_without_independent_replication(self):
        a = base_event()
        b = base_event(
            unit="observer_lofgo_nll_gain_vs_stat",
            semantic_consumer="observer:exp_b_lofgo_7fam_transfer",
            resource_contract="exp_b_7fold_lofgo",
        )
        ledger, atoms = H.admit([a, b], {"N166-C04"})
        self.assertEqual(len(ledger), 2)
        self.assertEqual(len(atoms), 2)
        for atom in atoms.values():
            self.assertTrue(atom["shared_component"])
            self.assertIsNone(atom["independent_replication_count"])

    def test_04_diagnostic_suffix_unit_cannot_be_empirical(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(
                base_event(
                    unit="external_engines_segregated166_diag",
                    semantic_consumer="external:exp_f_segregated_diag166",
                    candidate_id="N166-C09",
                    diagnostic=False,
                )
            )

    def test_05_external_diagnostic_scores_zero(self):
        e = H.validate_event(
            base_event(
                unit="external_engines_segregated166_diag",
                semantic_consumer="external:exp_f_segregated_diag166",
                candidate_id="N166-C09",
                panel=None,
                diagnostic=True,
                evidence_status="diagnostic",
            )
        )
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_06_hardware_vram_diag_scores_zero(self):
        e = H.validate_event(
            base_event(
                namespace="cost",
                unit="hardware_vram_and_contention_diag",
                semantic_consumer="hardware:rtx3070_preflight_and_vram",
                candidate_id="N166-C01",
                panel=None,
                diagnostic=True,
                evidence_status="diagnostic",
            )
        )
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_07_rust_parity_diag_scores_zero(self):
        e = H.validate_event(
            base_event(
                namespace="cost",
                unit="observer_rust_latency_and_parity_diag",
                semantic_consumer="observer:exp_b_rust_parity_and_latency",
                candidate_id="N166-C04",
                panel=None,
                diagnostic=True,
                evidence_status="implementation_verified",
            )
        )
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_08_gpu_equivariance_diag_scores_zero(self):
        e = H.validate_event(
            base_event(
                unit="gpu_equivariance_and_legality_diag",
                semantic_consumer="gpu:exp_c_equivariance_7fam",
                candidate_id="N166-C05",
                panel=None,
                diagnostic=True,
                evidence_status="exact_property",
            )
        )
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_09_counterfactual_diag_scores_zero(self):
        e = H.validate_event(
            base_event(
                unit="counterfactual_neg_gain_diag",
                semantic_consumer="counterfactual:exp_a_three_tier_voc",
                candidate_id="N166-C03",
                panel=None,
                diagnostic=True,
                evidence_status="diagnostic",
            )
        )
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_10_verification_matrix_diag_scores_zero(self):
        e = H.validate_event(
            base_event(
                namespace="decision",
                unit="verification_matrix_17_diag",
                semantic_consumer="verification:c08_matrix_and_876_tests",
                candidate_id="N166-C08",
                panel=None,
                diagnostic=True,
                evidence_status="implementation_verified",
            )
        )
        self.assertEqual(H.event_score(e)[0], 0.0)

    def test_11_size_must_be_diagnostic(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(namespace="size", unit="byte_ratio_vs_width32"))

    def test_12_deploy_level_must_be_diagnostic(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(
                base_event(
                    namespace="deploy",
                    unit="gate_level",
                    semantic_consumer="deploy:origin166_gate_status",
                    candidate_id="N166-C10",
                )
            )

    def test_13_identity_mismatches_exact_property_must_be_diagnostic(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(
                base_event(
                    namespace="decision",
                    unit="identity_mismatches",
                    semantic_consumer="identity:othello_v5eb_and_c08_rebuild",
                    candidate_id="N166-C02",
                    diagnostic=False,
                    evidence_status="exact_property",
                )
            )

    def test_14_wrong_direct_consumer_rejected(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(candidate_id="N166-C05"))

    def test_15_unregistered_unit_rejected(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(unit="unregistered_origin166_unit"))

    def test_16_interval_must_contain_point(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(base_event(panel=dict(gain=0.2, lower=-0.05, upper=0.05)))

    def test_17_nonfinite_rejected(self):
        with self.assertRaises(H.ContractError):
            H.validate_event(
                base_event(panel=dict(gain=float("nan"), lower=0.0, upper=0.1))
            )


class ScoringAndPrior166(unittest.TestCase):
    def test_18_score_clip(self):
        e = H.validate_event(base_event(panel=dict(gain=0.9, lower=0.8, upper=1.0)))
        self.assertEqual(H.event_score(e)[0], H.SCORE_LIMIT)

    def test_19_strength_needs_interval_off_zero(self):
        kw = dict(
            namespace="strength",
            unit="controller_macro_score_delta",
            semantic_consumer="controller:exp_d_event_driven_vs_nonmyopic",
            candidate_id="N166-C06",
        )
        e0 = H.validate_event(
            base_event(panel=dict(gain=0.02, lower=-0.03, upper=0.07), **kw)
        )
        self.assertEqual(H.event_score(e0)[0], 0.0)
        e1 = H.validate_event(
            base_event(panel=dict(gain=0.119, lower=0.028, upper=0.210), **kw)
        )
        self.assertAlmostEqual(H.event_score(e1)[0], 0.028)
        e2 = H.validate_event(
            base_event(panel=dict(gain=-0.267, lower=-0.37, upper=-0.16), **kw)
        )
        self.assertAlmostEqual(H.event_score(e2)[0], -0.16)

    def test_20_one_score_per_contract_is_mean(self):
        events = [
            base_event(comparison="c1", panel=dict(gain=0.10, lower=0.05, upper=0.15)),
            base_event(comparison="c2", panel=dict(gain=0.20, lower=0.15, upper=0.25)),
        ]
        ledger, _ = H.admit(events, {"N166-C04"})
        cands = {"N166-C04": judged()}
        H.typed_priorities(cands, dict(candidates={}), ledger)
        slot = cands["N166-C04"]["namespace_priorities"]["learning"][
            "observer_pinball_reduction_vs_stat"
        ]
        self.assertAlmostEqual(slot["exp_b_heldout_7fam"]["empirical_score"], 0.15)

    def test_21_judgments_never_enter_scores(self):
        events = [base_event()]
        ledger, _ = H.admit(events, {"N166-C04"})
        w = []
        for j in (
            judged(novelty="N0", deploy="D0"),
            judged(
                novelty="N3", significance="S3", deploy="D3", convergence="converged"
            ),
        ):
            cands = {"N166-C04": copy.deepcopy(j)}
            H.typed_priorities(cands, dict(candidates={}), ledger)
            w.append(
                cands["N166-C04"]["namespace_priorities"]["learning"][
                    "observer_pinball_reduction_vs_stat"
                ]
            )
        self.assertEqual(w[0], w[1])

    def test_22_registry_must_be_stage_prefix(self):
        with self.assertRaises(H.ContractError):
            H.materialize(
                dict(candidates={"N166-R01": judged()}),
                dict(candidates={}),
                dict(entries=[]),
                [],
                "R02",
            )

    def test_23_unadmitted_candidate_event_deferred(self):
        ledger, _ = H.admit([base_event()], {"N166-R01"})
        (event,) = ledger.values()
        self.assertEqual((event["active_state"], event["score"]), ("deferred", 0.0))

    def test_24_kl_bound_respected(self):
        cands = {f"N166-{s}": judged() for s in H.ORDER}
        events = [
            base_event(
                candidate_id="N166-C04", panel=dict(gain=0.25, lower=0.20, upper=0.30)
            ),
            base_event(
                namespace="strength",
                unit="selfplay_eqwall_score_delta",
                semantic_consumer="selfplay:exp_f_eqwall_qcn_vs_resnet",
                candidate_id="N166-C09",
                resource_contract="exp_f_equal_wall_clock",
                panel=dict(gain=-0.26, lower=-0.35, upper=-0.18),
            ),
        ]
        ledger, _ = H.admit(events, set(cands))
        _, drift = H.typed_priorities(cands, dict(candidates={}), ledger)
        for d in drift.values():
            self.assertLessEqual(d["kl_current_to_prior"], H.KL_BOUND + 1e-12)
            self.assertTrue(math.isfinite(d["kl_current_to_prior"]))

    def test_25_historical_registry_1251_to_1271_and_p2_unpromoted(self):
        parent_mut = dict(entries=[dict(context_id=f"c{i}") for i in range(1251)])
        parent_mh = dict(
            candidates={f"N165-{s}": dict(stage=s, log_priority=0.1) for s in H.ORDER}
        )
        cur_cands = {f"N166-{s}": judged() for s in H.ORDER}
        _, mut, summary = H.materialize(
            dict(candidates=cur_cands), parent_mh, parent_mut, [], "C10"
        )
        self.assertEqual(mut["context_accounting"]["retained166_contexts"], 1271)
        self.assertEqual(len(mut["entries"]), 1271)
        self.assertFalse(summary["original_P2_promoted"])
        self.assertFalse(summary["judgments_enter_scores"])


if __name__ == "__main__":
    unittest.main()
