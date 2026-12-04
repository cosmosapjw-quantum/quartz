# Independent evidence review of Origin154

## Current review boundary

This review is independent of `analyze154.py`: the reviewer script does not import the research driver, scorer, or harness. It reads their declared contracts, reconstructs panel identities and empirical aggregates from the raw receipts, and evaluates the saved student weights with a separate NumPy float64 forward implementation. No model is trained, no game is played, and no campaign outcome is changed by this review.

The first-window review completed with process exit 0. Its exact result is `EVIDENCE_REVIEW154_WINDOW0.json`, bound to PLAN SHA256 `4fb60f8a5ca5298233ba8d9627fb818c9f6c9470c9a5e7735673eedaf133ab44` and result SHA256 `2df83d28bd8d86359d35dc2b7c7d81401f50941e3def107b03842a5683563fb7`. The second cost window, eventual empirical credit ledger, and completed external games remain outside this first-window verdict. They must be reviewed before this becomes a final campaign review.

## Findings

1. **Implementation-verified, scoped accounting:** all 1,472 cost cells and 736 fixed-logical paired contrasts reconciled. The fixed-logical arms have equal policy, chosen action, and root value. Native wait4 CPU plus the cell's Python CPU equals each reported primary cost. Nested diagnostic timers are not added to that cost. The reported estimand covers each native child's entire lifetime and the client work measured within the cell; it does not automatically include the coordinator interpreter startup, plan verification outside cells, backup, or publication.

2. **Implementation-verified, actual learning:** the 1,150 panel roots satisfy the declared root-key and encoded-feature exclusions against the153 panel and across154 splits. The 3,312 teacher/reference records contain 1,104 fresh128-logical references and 4,416 additional charged teacher warmup queries. All184 saved students have48 actual recorded backward/optimizer steps, changed weights, common initialization within each lane/seed, and matched teacher/model/plan identities. Total student optimizer updates are8,832. This review verifies the source path from recorded updates to actual changed model bytes; it does not independently reproduce the entire optimization trajectory.

3. **Numerically checked, independently reconstructed metrics:** every saved student was evaluated on both calibration and test reference roots using the independent float64 implementation. Maximum absolute discrepancies were8.083e-7 for CE+MSE,5.306e-7 for CE,9.872e-8 for MSE, and5.556e-7 for hinge excess. No raw-class argmax proxy-regret discrepancy occurred. These checks support the reported finite-sample metrics and model serialization/inference correspondence.

4. **Material scope limitation: the empirical alias floor is unexercised.** None of the1,104 reference roots has multiple typed legal actions sharing one policy class. Thus the actual154 training panel tests the action-gap hinge in its collision-free special case. It does not empirically demonstrate recovery of a positive typed-alias floor. The alias theorem and finite counterexample/unit-check work remain mathematical/implementation evidence. Later game states can have different legal-action structures; this count concerns the actual training/calibration/test reference panel.

5. **The selected training objectives have a trade-off.** Equal-family held-out base CE+MSE improvements are +0.0290257628 for M/F, +0.0154130881 for G/F, and -0.0306501508 for D/G. D/G lowers hinge excess and the raw-class proxy regret, while worsening the frozen base-loss objective. These are distinct metrics. The reference is finite MCTS with explicit root-value fill for unvisited actions and has no established uniform true-score error bound. Neither a lower proxy nor a lower hinge establishes a true-Q or playing-strength improvement.

6. **Implementation-verified, censored outcomes:** all368 native game receipts reconciled:291 completed and77 censored. No censored game was counted as a draw. The two G/F chess model pairs are byte-identical; their four games are retained as alias null controls and excluded from strength eligibility. Every contrast's equal-family completion interval contains zero. These are identification intervals for unresolved completions, not confidence intervals. The sample does not establish strength superiority or the original thesis's preregistered noninferiority objective.

7. **CPU stopping has real fallback cases.** The first cost window contains905 root-minimum stops among5,152 queries. These execute the required root evaluation but complete zero simulations. This is declared behavior under small thresholds, not a violated budget or proof of useful extra search. An observed maximum quantum is not a universal future cost bound, and the measured native threshold excludes separately charged client/tail work.

8. **No extra strength credit is warranted by accounting success.** Per-stage artifacts are zero-credit evidence. The planned MathHarness update keeps cost, learning, and strength separate; the selected12 increments retain shared-baseline dependence and semantic identity. Z/F and G/M remain diagnostics rather than additional overlapping increments. The route-to-candidate mapping is explicit bookkeeping for composite implemented routes, not causal identification of individual components. Final ledger replay is pending actual credit application.

## External adapter source review

The source review found the CPU stop precedence, root-inclusive physical counter, logical limit, quantum-overrun diagnostics, paid gate receipt, and copied historical153 model/fit/teacher/init/plan identities consistent with the root contract. The close-stage gate removes outcomes unless native and required opponent exits are confirmed zero. Pons and in-process OpenSpiel have explicitly different process contracts.

A validation gap was reported before external SPEC/PLAN freeze: `validate_outcome` checked scored status, WDL range and clean exits but did not independently require a terminal final state and the signed outcome source, or the opposing resignation side. The inherited game-generation logic contains the correct operations; no erroneous observed game result was identified. The external owner accepted the requested validation-only fix with focused cases. Actual fixed-source and completed-game verification is pending and will be recorded in the final review.

## Reviewer repair provenance

The first independent audit attempt stopped because its own full-dictionary comparison of a chosen action omitted legitimate `display` and `wire` fields in the native descriptor. The corrected check compares the required typed pair `(move_id, policy_idx)`. The failed reviewer source and diagnosis are retained in `evidence_review_history/`; no scientific input was modified. The successful first-window reviewer script SHA256 is `44d5cb40519c7f3f480a016e25342a55c0ffb3f633f9bcf5b21e4a6111831533`.

## Pending final gates

The final review must reconcile the second serial cost window and pooled estimator, replay all actual MathHarness score and normalization updates, verify the external outcome-validator repair, and inspect the completed external raw-game summary. The original thesis's ≥30% neural-evaluation reduction plus noninferior game quality, universal hard all-in CPU caps, true-Q accuracy, and an actual CTM/CMM/SNN implementation are not promoted by this review.
