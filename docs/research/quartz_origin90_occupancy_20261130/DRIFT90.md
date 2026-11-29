# Origin90 drift watchdog

## Historical identity and original motivation

This check binds Origin90 to the original Git objects, not only to the previous cycle's summary. At the time of this note the branch is `research/quartz-origin90-occupancy-20261130`, HEAD `3ef164cd2056b5899c443f8313d76ef2059c3584`; the Origin89 parent is `3b038d62b2785a3a203a9dbda1fabd716693e46b`. The three blob identities below were read from `REUSE90.json` and checked against `git rev-parse REV:PATH`.

| Original anchor | Exact Git blob | Protected meaning |
|---|---|---|
| `15f3a198:docs/QUARTZ_THEORY.md` | `78de060129578a72afb931ff6feb0e96a6dac8e3` | Statistical-physics construction and economy of search computation |
| `3bcaa435:docs/legacy/mcts_study/tai-omoknuni-prd.md` | `721ce6c9a34e2d0f2436a706de135e70e6bc69ff` | Original Gomoku decision/search problem and implementation motivation |
| `7241ad0c:docs/THESIS.md` | `dbb91db955d6cbc21683d27cf415f0245cf9f02d` | Frozen P1–P4 targets and their distinct falsifiers |

The parent reread all three texts; this writer additionally reread the frozen thesis P1–P4 definitions. The protected objective is expected decision-loss reduction per unit computation. Statistical signatures are predicted consequences. Physical own-NN calls, play quality, and CPU friendliness remain separate observables.

## Preservation and remaining scientific obligations

| Proposition / invariant | Origin90 evidence and interpretation | Current status |
|---|---|---|
| P1: one governing computation-value objective | The signed net label is \(\Delta Y-0.01\Delta N_{\rm own,total}\). The two finite-horizon performance-difference identities specify which occupancy and continuation belong together. The complete GEOM-trajectory decomposition agrees in integers on all 240 collected episodes and 649 own turns. The cumulative evidence and 170 new eligible roots inform executable posterior/rescue code. | **Preserved objective; partial realization.** Price, priors, cells, confidence/sensitivity settings and learned coefficients are explicit controls. A complete zero-tunable or uniquely principle-derived controller has not been established. |
| P2: at least 30% fewer NN evaluations per move at non-inferior quality against exact A1 legacy anchor, with effective-budget fairness | Compact GEOM and native GEOM use identical physical calls on the tested arena. Compact GEOM versus KX5 gives 78.36% fewer own NN calls per move on this panel, but KX5 is a later policy reference. The original `A1_legacy_base/legacy_quartz` identity and effective-budget matrix remain a distinct required experiment. | **Unresolved original P2.** Neither later-reference savings nor CPU savings certify the frozen A1 claim. |
| P3: human-GM signatures emerge; O-statistics are not optimization targets | No signature target was added. Information-geometric quantities have explicit computation-value or robustness equations. FEP-inspired epistemic value is bounded to training-family label ranking; the IIT-inspired comparison concerns predictive dependence. | **Preserved constraint; signature claim unresolved.** These ablations do not establish literal FEP, integrated information, consciousness, or the preregistered P3 double pattern. |
| P4: CPU-friendly engineering | The compact path preserves all 384 paired game trajectories/results and physical calls against native GEOM. Own CPU per game improves by 12.40%, family-bootstrap interval [7.65%,18.76%]. The finite eight-root evaluator-replay allocation measurement finds about 50% fewer Rust allocations. | **Implementation-verified in measured scope.** This is useful engineering progress; it does not substitute for P2. The allocation scope is the recorded Rust replay experiment, not all allocations in the full multiprocess evaluator system. |
| Same-evaluator comparison | NN weights/checkpoints remain frozen and matched between Quartz and baseline MCTS. Rapfi retains its frozen evaluator and B128 opponent. Data-driven MathHarness proposal/mutation weights were updated; this is distinct from neural-network training. | **Preserved.** |
| Failed-candidate reuse | The cumulative weighted proposal mechanism and executable mutations retain recoverable motifs. Their usefulness is judged by the same signed payoff/cost contract. | **Preserved exploration.** Mutation generation itself is not a performance gain. |

Here \(Y\in\{-1,0,1\}\); reported score is \((Y+1)/2\). Signed-payoff utility and score percentage points are not interchangeable.

## Findings closed by constructive corrections

**Continuation/occupancy mismatch.** The previous use of C0/U8 continuation labels could answer a different question from whole-game GEOM/FULL_G behavior. Origin90 derived both performance-difference directions, implemented complete reference-trajectory collection, and checked the integer identity
\[
\sum_tD_t=100(Y_\rho-Y_\pi)-(N_\rho-N_\pi)
\]
with the appropriate target continuation. Common prefix cost, signed future own cost, and zero-contribution proof bypasses are accounted for. The observed equality closes the implementation-level mismatch for the tested episodes. It does not transfer a learned gate's performance to unobserved families.

**Serialization cost mistaken for search benefit.** The compact receipt path removes work while preserving the policy and call ledger. Exact paired parity and measured own-CPU improvement support the engineering claim. It adds no new NN efficiency benefit relative to the native GEOM policy.

**Posterior support confused with empirical success.** The joint outcome posterior, mean uncertainty, Cantelli condition, Gibbs/KL robustness and EVSI primitives now have runnable implementations and explicit scopes. New fitted gates made zero arena rescues, and `MODEL90.json` remains selected GEOM. Their derivation and implementation are preserved without labeling this panel as a learned-gate improvement.

## Positive evidence retained without changing the selection rule

Frozen FULL_G gains 1.5625 score percentage points against GEOM on the new 384-game arena, with 57.71% more own NN calls per game. At the frozen price, its signed net utility difference is +0.02599 per game, interval [0.00497,0.05188]. This is substantive evidence for a narrowly defined comparator and future selective-rescue construction. The interval is marginal within a 14-arm panel; it is not multiplicity-adjusted. The TEST/ARENA result does not retroactively alter the CAL-selected model or authorize post-test promotion.

Rapfi Q64 and ADAPT save respectively 29.81% and 25.03% own NN calls per move relative to Q96 on this panel. Neither satisfies the combined 30%-saving and noninferiority criterion. The negative/mixed rows remain in `RAPFI_AUDIT90.json`; the previous cycle's stronger Q64 cost result is not substituted for this observation.

Evidence pointers: `AUDIT90.json` (arena, split counts and source bindings), `RAPFI_AUDIT90.json`, `MODEL90.json`, `REUSE90.json`. Parent report carries the full run commands, raw archives and preservation receipts.

## Next constructive code direction

Keep compact GEOM as the tested equivalent implementation of the frozen policy. Use the executed full-trajectory decomposition to identify the specific occupied contexts where frozen FULL_G gains net value, then fit a limited rescue rule on fresh family-separated TRAIN/CAL data with the same paired continuation and signed-cost semantics. Keep held-out whole-game evaluation and frozen FULL_G as distinct comparisons. Use EVSI to compare label-acquisition efficiency at a matched acquisition budget; keep entropy and predictive-dependence ablations bounded and individually attributable.

For Rapfi, improve the executable decision from actually available probe evidence before widening the candidate family. Retain the Q64/Q96 comparisons and the original A1 lane as separate scientific contracts. No new strong no-go is admitted. The completed finite review is not reopened by this note; remaining work is concrete code, matched data and the next explicitly authorized research cycle.
