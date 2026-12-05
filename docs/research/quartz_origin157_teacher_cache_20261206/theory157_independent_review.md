# Origin157 independent theory review

Date: 2026-12-06 Asia/Seoul. Reviewer: repo_audit agent, separate from the theory and literature authors. Review basis: actual attached/source files, independent derivations below, exact finite examples and a separate NumPy control script. No native search, neural training, game or empirical allocation event is claimed by this review.

## Decision

**Accept J1–J10 as conditional derived results in their stated domains.** The final reviewed memo has SHA256 `ad0037d7454028b5994c791e33c440defe085eb5bebdb893f1a4da7cab6b7cca`. Four narrow scope clarifications and the actual feature-width/mass clarification were applied by the author before this decision. No open mathematical correctness issue remains within the stated scopes. Implementation and performance obligations remain attached to their respective consumers; this review does not promote them.

The frozen-head theory is the strongest immediate bridge: exact cached head work accounting → finite-sentinel curvature → bounded target-induced update error → a serialized candidate descent margin. It provides a useful controlled shadow experiment alongside the required full-network empirical comparison.

## Independent checks of the ten propositions

| ID | Independent reasoning / source check | Conclusion |
|---|---|---|
| J1 | Read original `fit156._correction`. It evaluates one baseline full forward, at most one extra hidden forward for the affine path, and at most one serialized candidate full forward. `_roundtrip_candidate` serializes/loads without another model forward. Thus the branch indicators and removed hidden/value counts are correct. Reverse differentiation restricted to the policy parameters does not traverse hidden parameters when they are disjoint. | Derived for matched branch/snapshot; runtime bytes and complete fit cost still require execution. |
| J2 | Write masked logits as `y=M Theta h+(I-M)s`. CE is `m logsumexp(y)-p·y`. Its Hessian is `m M(diag(pi)-pi pi^T)M` in logit coordinates. The covariance has spectral norm at most1/2. The sample Gram bound follows from `sum m||Dh||²=||D H_m^T||_F²`. | Valid with finite sentinel, nonunit mass and fixed mask; no full-network/hinge claim. |
| J3 | At matching masses the softmax part cancels between target losses, leaving a constant target-gradient shift. Integrating the symmetric gradient-map Jacobian gives the claimed contraction/Lipschitz factor. Triangle inequality and induction give the product-sum recurrence. For normalized targets, positive/negative difference masses both equal TV, so l2²≤2TV²; binary log-sum reduction gives KL≥2TV². | Valid with nonnegative step sizes, fixed features/masks/batches and identical initialization/schedule. The direct-policy margin is valid; MCTS needs a separate search margin. |
| J4 | Apply the descent lemma to the total saved displacement `s=alpha d+e`. Bound its linear part by `-alpha gamma a+||g||r` and its norm by `alpha||d||+r`. | Valid for alpha≥0, r≥0 and a valid smoothness bound. Exact-real f and finite saved-model guard remain separate. |
| J5 | `B(w)=sum w_j B_j`; its squared norm is the PSD Gram quadratic. The opposite-error example cancels exactly. | Correct fixed-snapshot convex program. Generation costs must count every queried teacher; train/calibration-only coefficient fitting is necessary. |
| J6 | All Bellman continuation values are nonnegative. Monotonicity in r,a,V proves endpoint containment by backward induction, even with negative one-step rewards. Rectangular adversarial uncertainty permits the lower endpoint at every step. | Correct conditional robust dynamic program. Empirical min/max alone does not supply future interval coverage. |
| J7 | Each channel provides a decreasing sequence of marginal error reductions. For fixed total K, the largest K elements admit consistent prefix tie-breaking. Their sum dominates every feasible prefix allocation. | Correct minimum-record result for equal, independent per-channel record costs. Zero-tolerance finite infeasibility is now explicit. |
| J8 | Read `select.rs`: edge effective denominator is committed count+virtual reservations; parent numerator uses `n_total+vl_sum` over the same visible edges. Split exploration difference into numerator increase and denominator decrease. Both terms in the stated absolute error bound are required. | Correct for fixed coherent visible set, VvisitOnly/zero virtual value, no FPU/terminal override, no overflow, exact-real readout. |
| J9 | Because all candidate mixture weights are nonnegative, the minimum over rectangular family gain intervals is attained at each lower endpoint. The maximin LP then follows directly. | Correct conditional finite-panel design; future-gain confidence needs separate statistical assumptions. |
| J10 | Each additional unit of teacher work has constant declared benefit a_i/N_i*. Fractional covering knapsack sorts benefit/cost and has at most one partial variable. Rounding that variable up respects its integer cap and costs less than its c_i extra. | Correct continuous optimum and additive integer bound. Equal-cost greedy is exact; unequal-cost greedy is not asserted integer-optimal. |

### Concrete issues identified and resolved

1. **Step signs.** J3 originally did not explicitly require `eta_t≥0`, although its forcing term is `eta_t||b_t||`. For a negative step and initially identical heads, the right-hand side could be negative. The author added the sign condition. J4 now explicitly requires `alpha≥0` and `r≥0` for the same reason.
2. **Zero trace tolerance.** When a_k>0 and 0<lambda_k<1, `a_k lambda_k^L>0` for every finite L. A greedy loop seeking E≤0 would never terminate. J7 now distinguishes this infeasible finite case from zero-weight or lambda=0 channels.
3. **Native PUCT scope.** The parent total includes reservations only on the actual visible edge set. J8 now explicitly fixes that set and zero virtual-value contribution. This removes ambiguity about applying its denominator-only snapshot to a general concurrent/virtual-value case.
4. **Actual shape and mass.** The illustrative hidden input width was corrected to the actual 256-coordinate small-model interface. Raw float32 teacher targets need not have exactly equal row mass. J3 now either uses a declared normalized shadow experiment or carries the missing mass term; it does not silently apply its constant shift to the full primary raw-target trainer.

For unmatched row masses the precise gradient difference is

`M_i[(m_Pi-m_Qi) pi_i(Theta) - p_i + q_i] h_i^T/B`.

This term depends on Theta through pi. A conservative norm bound adds `|m_Pi-m_Qi| ||h_i||/B` to a target l2 term because `||M_i pi_i||₂≤1`. Keeping actual equal-mass normalization and fixed hidden features in the shadow experiment is simpler than mislabelling the full-network path.

## Independent numerical/domain controls

`theory157_independent_checks.py` is separate from the author's verifier. It checks:

- A deliberately active finite sentinel with illegal softmax mass about0.309 and target mass2.3. The analytic masked Hessian matches a central gradient difference to about5.90e-11; the largest eigenvalue is0.78485≤2.3/2. This would expose dropping either target mass or mask factors.
- A doubled target mass. The actual gradient difference equals the formula above and differs from the equal-mass constant expression.
- An orphan on a different edge. Even with zero orphan count on the observed edge, its score increases by about0.028969 through the parent numerator; omitting that term fails this example.
- A rational teacher allocation where continuous cost is31/4, the rounded candidate costs10, the integer optimum is8, and rounding excess is9/4<max cost3. This checks the precise additive guarantee while demonstrating why heterogeneous ratio-greedy is not integer optimal.

These are discriminating finite controls, not substitutes for the stated general proofs. The author's larger `verify_theory157.py` results were read as separate evidence; this reviewer did not claim its executions as their own. The independent script/result identities and NumPy version are recorded in `theory157_independent_checks_results.json`.

## Literature candidate review and full-current-tree novelty boundary

The cost–variance allocation derivation in `literature_quartz157.md` is algebraically sound. For `J(p)=C(S-B)`, stationarity gives `lambda=CB` and `p_i=sqrt(a_i/(kappa c_i+B))`. Substitution yields

`J(p)=kappa C sum(p_i*² c_i/p_i) + B C [sum(p_i*²/p_i)-1]`.

Two Cauchy–Schwarz inequalities give the lower bound `kappa C*²`, attained at p*. The all-zero/zero-component cases and the continuous expected-cost interpretation must remain explicit. An exploration floor preserves unbiasedness with the actual sampling probability in the denominator; its bound is for the second moment, not automatically the same multiplicative bound on variance.

Bounded literal scan of **current canonical docs/src/scripts**, including `.md/.rs/.py/.json` and giant resurrection/harness registries, before new157 source was added:

| Pattern | Matching files | Interpretation |
|---|---:|---|
| HeteRSGD | 0 | Source title absent in this scanned current tree. |
| cost[-_ ]variance | 0 | Literal absent; broad cost allocation already exists. |
| gradient[-_ ]coreset | 0 | Literal absent; concrete gradient-to-logit subset consumer remains a prospective new delta. |
| GRAD[-_ ]MATCH | 0 | Source label absent in this scan. |
| Kaufmann or Koolen | 14 | Existing BQ++/KL-LUCB and Origins114/119/122/125; inherited foundation. |
| Callaway | 24 | Existing Origins147/151/156 and retained literature; inherited metareasoning source. |
| control variate | 1 | Origin153 residual-corrected HT audit already contains this mechanism. |
| Neyman | 51 | Origin151 N151-19 already proposed cost-adjusted teacher-component allocation. |

Also, Origin153 N153-C09 already derives gradient-norm-prioritized replay with exact importance correction. Therefore the new sampler contribution is the **mean-subtracted cost×variance objective and scalar-kappa finite optimum with an actual consumer**, rather than importance sampling or cost-adjusted allocation as such. The new coreset contribution should specify the current snapshot error and output bound. Callaway/Kaufmann/control-variate applications can be useful inherited components but cannot fulfil a new-source requirement merely by renaming them.

This scan checks literal current-tree coverage, not every deleted historical blob or global publication novelty. The actual Git/source history evidence and the retained 1,091-context catalog still carry the prior mechanisms and failures.

## Integration consequence

R6/R10 can proceed with the corrected conditional propositions. Use J1/J2/J4 on actual P/PC/Q code and J3 on the explicitly normalized frozen-head shadow. Keep native async conservation repair separate from the serial Origin156 strength result. The retained native tanh enclosure remains an existing open input only for approximate replay certification; exact deterministic state replay and the other derived claims do not require silently inventing it.
