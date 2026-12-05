# Origin158 coding-candidate novelty addendum

Date: 2026-12-06 Asia/Seoul. Source tree: final157 head1675e0d1326eb7316f19efa40052017e042fbf47. Status: read-only source comparison and reserve-design review before coding release; no new optimizer/game/training experiment.

## Targeted historical search

A second, targeted lexical search examined research Markdown, Python and Rust sources for leave-one-out, cross-fitting, sufficient statistics, target moments, Poisson equations, antithetic sampling and Caratheodory constructions. This is a bounded textual check, not a global proof of novelty.

The search found existing cross-fitting in137,138,151 and153, leave-game-family-out calibration in138, sufficient-statistic union/deduplication in152/153, and an explicit Caratheodory reserve in156. Therefore those broad mechanisms must not be reintroduced as new merely by changing their labels. Relevant source paths:

- docs/research/quartz_origin137_memory_metacontrol_20261203/R08.md
- docs/research/quartz_origin138_heterogeneous_metacontrol_20261203/analyze138.py
- docs/research/quartz_origin151_state_learning_20261204/THEORY_DRAFT.md
- docs/research/quartz_origin152_adaptive_memory_20261204/THEORY152.md
- docs/research/quartz_origin153_demand_memory_20261204/neuro_research_notes.md
- docs/research/quartz_origin156_amortized_memory_20261205/reserve156.py

No exact target-moment CE closure, within-minibatch leave-one-out control-variate coefficient, Poisson-equation control or antithetic construction was found by this targeted search. Absence of these lexical matches only supports a scoped operational comparison.

## Proposed C09: leave-one-out coefficient adaptation

At one fixed parameter and proposal, draw an iid minibatch. For each b, fit beta_minus_b using only the other draws. Since its own snapshot-centered variable G_s,b-mu_s is independent of the other draws and has mean zero, the average of G_t,b-beta_minus_b*(G_s,b-mu_s) remains unbiased. This differs from fitting one coefficient on all draws and applying it to the same residuals.

The terms are dependent after leave-one-out fitting, so their variance need not be a one-draw variance divided by m. A sharp warning example has m2, G_t=0, independent Rademacher snapshot controls Z1,Z2, beta_minus_1=Z2 and beta_minus_2=Z1. The resulting estimator is -Z1*Z2, unbiased but variance1 while the raw estimator has variance0. Thus the proposed finite prototype must test bias and variance separately; ridge/clipping prevents singular fitting but does not create a universal variance guarantee. This is a proposed operational composition, not a claim that cross-fitting itself is new.

## Proposed C10: exact fixed-head teacher moment

For fixed features h_i, fixed legal masks, nonnegative stored target y_i and actual mass nu_i, define T=sum_i w_i*y_i*h_i^T. The entire masked CE objective is

F(Theta)=sum_i w_i*nu_i*logZ_i(Theta)-<Theta,T>.

Its full gradient is sum_i w_i*nu_i*p_i(Theta)*h_i^T-T. A CV consumer whose innovations cancel the fixed target can therefore keep T and the masses, paying for the teacher moment once and reusing it at every snapshot. This is more specific than generic sufficient-statistic union and different from coalescing identical feature rows. The hidden representation, masks and actual target masses must be fixed; changing any relevant identity invalidates the moment. The raw per-example gradient baseline still needs individual targets, so those rows cannot be removed from the shared experiment input contract. Finite floating contraction order can differ even when the real-arithmetic objectives coincide.

## Focused cautions for other reserve constructions

A quantized control cache remains unbiased when its population mean is recomputed from precisely the stored controls. At the original snapshot parameter, however, its residual need not vanish. Quantization error enters the variance envelope, and a fused exact refresh must use the separately paid true full gradient.

Antithetic categorical pairing has correct marginals but no universal variance improvement for an arbitrary order or vector-valued gradient. For uniform four-point Z=(1,-1,-1,1), pairing U and1-U gives equal-sign pairs and variance1 instead of the independent two-draw variance1/2. A sorted scalar order gives zero variance for this example. Any promotion must distinguish marginal correctness from a trace-covariance claim.

A Poisson-equation control for correlated replay must state the kernel and initial-law assumptions. Stationarity makes a zero-mean boundary control unbiased; without stationarity, an appropriate exact Poisson boundary correction or an explicit transient-law argument is needed. The iid R03 variance identity cannot be reused unchanged.

All these proposals are reserve constructions until their exact consumers and finite witnesses are materialized after R10. Historical failure status and all deployment-performance claim gates remain unchanged.
