# Origin102 claim and assumption alignment — R03

## Defined objects and units
A root position h, fixed evaluator checkpoint e, safe unresolved ordered pair (b,r), and raw initial feature x are fixed before information purchase. R_b,R_r are each action's first root-backed return; bounded by [-1,1]. U_a=Y_a−λ C_future,a is the continuation utility after choosing action a, with Y in {-1,0,1}. Historical labels use the recorded GEOM-vs-B32 continuation, not optimal game value. λ=.01 payoff units per physical NN evaluation. Current root information purchase cost is excluded from C_future and charged separately. All scores, returns and utilities are dimensionless; covariance has squared utility/return units. No physical thermal constant is being silently set to1: entropy/Gibbs language denotes an explicitly normalized computational model.

Define D=U_r−U_b and O=(R_b,R_r). Under the declared joint predictive Gaussian working model (D,O)|x~N((m,μ),[[v,c^T],[c,V]]) with V positive definite, the observation-conditioned mean is m+=m+c^T V^-1(O−μ), posterior variance v+=v−c^T V^-1c, and variance of the posterior mean before observing is s²=c^T V^-1c. Exactness is within this model. Raw MCTS visits are not independent draws from this law.

## Claim/evidence map
| ID | Claim | Status at R03 | Assumption or remaining connection |
|---|---|---|---|
| P1 | Gaussian conditioning provides executable prediction-error precision update | literature-supported; explicit derivation scheduled R05 | Joint predictive law, correct continuation utility target, SPD observation covariance. |
| P2 | Pair value of information g=E[max(0,m+)]−max(0,m) is nonnegative and has scalar Gaussian form | derivation scheduled R05 | Stop/readout uses the same conditional-mean pair decision; no unmatched LCB or all-safe readout substituted into the identity. |
| P3 | Buy only when g>2λ gives nonnegative model expected net gain relative to model prior decision if actual extra calls≤2 | derivation scheduled R05 | Current root/common evaluator cost cancels; future utility forecast is model-based; actual policy outcomes require prospective evidence. |
| P4 | FULL vs ADD covariance ablation can preserve PSD | construction scheduled R04/R05 | Fit4targets (R_b,U_b,R_r,U_r); ADD uses principal arm-block projection before mapping to(D,O). Do not zero just observation offdiagonal while retaining inconsistent crosscovariance. |
| P5 | A remaining-return interval can certify the same recommendation as full interleaved pair | construction scheduled R04/R05 | Fixed pair/order/clamps/return bounds; prefix implementation arithmetic must be enclosed; ties fall back to full computation. |
| P6 | Pair-query source path can produce two real root observations in one request | implementation obligation C05/C06 | Same resident tree/cache; batch validated before execution; proof bypass, player sign and evaluator semantics preserved. |
| P7 | Paid information improves actual play or compute utility | conjectural, prospective evaluation C07 | Same evaluator baseline, frozen family plan, no outcome filtering, family-level uncertainty and explicit censor handling. |

## Calibration and observation contracts
Fit joint targets (R_b,U_b,R_r,U_r) from historical pairs using raw initial action features; family-balanced weights and pair-swap augmentation receive no extra independent-observation credit. Fold splits are canonical family disjoint. Initial features cannot include target-trained outputs when claiming full out-of-family validation. Predictive covariance includes irreducible residual variance in addition to coefficient uncertainty. Current frozen NN stays fixed.

Historical paired labels are selected by old search policies. New forced-pair observations can shift support. Report that shift and fresh coverage; do not regard a successful fit or covariance factorization as game-performance evidence. Stage0 model chooses a pair based on a declared initial rule; prior-only calibration control is necessary to distinguish a changed prior recommendation from observation value.

## Independent information and decision interpretations
Information about payoff-irrelevant variables can reduce entropy without changing the preferred action. Gaussian predictive-coding/FEP precision minimization is a computational mapping, not biological confirmation. ADD/FULL cross-arm covariance tests a concrete integration hypothesis; it does not compute IIT Phi. The bounded-return route and the Gaussian route have different failure modes and remain separately attributed.

## Existing evidence reused without promotion
Origin101 native parity/cost result remains valid for its frozen workload. Actual fresh active roots154 had legal pairs yet stopped at0/1. H50 matched D50 observed paths with fewer calls but some Hex utility losses. Original P2 effective-budget-normalized noninferiority, GM signatures, zero-tunable aim and uniform floating-point guarantees remain open. Existing negative results guide mutation, not deletion.
