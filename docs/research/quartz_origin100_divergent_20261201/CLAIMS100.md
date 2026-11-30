# Origin100 claims and assumptions

## Definitions
Returns Y are signed actor payoffs in[-1,1]. Neural7x7 uses connect4 and fixed trained checkpoints41,101,211; Rapfi uses15x15freestyle. Paired comparisons fix evaluator identity per lane. Utility U=Y-lambda*(Croot+Cfuture_own), with lambdaNN=.01 and lambdaRapfi=.002 inherited. CPU and wall are separate observables; multigame lambda is declared per lane before data.

At one search state actiona has count n_a and actor sum w_a. A resident pair buys k=2 serial visits per arm in incumbent-then-rival order; new sum d_a lies[-k,k]. Discount delta is fixed before purchase and belongs[0,1]. q_delta=(delta*w+d)/(delta*n+k). Fixed proof bounds clamp this readout actionwise. Full prior values exist after root evaluation even at n=0; empirical Q is missing then, not an observed zero.

## Claims to derive and implement
T1: attainable discounted readout interval is clamp((delta*w+-k)/(delta*n+k)); if lower incumbent is strictly above upper rival, pair purchase cannot change that readout. Exact statement is about readout under specified returns and fixed proof bounds. Delta is precommitted for the interval.
T2: old/fresh estimator memory weight minimizing quadratic prediction error follows covariance and bias moments; use errors estimated over independent game families, not a fictitious IID posterior over PUCT visits. Denominator degeneracy gives a flat or boundary optimum explicitly.
T3: KL-regularized metacontrol with STOP and strictly positive prior support has Gibbs optimizer; utility prediction error bounded uniformly by epsilon implies at most2epsilon loss in the regularized objective. Fit/calibration assumptions are distinct from algebraic identity.
T4: adding previously excluded candidates improves maximum true conditional utility if the utility is known; estimated rankings need measured predictive advantage and fresh games. Baseline retained in every selectable pool and exact proof/legality constraints remain.
T5: conditional predictive interaction is tested through joint-versus-additive representations and out-of-family predictive/game loss. This is the operational cognitive integration quantity. Surprise is observed/forecast mismatch; no literal IIT Phi identity is assumed.

## Evidence alignment
RAW corpus actually read:378 authenticated files,2544 first-return field queries; local first-mark MSE gains are auxiliary modelling evidence in that MQFT process only. Actual NN snapshots90stage0 have0 visited child actions,90stage1 have57 alternative visited contexts; root priors remain available in both. Handoff227 unique continuation labels retain checkpoint/history/action/continuation pin;45 feature rows lack labels and stay unlabelled.
Q03's rejected four-backup/full-coverage/empirical-Q policy and its total upper-43/50 are immutable. New controls must alter actual observation, action, or calibration mechanism. Existing policy97 already prices a conditional one-visit option, so a renamed buy-one rule is not a new candidate.

## Acceptance
Theory: complete scoped proofs with limiting cases and independent exact/numerical check. Code: opted-in end-to-end behavior, old endpoint parity, bound and physical-call receipts, source-pinned model and engines. Empirical: independent family heldout arenas, both roles, censored outcomes as intervals, paired uncertainty; original P2 unchanged. Improvement may be lane-specific; failed models remain available as typed mutation ancestry.
