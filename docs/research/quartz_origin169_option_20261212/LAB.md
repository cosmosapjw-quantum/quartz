
## R01 Audit the root mission and choose a convergence test

Quartz Origin169, 2026-12-12. Local and remote abdf8fa0e0d89fdb863a60477f92e8a709f7ebf3. Init 15f3a198 README names adaptive root risk, stopping via P_flip, prior refresh and zero tuning. af2f4c19 and 79ed984b are scoped P2 evidence. Keep the actual EB selector, CPU observer and shared hyperparameters. 168 had 345/6688 switches, 95% pipe wait, near-blind mean readout and 87.58% of balanced improvement from one family. Hold G_PROD 02/04/05/06. Test options, output sensitivity and paid latency separately.

Mutation — Track signed delayed return specifically after unchanged first actions and subtract the matched one-block prefix.

## R02 Transfer cost and replay priors with explicit limits

Hay et al., Selecting Computations (UAI 2012, https://www.auai.org/uai2012/papers/123.pdf, Def 6 and Thms 7,9) and Sezener & Dayan (https://proceedings.mlr.press/v124/sezener20a.html) motivate nonmyopic computation. No monotonicity assumption for our EB selector. Mattar & Daw doi 10.1038/s41593-018-0232-z and Sagiv et al. doi 10.1016/j.neuron.2025.09.021 motivate prioritization under uncertain future needs. Russek et al. doi 10.1111/cogs.70119 motivates time allocation conditional on pre-decision information. Jiang & Li https://proceedings.mlr.press/v48/jiang16.html motivate sequential policy evaluation. Okabe et al. https://www.isca-archive.org/interspeech_2018/okabe18_interspeech.html combine mean and spread in another domain. These are design sources, not transfer guarantees.

Mutation — Factor replay into a distribution over future game families times within-family utility. Aggregate products before averaging.

## R03 Define an adaptive two-block option

At a fixed legal root let H contain search history and EB action a. U(H) is expected root outcome of a under a fixed post-decision evaluator. A query q consumes one block, not necessarily equal microseconds. g(H,q)=E[U(H′)−U(H)|H,q], g(H,stop)=0. Bellman boundary V0=U. V2=max(U,max_q E[V1(H′)]). Advantage when committing to first q is g(H,q)+E[max_r g(H′,r)|H,q] including stop. For a fixed second rule d, replace max by g(H′,d). If S1=0, the first action is unchanged and the second term can remain positive. This is the gross option payoff. Charge elapsed us separately or subtract ρc with ρ measured per us, never both in the same objective.

Mutation — Log the residual contribution of a non-switch prefix, with the second decision using only information exposed after that prefix.

## R04 Construct competing continuations and an output-sensitive head

At H′ compare stop, one prespecified query and the best predicted member including stop. If a first query reveals a fair ±1 sign and keeps A worth zero, a second query switching to B worth the sign has unconditional value zero. Continue only on positive sign for expected +1/2. A noisy ±1 rollout with no predictive signal also has E[Y+]=1/2 despite zero achievable gain. For slots C let μ be their mean, X=C−1μᵀ and s=diag(XᵀX/K). Read μ+W s/(mean(s)+ε), W initially zero. For scalar slots (+1,−1) versus (0,0), both means vanish but the relative spreads differ. A second variant uses directionally projected spread. Do not add variance to the classic baseline.

Mutation — Use zero-initialized relative second moments to test whether slot contrast can affect the value while preserving initial output parity.

## R05 Derive regret, demand interaction and estimator

For one continuation g with sign estimate h, optimal minus chosen value is max(g,0)−1[h>0]g. This vanishes on correct decisions and is |g|≤|g−h| otherwise. Taking expectations bounds regret by RMS forecast error. For multiple queries the two errors around the maximizer sum to at most 2||h−g||∞. For demand N and gain G, E[NG]=E[N]E[G]+Cov(N,G), so independence is required for a pooled product. Under sequential uniform assignment Q1,Q2, let W1=3·1[Q1=q], W2=3W1·1[Q2=d(H′)≠stop]. Conditioning on H′ cancels the second propensity and then conditioning on H cancels the first. Hence E[W1Y1+W2Y2] is the value increment of the fixed two-block rule provided the intermediate utility uses compatible continuation laws. E[W2(1−S1)Y2] measures delayed yield. Use root count in both denominators.

Mutation — Use common-prefix cancellation before computing censored bounds or resampling, so uncertainty of identical first calculations disappears.

## R06 Attack causality and representation assumptions

Independent derivation found the sign toy and positive-part noise counterexample. Y1 and Y2 are separately evaluated. With different intermediate seeds their sum need not lie in [−2,2]. Interpret as expected increments under exchangeable rollout laws, else only the logged proxy. The first intervention may also change the tree, not just information. Relative to a policy skipping it use a distinct one-block comparator. Logged selection randomness requires overlap and correct pre-query information. With missing terminal Y multiply each net weight w by [−2S,2S]. Never condition on future costs. If g=0 or K=1, stopping at a tie or zero variance are legal limits. Under slot permutations s is invariant, while arbitrary feature rotations can change its diagonal. Rotation-invariant trace cannot replace it.

Mutation — Add an opposite-signed payoff witness and a rotation witness at fixed trace. Distinguish a delayed policy contrast from identification of pure information value.

## R07 Verify regret, noise and directional spread

proof169.py enumerated 6561 signed decisions and a two-stage randomized toy with exact fractions. IPW delayed yield 1/2, blind continuation 0, purely noisy hindsight bias 1/2. Equal-trace distinct variance vectors (1,0) vs (0,1). Wolfram returned a+b for independent uniform query summation. The sign inequality was checked by cases since symbolic simplification alone did not discharge Boole.

Mutation — Rotate the same rank-one cloud to test if a proposed statistic can actually see a change in orientation.

## R08 Keep testable options, discard hindsight labels

Retain signed observer and EB roots, separate outcome horizon and query units. Reject using observed positive parts as supervision. Keep first query q0, stop or choose one second block based on the previous panel. Ask if this beats stop after q0, not whether it is globally optimal. Full covariance inversion is singular at K=16 and d=192. Use relative diagonal with constant epsilon only for stability.

Mutation — Accumulate an equal-family outcome alongside all-lane estimates and test the omission of the previously dominant family.

## R09 Lock feature and timing contract

Two-block decision uses first two logs of a root. Learn only on 166 and 168 data, including the 168 audit fork once. Use previous/current pre-query features and previous switch, never continuation labels. Fit alternatives across inherited mutation classes. Evaluate on separate fresh roots. Measure true end-to-end elapsed ms including cache and process transport and separately warmed inference. Train same initialized mean and relative-variance readers on fixed and signed targets. Leave the classic controller untouched.

Mutation — Project a sparse historical stratum toward its parent using sample size rather than a game-specific decay.

## R10 Freeze prospective tests before generating traces

Pilot H1 positive held-out delayed increment over common q0 prefix, report signed no-switch term and bootstrap including zero. H2 signed vs fixed value MSE under the mean head across independent panels, repeated without C4. H3 second moment vs mean, both sources, verify zero-init parity and post-fit sensitivity. H4 reduce same-checkpoint inference time with matched outputs within 1e−4, report observed 8 ms arena compliance separately. Use 2 fresh generation panels × 2 initialization seeds × 2 sources × 2 heads on 9 lanes. One preselected same-checkpoint paired search across all 9 lanes. No promotion based on this pilot.

Mutation — Freeze a two-axis replication table and judge per-panel signs separately from pooled gains.

## C01 Rebuild the evidence boundary

Origin168 verify168 reproduced four files byte-identically from 98 observations here. Base mcts_demo digest 1477f501a011238e8eb95139b5eb377ffc5d2dc228cf976d0ef5829c036c095d. Captured TTT six roots seed 169. Test-first relative moment contract failed on missing training169. Actual 3070 8 GiB supersedes stale inventory.

Mutation — Treat old raw, old learned weights and new run evidence as independently addressable dependencies.

## C02 Trace actual inputs, feedback, masks and costs

coevol166.rs counterfactual pre-query x[1:3] visits, x[3] clamped gap, x[8] total variation, x[9] prior switches. Uniform assignment after the common search prefix. The inherited cache quantizes planes, missing model ply and legal order. Restore them in both prefetch and lookup. Consume terminal_z only with finished. Model returns the complete capsules for contrast readout.

Mutation — Bind cache equivalence to full float bit patterns, legal order, action space and ply with a state-specific counter.

## C03 Bound normalization and counterfactual errors

Use FP32 centered population variance across slots, relative to its nonnegative coordinate mean plus 1e-8. Its components lie in [0,d], sum ≤d. Uniform or single-slot cloud gives zero. Soft cap is numerical, not scale invariance near zero. Effective sample counts and censor bounds for IPW, root-level resampling, matched natural labels and policy counts. Finite branch budget and decoder parity checked separately.

Mutation — Stress constant clouds, translation, slot permutation, and orientation with a single small fixture.

## C04 Set explicit panel and device budgets

Use the locked parent executable for CPU generation. 2 panels × 9 lanes × (16+16 training and 8+8 evaluation games), independent seeds. 256 fresh roots per lane. GPU d192 K16 two layers FP32, 16 fits with shared starts, one persistent evaluation service, one paired arena experiment, 8 inherited engine families. Keep each network arm synchronized in panel and shuffle order.

Mutation — Train with a 3× wider, deeper capsule network while isolating a zero-initialized spread contribution.

## C05 Land exact model inputs, adaptive continuation and wide GPU learner

Rust cache uses ply, complete little-endian FP32 encoding and ordered legal actions on both paths. 9 lanes, shared arena service, CUDA graph and optimizer implemented. 864 teacher-free games (694 completed), 2304 extra roots and 9216 blocks on parent. Corrected missing CPU-only argument before the completed run. Same 24 baseline comparison steps agree except elapsed cost.

Mutation — Keep one persistent same-weight GPU service for the two players. Pack static rows into pinned memory and capture one graph per lane.

## C06 Prove cache separation on fixtures and retest original decisions

Rust locked offline release build returned zero (154 warnings). 899 tests passed, 89 ignored, 0 failed. Game ply/perspective across 9 lanes, Go pass and one-input differences passed. Original and patched binaries agree on all nonclock fields of six TTT roots. Python relative moment tests and enumerated propensity checks passed. External engines reran on four roots per cell, 75 valid checks and 1 GNU Go resignation.

Mutation — Use single-field collision witnesses for fractional planes, ordered legal actions, ply and total action count.

## C07 Evaluate delayed payoff and challenge the selected descendants

First t0=q0 in 817/2304 roots. 261 matched the frozen second query, 226 of those after an unchanged choice. Increment 0.0075335, 95% root bootstrap [−0.025112,0.040179], extra 553.0 µs. Same payoff as the blind continuation. Executed 1291 archived + 20 stage-linked exploratory feature descendants. 1311 specifications reduced to 276 actual response vectors on the observed q0 panel. Weight update selected 64 for 1152 additional roots. Just one root contributed to the apparent incremental benefit vs q2. No historical promotion.

Mutation — Discount duplicate behavior by grouping identical observed action vectors. Pair descendant mixture and comparator before resampling and bounding missing outcomes.

## C08 Measure GPU readout and profile the remaining gap

16 FP32 fits on RTX 3070. Common five-family mean head MSE fixed 0.73839 signed 0.81216. Relative variance MSE fixed 0.73480 signed 0.75966. 1,320,292 parameters incl frozen or unused paths, peak PyTorch reserve 682 MiB. For the original model, median of nine per-lane B12 medians is 3.323 → 0.520 ms. First live worker rejected quit after the initial arena. Corrected protocol and reran all lanes. Unbuffered classic vs graph wall ms per move for A/B 39.79/38.51 vs 29.00/29.57. The full wire remains a bottleneck. Also exercised the new large checkpoint in all nine lanes.

Mutation — Freeze shared worker state, alternate timings, validate live source head parity, distinguish direct model latency from search cost.

## C09 Correct pipe fragmentation and add an equal-capacity control

Independent review identified the 36864-parameter confound, dynamic time allocation and output pipe risk. Added eight normalized mean re-projection fits, per-move timings, file-based collection and a one-buffer Rust writer. All 900 tests passed among executed tests, 89 ignored. Same 285187 bytes at the writer boundary, 97384 → 1 write calls on the counting sink. Real paired Omok15 fixture including formatting and acknowledgement 64.778 → 0.669 ms median. Wide graph arena means 7.035/7.228 ms, 537 of 1083 choices above 8 ms. Pin one BLAS thread for replay, a single bootstrap cost upper limit moved by 3e−13 µs. All other values unchanged.

Mutation — Test per-move overruns under the fixed 8ms reference and under each dynamic bank separately. Compare an identical-capacity normalized mean projection to relative variance.

## C10 Publish the convergence DAG, agent handoff and replay archive

HOLD. Common-five signed mean 0.812158, fixed mean 0.738391. Spread 0.759656 and 0.734800 respectively. Large-board latency unresolved. 24 fits and 216 diagnostic games. DAG.md has 13 nodes and 17 checked edges, HANDOFF_KO.md starts from the latest verified local state. PANEL169 contains 90 traces and one deployed research checkpoint. External RAW169 verifies 24 checkpoints. Separate all claim types and require independent data for confirmation.

Mutation — Choose the next research node by the residual per-lane timing failure after protocol repair and by cross-panel stability, regardless of model size.
