# Origin151 learning contract: R1–R5

Status: **read-only scientific/data analysis; no learner implementation or training performed in this stage.**
Base: 54bc86f45301bb51baab0101cfe648b3dd132d5e. Source and raw-data SHA256 identities are recorded in the companion JSON. PhysMath Research Loop 1.3.0 R1–R5 and POLICY_INTEGRATION were read. This is one complementary construction pass; no recursive review was added.

## R1. Calculable question and scope

Can a same-state empirical-to-certified-label correction improve actual small-network learning and subsequent fixed-search play, while keeping the main empirical fit objective protected at each accepted finite update? Separately, does repairing NN7 validation leakage and duplicate/orbit weighting improve learning, and do controller effects survive the resulting evaluator?

The controller remains a distinct metacognitive process interacting with MCTS. Target quality, gradient angle, validation loss and search cost are distinct from playing strength and training benefit. Native learner transfer and NN7 teacher/search transfer need separate contrasts.

Complete R1–R10 before implementation. Origin150/interim150 sources, labels and weights remain immutable. Use the existing P2 Python environment. Parent owns stage publication and R10 freeze.

## R2. Source/data findings

- scripts/p2/exit_train.py reconstructs the 7×7 board, forms the intentional 17-plane engine_nohistory_all8 tensor, performs eight spatial transforms, shuffles augmented rows and then takes 5% validation. This is the actual leakage mechanism.
- quartz/models_torch.py contains BatchNorm in input, residual blocks and both heads. Changing duplicate counts or batch composition changes the train-mode function and buffers.
- docs/research/quartz_origin150_direct_decision_20261204/train150.py defines loss149 internally; there is no separate loss149.py. Roots split by family modulo four with feature/history exclusions. Root targets are B's empirical policy/value. S5 uses exact-selected auxiliary states, 50/50 empirical/certified policy and certified value. Native SGD is full-batch.
- docs/research/quartz_origin149_decision_learning_20261204/model149.py defines the pointwise 256→32 ReLU policy/value MLP, masked policy, tanh value and QZ139MLP format. No BN/dropout.
- src/mcts/hetero139_nn.rs hashes native encoder planes to 256 signed coordinates, normalized by nonzero count. These coordinates are not spatial cells.
- docs/research/quartz_origin149_decision_learning_20261204/gradient149.py already projects a conflicting value-only auxiliary gradient off the root gradient, then compares a finite trial with an unguarded fixed root step. No auxiliary norm cap.
- Origin150 value150.py/direct150.py already contain root/inner guards and direct objectives. Projection itself is not a new theorem.
- Interim train_native_bench.py/nn7_bench.py provide existing training, readback and match interfaces.
- Interim NN7_ANALYSIS.json preserves the prior 4-fit/192-game experiment: 98 unique pre-augmentation states per teacher, duplicated color self-play trajectories and internal validation orbit leakage.

### Native inventory

All 23 lanes have 48 train, 16 calibration, 16 acceptance and 16 old test roots: 1,104 train roots. These are existing observed data, not newly blind test roots. There are 475 train exact-selected auxiliary states: 466 exact +1, nine −1, zero draws. Exact selection is strongly class-conditional. Do not invent absent draw/loss classes.

| Lane | Actions | Train exact auxiliary rows |
|---|---:|---:|
| tictactoe | 9 | 64 |
| gomoku7 | 49 | 50 |
| gomoku9 | 81 | 19 |
| gomoku15_free | 225 | 12 |
| gomoku15_std | 225 | 12 |
| gomoku15_omok | 225 | 7 |
| gomoku15_renju | 225 | 7 |
| gomoku15_caro | 225 | 12 |
| chess | 4,672 | 7 |
| chess960 | 4,672 | 9 |
| go9_cn / go9_jp / go9_kr | 82 | 15 each |
| go13_cn / go13_jp / go13_kr | 170 | 15 each |
| go19_cn / go19_jp / go19_kr | 362 | 0 each |
| gravity_connect4 | 7 | 64 |
| rapfi15 | 225 | 47 |
| go5_cn | 26 | 47 |
| hex5 | 25 | 28 |

Every exact-selected row already contains the same-state x, legal, player, suffix, empirical, policy_exact, value_empirical and value_exact. **No new teacher query is needed for the signed correction.** The ordinary pair member is another state; use the exact member's own empirical target.

Only TTT has duplicate (float32 x, legal-mask) inputs among raw root+exact-aux rows: 112 records, 111 inputs, one duplicate group. Other lanes have unique such inputs. TTT train contains 47 exact histories and 44 D4 history orbits; two train orbits occur in old calibration and three in old test. Other lanes' root train histories have no orbit repetition under the declared map.

Aggregation alone is therefore an identity operation on most native data. Go19 has zero exact auxiliary rows, so the third arm must fall back to root updates. This is a finite-data applicability result, not a universal impossibility claim.

### Observed environment

Python 3.12.13; torch 2.11.0+cpu; CUDA unavailable; 24 logical CPUs; no local ./venv/bin/python; approximately 108 GB free disk at inspection. Use /home/cosmosapjw/quantum/research/quartz_p2_env_20261201/bin/python. Suggested one Torch thread per native worker and at most two or three workers. AGENTS.md hardware claims do not replace this observed environment.

## R3. Identity and split contracts

Keep four identities separate:

1. Trajectory/opening family: the predeclared correlation and split unit.
2. Physical state/history: lane, rules, initial state/Chess960 index, player and ordered typed history.
3. Model input: exact float32 encoder/hash bytes, legal mask and encoder/model identity. Physical states sharing this representation are aliases, not automatically identical states.
4. Orbit: NN7 no-history mode uses canonical current board/player under D4. Native history-dependent games require transforming the full action history and state metadata.

Native TTT, Gomoku and Go encode history. Chess also encodes repetition, clocks, castling and en passant. A bare board/FEN cannot establish encoder identity. Grid transforms preserve pass and transform placement coordinates together. Connect4 permits horizontal reflection, not quarter-turns. Chess and Hex use exact typed-history identity here; no unverified D4 map is imposed.

Split predeclared opening/history families first. Then exclude validation canonical state/input orbits present in fit; record original, excluded and retained counts and reasons. Do not connect every game through shared initial prefixes into a giant component. Do not relax identity to enlarge validation. If validation empties, report it and keep the fixed final checkpoint; never pick from test outcomes.

All native arms receive the same root split, root weights, mask convention and any exact-input aggregation. Otherwise correction effects are confounded with a different root objective. Group/RB support is not the primary novelty of the third native arm.

For fresh NN7 data, predeclare 32 train-opening families, eight validation families and eight post-play families, disjoint under D4. One deterministic same-arm teacher game per opening suffices; two colors of identical self-play are not independent samples. A1 and C3LI teachers share frozen NN7_X1 and cap32. Any stochastic replicas need explicit seeds and remain clustered by opening.

## R4. Bounded experiments and implementation ownership

### Native: 138 actual fits

23 lanes × two fresh optimizer seeds × three arms, 48 update slots, identical initialization bytes within lane/seed, original 256→32 MLP and base lr0.08.

- B: common empirical root loss.
- S5: common root loss plus historical S5 exact-selected-state objective.
- LC151: common root step plus signed same-state empirical-to-certified correction for both policy and value, historical conflict projection, relative norm cap and actual finite root-loss guard.

Parent freezes names, seeds, weights and finite grid at R10. Suggested κ=1; λ=existing auxiliary/root mass ratio≤0.5; root and correction trial multipliers [1,1/2,1/4,0]. Zero fallback is a recorded slot, not a claimed successful learning update. Count backward passes, all trial forward passes and actual CPU/time.

Save fixed final step. No model selection from post-play. S5-vs-B and LC151-vs-B use the same search configuration on both sides. A bounded minimum is two fresh opening pairs × two colors × two optimizer seeds × 23 lanes × two contrasts = 368 games, cap16. Fresh arena-seed support is required: old hetero149/150 compiled panels are repeated sensitivity panels. Parent/engine owner is handling this interface.

Train and attempt all 23 lanes; preserve natural terminal, censored, void, protocol and rule outcomes. Go19 fallback/identical models are predicted controls, not positive independent replications.

### NN7: six actual fits

Two optimizer seeds, same initialization per seed, fixed 48 AdamW updates, suggested fixed batch64/lr0.001, existing AlphaZeroNet/no-history tensor:

1. A1 teacher + corrected family/orbit-disjoint split + ordinary sampling.
2. C3LI teacher + same corrected split + ordinary sampling.
3. C3LI teacher + same split + balanced orbit sampling/duplicate-target aggregation.

Contrast 2−1 isolates teacher effect; 3−2 isolates sampling mutation. All have valid validation. If trajectory sample counts differ, match a predeclared input-availability budget; no outcome-dependent selection. Native projection code is not silently transplanted into BN training.

Same-A1-search post-play on eight paired openings and two seeds gives 64 games across the two learning contrasts. Same-checkpoint C3LI-vs-A1 on six checkpoints adds 96 games. Combined effects are secondary, never substitutes for isolated contrasts.

Future ownership after R10: scripts/p2/exit_train.py, focused dataset/group helper and tests, native/NN7 train/run glue. No Rust, engine/controller, game-rule or mathharness edits in this child's ownership.

## R5. Constructive propositions

All losses/targets are dimensionless. Values refer to side-to-move and lie in [−1,1]. Policy targets sum to one over legal typed actions or their explicit action-index aggregation.

### P1. Exact weighted target aggregation — derived and numerically checked

For fixed input/mask u, weights w_j≥0 with W>0, predictions pθ(u),vθ(u), define q̄=Σw_jq_j/W and z̄=Σw_jz_j/W. Then

\[
W^{-1}\sum_jw_j[-q_j^\top\log p_\theta+(v_\theta-z_j)^2]
=-\bar q^\top\log p_\theta+(v_\theta-\bar z)^2
+W^{-1}\sum_jw_j(z_j-\bar z)^2.
\]

CE is linear in targets. Expanding v−z_j=(v−z̄)+(z̄−z_j), the cross term vanishes because Σw_j(z̄−z_j)=0. The final term is independent of θ, hence gradients agree. Group replacement must retain W in the global objective.

This algebra holds for correlated/duplicated labels and does not increase effective sample size. Different inputs/masks or changed weights require a different claim.

Float64 check: weights (2,1), one-hot policies (1,0)/(0,1), values +1/−1. Original loss1.5308304582899215, aggregated loss0.6419415694010325, constant8/9, adjusted loss residual0, maximum parameter-gradient difference9.71445146547012e−17.

Native full-batch48 has no stochastic minibatch variance to reduce. Here the opportunity is exact objective preservation and duplicate forward-cost reduction.

### P2. Conditional gradient averaging and group balance — derived

For finite-second-moment gradient g, a fixed sampling law/model and group G,

\[
\operatorname{Cov}(g)=
\operatorname{Cov}(\mathbb E[g\mid G])
+\mathbb E[\operatorname{Cov}(g\mid G)].
\]

Replacing a draw by its actual conditional mean preserves expectation and reduces covariance in PSD order. Distinct orientations require averaging their actual gradients. Averaging hashed features or unaligned target policies does not perform that operation.

Uniform group then uniform member sampling is unbiased for
\(K^{-1}\sum_{k=1}^K m_k^{-1}\sum_{j\in k}\ell_j\).
When group sizes differ, this is a changed objective, not variance reduction of uniform-row risk.

BN train-mode prediction depends on the entire input batch. P1 can apply with the entire batch/BN state fixed and only targets averaged. It does not imply equality after row removal or re-batching. Frozen/eval BN would be a separate variant. Independent-noise variance1/m is unavailable for deterministic duplicate trajectories.

### P3. Hashed coordinates do not inherit simple spatial rotations — derived and scoped check

Let H be the unnormalized signed hash and T a plane-space rotation. A linear ρ with HT=ρH on the full plane space requires kerH to be T-invariant: Hx=Hy must imply HTx=HTy.

Actual hash example on 17×7×7 planes: i=0 and j=71 both map with sign−1 to bucket175. Their rotated indices6 and59 map with sign−1 to buckets0 and60. Thus the corresponding nonnegative one-hot arrays have equal hashes and unequal rotated hashes; normalization is1.

This disproves a universal transformed-hash map on the full plane space. It is **not** a no-go theorem for every admissible game-state subset. Constructively: transform/replay physical states/history and re-encode when needed; train on stored native x unchanged. A 256-vector is not a 16×16 board.

### P4. Certified target mixtures improve a precise target property — derived, certificate-conditional

For valid optimal support S and q_E supported on S,

\[
q_\lambda=(1-\lambda)q_B+\lambda q_E,\qquad
q_\lambda(S)=(1-\lambda)q_B(S)+\lambda.
\]

The optimal-support target mass increases by λ[1−q_B(S)]. If z_E is the true exact value,

\[
(z_\lambda-z_E)^2=(1-\lambda)^2(z_B-z_E)^2.
\]

These are target statements, not learned-network or playing-strength guarantees. Exact-state selection is win-skewed; shared approximation can transport that bias to other states.

### P5. Same-state signed correction cancels added-state fitting — derived

For the same x, mask, evaluation and weight,

\[
\Delta\ell_\theta=
\mathrm{CE}(q_E,p_\theta)-\mathrm{CE}(q_B,p_\theta)
+(v_\theta-z_E)^2-(v_\theta-z_B)^2,
\]

\[
\nabla_\theta\Delta\ell_\theta=
-\sum_a(q_{E,a}-q_{B,a})\nabla_\theta\log p_{\theta,a}
+2(z_B-z_E)\nabla_\theta v_\theta.
\]

The v² terms cancel. This isolates label correction on selected states rather than attributing all extra-state fitting to certification. It vanishes when both targets agree. All475 same-state pairs are already recorded.

For aliased typed actions, aggregate both targets through the same action-id map. Native typed priors divide action probabilities by fixed legal multiplicities; associated log-multiplicity terms are parameter-independent, so the gradient identity survives aggregation. This does not repair execution-time action aliasing.

The signed policy loss may be unbounded and is not a stand-alone proper loss to minimize globally. Use bounded tanh values, finite-gradient checks, norm control and measured main-objective trials.

### P6. Projected, norm-capped correction preserves first-order root descent — derived

Let R be root loss, g=∇R and a=∇AΔ. For nonzero g,

\[
a_+=a-\frac{\min(0,\langle g,a\rangle)}{\|g\|^2}g,\quad
\widetilde a=\min\left(1,\frac{\kappa\|g\|}{\|a_+\|}\right)a_+.
\]

Set the correction to zero if a_+=0 or g=0. For λ≥0, d=g+λã satisfies

\[
\langle g,d\rangle\ge\|g\|^2,\qquad
\|d\|\le(1+\lambda\kappa)\|g\|.
\]

Projection removes only the negative inner-product component; positive scaling preserves the sign. Triangle inequality gives the norm bound. If R has L-Lipschitz gradient on the trial segment,

\[
R(\theta-\eta d)\le R(\theta)
-\eta\left[1-\frac{L\eta(1+\lambda\kappa)^2}{2}\right]\|g\|^2.
\]

A positive bracket yields descent for g≠0. For ReLU this needs a suitable smooth segment/fixed activation region; no global ReLU smoothness is asserted.

Implementation must evaluate finite root loss: obtain a nonincreasing root-only baseline on a frozen finite grid including zero; test bounded correction scales; accept only finite root loss≤baseline+declared numerical tolerance, otherwise retain baseline. This guarantees the measured finite comparison by construction, not population risk. Every trial starts from the same original parameter snapshot; all actual costs are counted.

Projection/root guards are historical ingredients. The experimental mutation is the same-state policy+value target-difference gradient with norm control and explicit root baseline. It is not advertised as a newly discovered projection theorem.

## Focused C-stage verification, after R10

1. NN7 D4 canonical/transform/inverse correctness for board, player, policy and mask; track stabilizer duplicates.
2. Family split before augmentation; zero retained train/validation orbit overlap; explicit empty/small validation behavior and exclusion counts.
3. Native weighted aggregation gradient identity, differing value labels and action-id alias aggregation.
4. Signed correction analytic gradient versus autograd; equal targets yield zero; wrong-state pairing rejected.
5. Projection sign, norm cap, zero-root/empty-aux/nonfinite cases and finite root fallback/rollback.
6. Same init hashes, fixed48 slots, final serialization/readback and actual post-play model identity/callbacks.
7. NN7 intentional no-history encoding stays separate from full native history encoding.

Receipts retain source/teacher/model hashes, raw row/game identity, opening/history group, player/perspective, physical/input/orbit keys, weights/targets, split exclusions, sample/update counts, BN-buffer identity, actual trial costs, saved and played model SHA, and terminal/censored/void/error outcome classes.

Positive transition: parent integrates R-stage results, freezes the mutation and budget at R10, and signals C implementation. Required labels/runtime exist. The learning and playing-strength benefits remain claims for actual matched training and post-play.
