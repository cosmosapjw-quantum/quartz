# Origin102: interleaved pair acquisition with a prefix certificate

Status: derived mathematical construction; executable finite checks accompany this note. This is an R02/R04 proposal, not production implementation or a fresh strength experiment.

## Target and context

The existing external-game `resident_pair101` uses a resident tree at one root, buys two forced simulations on incumbent b followed by two on rival r, and reads retained means. It already purchases real information on two branches. Origin102 can make that purchase sequential: use the fixed order b,r,b,r in a full control and omit the last b,r only if the first b,r mathematically settles the full control's recommendation. This gives a falsifiable implementation benefit independent of whether half-retention improves strength.

The separate controller, same evaluator on both sides, fixed legal/proof masks, actual call accounting, and original MCTS are preserved. The target is the recommendation of the explicitly defined full control, not the unknown game-theoretic value.

## Exact-real theorem

Fix one quiescent tree, root, ordered pair (b,r), fixed action bounds [ell_i,u_i] subset [-1,1], old counts n_i>=0, old sums |w_i|<=n_i, and retention delta in [0,1]. All forced returns lie in [-1,1]. Both policies use the same optional initial guard and its decision; conditional on that guard buying, both execute b,r first with identical tree/cache/RNG state. Let x_i be the first added return on each branch. The full control then executes b,r again and obtains y_i in [-1,1]. Define

V_i(y_i)=clamp((delta*w_i+x_i+y_i)/(delta*n_i+2),ell_i,u_i).

The full control chooses r iff V_r>V_b; ties choose b. At the midpoint define

L_i=clamp((delta*w_i+x_i-1)/(delta*n_i+2),ell_i,u_i),
U_i=clamp((delta*w_i+x_i+1)/(delta*n_i+2),ell_i,u_i).

Then:

1. If L_b>=U_r, every possible full continuation recommends b.
2. If L_r>U_b, every possible full continuation recommends r.
3. Otherwise completing the identical second b,r yields exactly the full control result.

Proof: the denominator is strictly positive, affine dependence on y_i is increasing, and clamp is monotone. Hence L_i<=V_i<=U_i. In case 1, V_b>=L_b>=U_r>=V_r, and the tie rule chooses b. In case 2 V_r>=L_r>U_b>=V_b. Case 3 has identical prefix and continuation. No independence, stationarity of returns within the tree, IID sampling, calibration or Bayesian probability is used. The possible dependence between y_b and y_r only makes the rectangular interval conservative.

For implementation a strict margin may be used in both directions, e.g. `L_b > U_r + margin` and `L_r > U_b + margin`. This is less aggressive but preserves the exact-real result. It intentionally leaves ties to the complete path rather than requiring a new tie convention.

## A certificate for the actual stored floating sums

It is better to bound the actual stored-sum computation than to invoke a real-arithmetic theorem as an unqualified floating-point guarantee. Let z_i be the actual finite stored edge sum after the first forced simulation. One further edge update has the form fl(z_i+y_i), with y_i in [-1,1]. Under IEEE round-to-nearest finite basic operations and no reassociation, monotonicity gives

lo_i=fl(z_i-1) <= fl(z_i+y_i) <= fl(z_i+1)=hi_i.

Use the exact full-control readout operation sequence as a monotone function f_i(z):

- delta=1: f_i(z)=clamp(fl(z/(n_i+2)),ell_i,u_i).
- delta=0: f_i(z)=clamp(fl(fl(z-w_i)/2),ell_i,u_i).
- intermediate delta: f_i(z)=clamp(fl(fl(fl(delta*w_i)+fl(z-w_i))/fl(fl(delta*n_i)+2)),ell_i,u_i).

The denominator is fixed, finite and positive; each elementary operation in z is monotone. Therefore [f_i(lo_i),f_i(hi_i)] contains the actual full implementation's readout for every bounded second return. Use the same old w/count and branches as the full implementation. This statement requires validating the actual update/readout operation order, quiescent single-thread execution, finite return bounds and ordinary floating-point semantics; it does not cover fast-math reassociation, concurrent updates, overflow or NaN. Current small counts avoid integer-to-double precision loss. No claim is made for a different arithmetic implementation.

The existing code's delta=1 branch is `new_w/new_n`, delta=0 is `(new_w-old_w)/2`, and intermediate branch is `(delta*old_w+(new_w-old_w))/(delta*old_n+2)`. Bounds should call one shared scalar function, eliminating a second policy authority. The pair's old counts remain the pre-acquisition n_i even at the midpoint.

## Cost and sequential stopping

The full control buys four forced simulations. Conditional on buying the initial pair, the sequential version buys two or four. Thus simulations saved per eligible root equal 2 times the midpoint-certificate indicator. If initial guard skips, both buy zero. The first two simulations must be the same prefix in both policies. All evaluator calls in the omitted suffix are nonnegative, so physical calls cannot increase at that root under the same prefix/cache, and at most two physical calls can be saved. Cache/terminal events can make saved calls zero despite two fewer simulations. CPU can increase due to interval computation/receipt work, so both calls and CPU must be measured.

The root action theorem does not guarantee preserving the internal tree after a skipped suffix. Current generic `search(q)` constructs a fresh MctsEngine on every move (src/bin/quartz_multigame_decomp.rs), so a persistent root tree is not transferred to the next real move. If evaluation is a pure/reset function of state and both policies retain the same move-dependent RNG/seed contract, equal current moves imply equal future states by induction, hence complete trajectory identity. Treat this as a conditional corollary and check it against raw full games; do not assume hidden external-engine state independence from the call count.

## Order is part of the control

The existing order b,b,r,r is not the proposed b,r,b,r. Shared TT or query state can affect returns. For an arbitrary bounded stateful observation stream (0,1,-1,0), the old order gives pair means (0.5,-0.5), while the interleaved order gives (-0.5,0.5). This is an exact counterexample to order-invariance under boundedness alone, not an observation about the current engine. Keep D100 as an old-order reference and make IFULL100 the actual equivalence control for SEQ100.

## Recommended prospective arms

Use D100, H50, IFULL100, SEQ100 against the same evaluator's B32 MCTS. IFULL100 and SEQ100 have delta=1, the identical initial pooled guard, identical b,r,b,r schedule, fixed incumbent/rival selection and tie rule. SEQ100 alone tests the midpoint certificate. D100 vs IFULL100 isolates ordering; H50 vs D100 preserves the learned retention hypothesis. A sequential delta=.5 variant is mathematically available but is not needed in the minimal four-arm experiment, avoiding conflation with the main delta=1 equivalence target.

Predeclare contrasts: SEQ100-IFULL100 for action/cost preservation, IFULL100-D100 for order effects, H50-D100 for retention. There is no global-policy promotion rule from this eight-family pilot. Cognitive prediction-error/precision interventions can remain in the primary NN lane this cycle, while the external lane tests a common exact information-purchase mechanism.

## Required empirical checks

- Old binary does not implement the opt-in new request; record the functional red condition without touching old sources.
- Forced blocks log b,r at stage2 and b,r at stage4; root/edge count changes match, nonpair sums/counts stay fixed, and extra calls match physical evaluator requests.
- Full vs sequential root action equality, including midpoint b certificate, midpoint r certificate, no certificate, ties, proof/sole bypass, zero-visit rival, cache/terminal zero-call suffix and fixed per-action clamps.
- Actual generic games preserve legality, terminal/censor state and finite receipts. Compare matched IFULL100/SEQ100 histories and outcomes; do not cancel unknown continuation payoffs merely from equal censored prefixes.
- Cost timing is serial after strength execution, with calls/simulations/Python/Rust/external CPU and wire bytes reported separately.

## Source map

- `src/bin/quartz_multigame_decomp.rs`: Req/search, cap32 locked generic path, new MctsEngine each root, incumbent/rival ranking, call accounting.
- `src/mcts/four_axis.rs`: resident_pair101, typed old/new pair statistics, forced blocks, bounded deltas, existing arithmetic branches, audit-only all-edge checks.
- `docs/research/quartz_origin101_native_20261201/multi101.py`: request, Quartz.query, inspect, play, worker, run.
- `docs/research/quartz_origin100_divergent_20261201/multi100.py`: fixed Fish/GnuReset100/MoHex/Evaluator and terminal_status; preserve these evaluator functions and assets.
- `docs/research/quartz_multigame_decomp_20261130/bridge.py`: Stockfish ucinewgame/isready, go nodes24, tanh mapping; no stronger engine substitution.
- `docs/research/quartz_origin101_native_20261201/audit_multi101.py`: paired family analysis, selfmirror cancellation, censor bounds and common Dirichlet draws.

## Skill context used

physmath-research-loop1.3.0 SKILL and R02/R04 of THEORY_LOOP, POLICY_INTEGRATION, inherited scoped work packet. Original and alternative routes are retained; the finite counterexample only rules out an unjustified order-equivalence assumption. This note and its computations own RUN/multigame only. No production changes, new games, model fitting, Git publication or deletion were performed by this work packet.
