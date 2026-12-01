# Origin102 source map and historical drift — R01–R03

Base commit: 2188cb28e1c8f15d422b67bcc34aeef3bbedbdb3.
Source and existing raw identities: SOURCE_MAP_CHECKS102.json.
Skill context used: physmath-research-loop 1.3.0 SKILL.md, THEORY_LOOP.md R01–R03, POLICY_INTEGRATION.md, SUBAGENT_MODE.md. Work boundary: source/history inspection and deterministic analysis of preserved Origin101 evidence only. No production edit, build, fit, new game, or evaluator call.

## 1. Defect and smallest constructive correction

Object: Origin101 frozen all-safe paid readout. Observed defect for the next scientific question: it cannot request new evidence; it is evaluated only once GEOM decides to stop. Impact: its successful native implementation does not identify whether prediction error or joint interaction helps control information purchase. Correction: add one explicit bounded information-action protocol over the same resident root and evaluator/cache, then compare prior-only, paid-pair, additive prediction-error, and joint readout at common purchased observations.

This is not a no-go result for cognitive controllers. It is a precise separation of the current implemented readout from the unimplemented next purchase policy.

## 2. Exact substrate and ownership boundaries

| Object | Current function/path | Consequence for Origin102 |
|---|---|---|
| External fixed evaluator | k47_nn.rs External::eval, lines35–61 | Validates board/side/legal prior/value; tracks physical calls separately from logical requests. |
| Cache | ExactCache54, key at lines25–38 | Identity is (black bits,white bits,side,legal vector,recent search suffix); reuse same object inside request. |
| Persistent search | Node::child / Node::visit_path, lines84–129 | Forced root choice can reuse existing child; interior remains ordinary PUCT. Root backup uses -child_return. |
| Proof bypass | origin65_inner lines854–864 | Preserve certificate/partial-proof results and 0-eval exits before new information action. |
| Root initialization | lines865–870 | A new Node and cache are created per request; they persist within that request only. Two separate root calls would repay work. |
| Safe pool | lines868–869 | Uses proven upper bound > -1; if all excluded, restores all. Pair proposal should require distinct safe unresolved actions. |
| Prefix decisions | lines877–1009 | Stages0,1,2,4; between them current selector is safe PUCT origin65_index(mode3). It need not visit distinct root actions. |
| Existing frozen readout | readout101::select called at lines885–920 | Only after GEOM go==0. Reply validates go against GEOM. Cannot be reused as a purchase gate without an explicit new behavior. |
| Older forced pair | Origin76Choice.pair86 at lines1043–1094 | Requires mandatory4 prefix visits, visits==7, then one f and up to two b visits with continuation callbacks. Useful implementation ancestor, unsuitable for cheap k0→2 pairing as-is. |
| Generic/Rapfi resident pair | four_axis.rs resident_pair101 lines980–1060 | Already supports paired forced batches, fixed bound guard, separate guard/readout delta, cache/tree reuse, exact nonpair invariants in audit mode. |

Current NN API request:
research_gomoku7_origin76, cap16, quartz=true, cache=true, allocation3, history_encoding=true, prefix87=true, geom89_seed in{41,101,211}, compact90=true, optional readout101_id in{0,1,2}. Readout IDs map to PAID_PRIOR, PC_ADD, PC_JOINT. The exposed cap16 does not imply16 visits: prefix path itself reaches at most4.

Current callback readout101_choice accepts base,go,move. For native GEOM decisions it rejects a go inconsistent with GEOM. Consequently changing only Python Controller.__call__ cannot create a valid paid pair in the current native endpoint.

## 3. Why Origin101 stopped at0/1: direct raw read

map_checks102.py read the three frozen NN101 gzip files and bound their SHA256 identities. Command exited0 in0.12s; no evaluator was called.

-154 candidate active roots,163 stage snapshots.
-145 stopped at0;9 stopped at1. No stopped root has >1 observed root edge.
-All154 had >=2 distinct safe unresolved legal actions at their initial snapshot.
-The old pair_ok flag was false at k0 for all154, because it requires visited incumbent plus both visited/unvisited target types.
-All154 observed stopping gains from geom89 were negative, range[-0.012994935860506675,-0.00044673322070136023].
-The9 continuation gains were positive, range[0.00010043909388088468,0.0015300798041564024].
-PAID_PRIOR:48 stop0 +3 stop1; PC_ADD:48+3; PC_JOINT:49+3.

Therefore the lack of multi-edge observations is not caused by an absence of legal pairs. The frozen GEOM compute-value gate stopped before those observations were acquired. Prospective family generation can use predeclared structural eligibility without selecting families by candidate wins.

The failed first read used D101/evidence, but raw receipts live under RUN101/evidence. That path error was diagnosed and corrected once; no input was changed and it was not a scientific failure.

## 4. Feature and belief semantics

neural100.py and readout101.rs implement the same local state:
[p_a, n_a/sum n, 1(n_a>0), clamp(w_a/n_a), lower,upper, six normalized geometry values].
At n_a=0 the local q is0 before proof-bound clamp and the observed indicator is0.

The auxiliary24-dimensional regression is trained on FIRST backed-up returns with n==1, using initial k0 features. It predicts an observed NN backup, not terminal utility. fit_neural100.py lines100–115:
P=(2I+X^T W X)^-1, coef=P X^T W y,
residual_variance=(1+sum W r²+2||coef||²)/(2+sum W).
Weights give each training family equal total influence.

Current aux mean is clip(x0*coef,-1,1), and stored sigma²=(x0 P x0)*residual_variance. This sigma is posterior-mean uncertainty under the working regression. The predictive observation variance requires the residual term as well; treating it as complete return noise would change the model.

PC_ADD adds initial mu,sigma,current residual,residual²,observed*mu.
Residual is current mean backed return minus INITIAL predicted first-return mean when observed, otherwise0.
PC_JOINT adds:
mu*p, mu*prior_entropy, mu*g1, mu*g4,
residual*p, residual*prior_entropy, residual*JS,
residual*g1, residual*g4, observed*mu*q.
Thus actual two-edge observations activate two residuals and a nontrivial visit-distribution divergence; sequential revisit changes both the current backup and residual, while initial prediction remains fixed.

The terminal-payoff/future-own-cost readout is a separate stage-specific Bayesian working regression, fit on pairwise label differences. Its projected LCB uses beta=M(1,-.16) and rho=v^T S_gate v. It does not make first-return information value equal to final-game utility.

Origin100 fits stage0 out-of-family decision checks; stage2/4 heads exist. New forced-root allocation may shift their observation distribution, so stage2/4 fresh rollout outcomes and calibration diagnostics are needed. No assumption that MCTS visits are IID follows from these coefficients.

## 5. Proposed minimal runnable contract

Add a new opt-in information102 path to origin65_inner rather than changing frozen readout101 semantics.

1. Validate request/controller incompatibilities before evaluator calls; preserve existing proof bypass.
2. Expand root exactly once, emit k0 snapshot and initial model inputs.
3. Callback returns either STOP(move) or a bounded batch of two distinct safe unresolved root actions.
4. Validate entire batch before performing it; no partially executed invalid batch.
5. For each root action, use existing Node::child and child.visit_path, back up -v, increment that root edge and append actual path/call/cache receipts.
6. Emit k2, and optionally one further legal pair batch to k4; stop at the declared maximum. Reusing the same two arms tests deeper evidence; using another safe pair tests allocation, so these must be separately declared policies.
7. Readout may use all safe actions; preserve proof-safe validation and incumbent tie convention.
8. Receipt binds initial/current snapshots, requested batch, executed path, per-batch logical/physical calls, chosen action, and why buying/stopping occurred.

Actual root visits can return terminal values or hit cache, so batch length is not the physical NN-call count. Cost computation must consume observed or appropriately predicted physical calls. A full k0→2 pair usually costs root1+2 additional leaves, but terminal/cache exceptions are part of correctness.

Meaningful checks: old binary rejects new field before eval; invalid/duplicate/unsafe batch rejected before mutation; two selected root edges advance as specified and all others stay fixed; sign and terminal branches; same evaluator features/cache keys; reference Python formula against saved snapshots; actual k2/k4 end-to-end coverage and no forced replay counted as new strength.

## 6. Mutation portfolio grounded in retained candidates

The entire13-token Origin101 bank remains available:
ALL,CORE,DIAG_LCB,ENTROPIC,FISH,GUARD_REUSE,HURDLE,INTERACTION,MEAN,NET_LCB,PAID_ALL,PREDCODING,SHORT.
This is a retained operator bank, not evidence that every historical candidate was newly tested in this mapping pass.

- Paid-pair + PAID_ALL/DIAG_LCB: keep the successful all-safe support and robust readout, mutate the information-action schedule. Distinct failure mechanism: observation cost or readout distribution shift.
- Precision/prediction-error controller: retain PREDCODING from the no-increment101 ablation but apply it after actual paid observations; compare with identical pair schedule and prior-only readout. Separately label first-return Bayesian updates vs terminal-utility forecasts.
- Joint interaction after information purchase: retain INTERACTION while holding variables and purchased samples fixed. Test additive vs joint increment. The prior0 increment at mostly unobserved roots remains preserved, not overwritten.
- Guard-preserving retention + compact execution: retain GUARD_REUSE and D50 readout, reduce repeated guard/receipt computation. Origin101 shows same paths with fewer calls but Rapfi CPU overhead; explicit cost repair rather than claims of new playing strength.
- SHORT/ALL horizon mutation: permit one versus two pair batches under the same information-value contract. This activates a horizon gene that the zero-purchase100 experiment explicitly left inactive.
- Robust minimax-surrogate-regret alternative: retain uncertainty geometry but change selection objective separately from behavior-preserving native optimization. No game-tree minimax claim.
- BROAD4 game-conditional allocation: preserve positive Go9 and negative Chess/Hex records as separate proposal evidence; no global averaging of unlike evaluator call costs.

Origin100 NEURAL_MUTATION100 inherited DIAG_LCB from failed MUT0=[HURDLE,DIAG_LCB,FISH] and changed effective features to CORE. Its changed genotype and inherited operator were recorded before outcome fitting. Existing95/97 conditional-buy residual extension left purchases off; repeat only if the new explicit information action removes that specific bottleneck, rather than renaming the same gate.

## 7. Historical drift watchdog

Actual git show bytes were read for three original blobs, checked against ORIGIN_HISTORY101 hashes, and saved under mapper/history_*.md. HISTORY_READ102.json records exact identities and relevant locations.

-15f3a198 docs/QUARTZ_THEORY.md: controller atop PUCT controls score shaping, stopping, and thread distribution; separate QuartzController vs ParallelismController with one-way dependency. Root-only shaping and unchanged evaluator are explicit. The zero-tunable/fixed-constants aspiration is historical and not yet met by current learned working heads.
-3bcaa435 legacy tai-omoknuni-prd.md: thermodynamic/active-inference motivation, entropy monitoring, belief update on surprise, active-inference compute allocation. These motivate measurable predictors and information actions, not proof of a physical or biological mechanism.
-7241ad0c docs/THESIS.md: P1 is expected decision-loss reduction per computation cost; P2 is >=30% nn-evals-per-move reduction with effective-budget-normalized noninferiority against A1_legacy_base; P3 is an emergent double pattern in GM-style statistics; P4 CPU friendliness is engineering admissibility.

A paid-pair controller strengthens the current link to P1 by buying explicit observations and measuring resulting decisions. Model-based information value can be a runtime quantity; the high-budget oracle used to evaluate VOC-tightness under P3 must remain offline. Feeding the evaluation oracle into the controller would be circular.

Protected limits: same-evaluator Quartz-vs-MCTS matches do not establish P2 by themselves; CPU savings alone are not P2. Different checkpoints are family-contained repeats. New NN rule remains7x7 win4. Multi-game scope is explicitly user-authorized. This slice does not implement a new virtual-loss controller. PC_JOINT is not IIT Phi; explicit variable partition/intervention would be needed for that hypothesis.

## 8. Handoff

Ready for parent R03 claim alignment and R04/R05 construction. The production decision remains parent-owned and depends on R06 checks. Owned artifacts are confined to RUN102/mapper. No permission or environment blocker remains for the mapped implementation path.
