# Origin90 C9 independent review

Status: **closed, one finite independent C9 pass**. Source/contracts, SMOKE, LIVE, TRAIN, CAL, TEST, ARENA raw shards and final aggregation were inspected. No outstanding BLOCK_NOW finding remains within the assigned Origin90 criteria. Three confirmed diagnostic/contract defects were repaired and selectively rechecked in this same pass.

Primary verdict: **computationally verified only in the stated range**. Compact scientific parity and the exact deterministic dual PDL are supported on the recorded finite inputs, with a source-level output-only argument. A learned-policy improvement, general population noninferiority, and prospective family-acquisition optimality are not established by this experiment.

Reviewer: fresh read-only subagent `review90`, not an author of the reviewed implementation. No child reviewers, repository edits, neural data generation, git operations or remote publication were performed by this reviewer. This local report is for parent integration.

## Reviewed identity and contract

- Repository: `/home/cosmosapjw/quantum/research/quartz_origin77_context_20261129` on device `edd1b263-56a0-4391-8a2a-677dd00eabf5`.
- Branch: `research/quartz-origin90-occupancy-20261130`; parent `3b038d62b2785a3a203a9dbda1fabd716693e46b`; first reviewed C05 commit `7fffdcbdccbafc7c5ec7012f96e807358e811c7a`; pre-test model commit `922e7733c3b5a20f5ef398ba3d50ff4572b82128`.
- Contracts: `CONTRACT90.md`, `THEORY90.md`, `DERIVATION90.md`, `DESIGN90.md`, `IMPLEMENT90.md`; later targeted corrections in `POLICY_CORRECTION90.md`.
- Changed surfaces: `src/mcts_server/k47_nn.rs`, `bridge90.py`, `common90.py`, `collect90.py`, `policy90.py`, `fit90.py`, `live90.py`, `model90_test.py`, and `arena90.py`. Read the relevant frozen `bridge89.py`, `selector89.py`, `early87.py`, `history_bridge82.py` and family canonicalization to check interface obligations.
- Skills read: PhysMath Research Loop 1.3.0 policy integration and selected C9 definition; Mathbox computation-audit/checklist and proof-audit. This is one scope-bounded review, not a review of the entire historical toolchain.

The scientific claim is finite: at frozen checkpoints/opponent/root-reset conventions, compact transport preserves decisions and physical evaluator accounting; paired FULL_G continuations at every GEOM own-turn state reconstruct the deterministic signed-payoff/cost difference; the rescue model is fitted from TRAIN and selected using CAL, with untouched TEST/ARENA needed for empirical policy claims.

The stochastic PDL theorem is an expectation identity. The exact integer per-game assertion additionally uses deterministic transitions/evaluation and root-reset equivalence. Family-weighted generalized posterior uncertainty is conditional on its finite model, not a population noninferiority guarantee.

## Criterion matrix at current review boundary

| Criterion | Current verdict | Evidence and consequence |
|---|---|---|
| Compact/default scientific parity | Confirmed on source, 50 LIVE roots and all 384 matched arena games | Native diff only suppresses output construction for accepted native GEOM decisions and final partial/allocation payload. Native stopping/evaluation arithmetic is unchanged. Independently checked complete-game GEOM/native/compact history, action/cap, cache receipt, physical calls and native paths/decisions equality. |
| Same physical NN, history, cache, fallback/proof | Confirmed in inspected source and finite evidence | Native per-root cache reset remains at `k47_nn.rs:824`; compact uses the same evaluator callback. Full cache keys/hit indices/counts remain. Synthetic protocol evidence covers all-fallback stages 0/1/2/4, accepted native, sparse fallback, certificate, partial proof, and four invalid requests. |
| Every GEOM own turn represented in dual PDL | Confirmed for SMOKE/TRAIN/CAL/TEST | Independently reconstructed coverage and integer deltas from hash-checked raw shards. TRAIN 269 own turns = 72 roots + 197 exact-zero records; CAL 131 = 35 + 96; TEST 249 = 63 + 186. No missing or duplicate own-turn history. |
| Terminal paired continuation cost/sign | Confirmed for inspected finalized shards | Recomputed every stored payoff/cost contrast from terminal continuation and first-choice receipts; checked actor payoff, own-call sums, total-call sums and `score2=1+payoff`. Same-move extra cost is preserved. |
| On-policy labels and family weight | Confirmed in implementation and split evidence | GEOM continuation used for single-rescue training; FULL_G continuation used for dual identity. Each opening family has total likelihood weight 1 over eligible roots. Full repeated-policy benefit remains an arena question. |
| Split integrity/no TEST leakage | Confirmed for inspected fit path and final lock binding | `load_rows` rejects any split except TRAIN/CAL. Family OOF and new-candidate fit use TRAIN; selection uses CAL. Historical outcomes enter proposal priorities only. Canonicalized 104 new families are unique and disjoint from all 5,041 locked historical families. MODEL90 was preserved in C07F; final ARENA lock binds its same hash and corrected policy. |
| Robustness/EVSI interpretation | Confirmed after targeted repairs within stated scope | Cantelli uses posterior mean variance; KL is predictive distributional sensitivity. Invalid mixture-update EVSI was withdrawn. JOINT EVSI is an exact hypothetical categorical-update primitive; actual whole-family acquisition remains a heuristic retained-data replay. |
| Score factor 2 and final bootstrap | Confirmed in source, raw point reconstruction and final aggregate comparison | `score2=1+Y`, so score difference is `deltaY/2` and priced utility is `2*deltaScore-.01*deltaOwnNN`. Bootstrap resamples the 64 opening families, keeping all three checkpoints and both seats together; no alias is used as another family. Final utility code uses the required factor 2. |

## Findings and disposition

### F1 — Mixture EVSI exposed without the corresponding update kernel

- Object: original `policy90.py:56–67,115–118`.
- Finding: **confirmed**, scientific diagnostic error; **FIX_SOON**, not a collection/deployment blocker. ADD/SHRINK are mixtures of Dirichlet-mean models, but the original EVSI calculation used one `A=min(A_i)` update as if the mixture were a single Dirichlet. This is not the posterior update of the declared mixture.
- Impact: reported mixture EVSI had no established meaning. Live gate gain/mean/Cantelli/KL did not depend on this value; the actual acquisition replay uses JOINT, so its ordering was unaffected.
- Minimal repair: return unavailable for mixture EVSI unless a mixture update is explicitly derived, and test that scope.
- Disposition: **closed** after inspecting the repaired source: `evsi=None` for mixture models, an explicit unresolved scope string, and targeted assertion in `model90_test.py`. `MODEL_TEST90.log` records the parent's passing regression. No rerun of frozen-label collection is needed.

### F2 — Retained mass versus collection-call cap contract mismatch

- Object: original `CONTRACT90.md:13` versus `fit90.py:45–72`.
- Finding: **confirmed**, contract/representation mismatch; **FIX_SOON**.
- Evidence: acquisition replay caps the sum of retained root `collection_nn` receipts at half the total, greedily skipping families that do not fit. It does not constrain an equal retained likelihood mass across strategies.
- Impact: the original equal-mass description overstated what the comparison controls. These are retained-data strategies with a common measured-call cap, not fresh online acquisition experiments.
- Minimal repair: document the actual cap, variable retained family mass, post hoc known cost and replay scope; do not claim exact prospective family acquisition value.
- Disposition: **closed** for the contract mismatch. Revised contract and `POLICY_CORRECTION90.md` explicitly state fixed measured collection-call cap and variable family mass. The actual fit records calls 21,773 / 21,446 / 21,873 under a common 21,907 cap for FIRST / ENTROPY / EVSI. Each happened to retain six families, with 36 / 30 / 32 roots. All three CAL net results are zero; no acquisition benefit is established.

### F3 — No-data uncertainty did not match the declared neutral prior

- Object: original `policy90.py:137–138`.
- Finding: **confirmed**, diagnostic inconsistency; **FIX_SOON**. Parent also identified it while applying F1.
- Evidence: neutral support {-2,0,2} has masses {.25,.5,.25}, A=1, mean 0, predictive second moment 2 and Dirichlet-mean variance 1. Original uncertainty was 0, while EVSI .25 was the neutral-prior value.
- Impact: no-data uncertainty was misleading; stopping behavior remained gain=0.
- Minimal repair: report standard deviation 1 (or explicitly unavailable), preserving the stop decision.
- Disposition: **closed** after source inspection: uncertainty is 1 and gain remains 0.

### Scope note — A full family is not one categorical local-cell observation

- Object: repaired `policy90.py` EVSI scope string and `fit90.py:45–72`.
- Verdict: **confirmed limitation**, nonblocking claim scope.
- Evidence: fitting spreads a family's total unit mass over multiple dependent roots/stages/cells, whereas the EVSI formula updates one local categorical mean by unit mass. Ranking a family by average root EVSI is a designed acquisition heuristic; it is not the exact posterior expected gain after observing that entire family's joint data.
- Minimal handling: call it a hypothetical categorical-update EVSI primitive used in retained-data family ranking. No broader model or collection repair is required for the contract's existing primitive claim.
- Disposition: **closed as a wording/scope issue**. Final frozen policy says `one modeled unit-mass categorical update; family-ranking surrogate`; THEORY90 and DERIVATION90 also distinguish the two uses. Final policy bytes match the pre-test C07F commit.

### Scope note — CAL quantities are root-conditional, not complete-policy utility

- Object: `policy90.py:160–170`, current `MODEL90.json`.
- Verdict: **confirmed limitation**, nonblocking interpretation.
- Evidence: 14/16 TRAIN and 6/8 CAL families contain eligible roots. `metrics` averages root contrasts within those families, rather than summing gamewise advantages or inserting the all-proof families as zero-value games. The returned family counts make this visible.
- Impact: these CAL values select a surrogate; they cannot by themselves establish average complete-game benefit. Independent arena evaluation is the contract's empirical check.
- Minimal handling: use the recorded root/family denominators and distinguish from arena payoff/cost estimates.

## Checks and observed results

1. Read native diff against parent. The moved `targets`/`pair_ok` construction reads immutable edge/bound data and is used only in snapshots. Fallback snapshots retain complete fields; proof selection remains before compaction. Output marker is opt-in and rejected without a native GEOM request.
2. Read `LIVE90` and its comparator. It compares canonical complete root receipts against the frozen binary, compact projection, and Python E13. Recorded 50 roots: 29 CAP, 12 CERTIFICATE, 9 PARTIAL47, with 148 total physical calls across the four evaluations. Full response bytes 372,231, compact 172,197. This supports tested byte reduction and root parity, not a CPU speed claim.
3. Read protocol green evidence and its code. Six synthetic cases cover native/fallback/proof branches. All-fallback continue executes stages 0/1/2/4 and five evaluator calls. Four invalid compact requests are rejected before any evaluator/callback.
4. Independently recomputed SMOKE from hash-checked raw gzip: two episodes, each three own turns = one labeled root + two exact zeros; each integer telescope is 0. This is a plumbing case with no demonstrated nonzero advantage.
5. Independently recomputed TRAIN and CAL raw shards. All stored contrasts and exact PDL totals agree. Four TRAIN episode totals are -4; two CAL totals are -3 and -4; other totals are zero. Among FULL_G contrasts there are two TRAIN and one CAL same-action extra-cost instances, so that risk is exercised by real data.
6. Independently reconstructed D4 plus within-color opening family canonicalization and checked all historical plan hashes. Found 5,041 historical families, 104 unique fresh families, zero overlap, matching every stored new family identifier.
7. Inspected corrected model selection. Removing the mandatory C0 sensitivity gate is consistent with the proved continuation-mismatch counterexample; the policy correction is recorded before first fit and holdout. Both new and legacy criteria select GEOM on these CAL data. No claim of improved learned policy follows.
8. Independently checked final TEST raw shards: 96 episodes, 249 own turns = 63 labeled roots + 186 zeros; all per-mode stored contrasts and dual integer totals exact. The four nonzero episode totals are -2, -1, -4 and -4. A separate coordinate-based four-in-a-row checker, reconstructed from the actual 7x7/4 game rule, verified all 828 terminal games/continuations and 4,804 move receipts without calling the original outcome function. The game/continuation call sum is 40,643; adding the 3,676 root-program calls yields the locked 44,319 physical total.
9. Independently checked all 5,376 final ARENA games and 30,604 move receipts, using the same separate terminal checker, legal history reconstruction, cache-key/hit recomputation, actor perspective and score2 relation. Total physical calls 246,230 agrees with ARENA_LOCK. There are exactly 384 paired episodes in 64 families, six checkpoint/seat combinations per family. All 384 GEOM/native/compact complete-game histories, scores, own NN totals, root action/cap/cache receipts, native decisions and native paths agree exactly.
10. Timing scope is own-turn execution. `game_vector` sums only the designated player's root CPU/wall/response bytes. These are measured own-turn/root costs per game, not complete match elapsed time including B32. Whole Rust-process allocation profiling excludes Torch and replays recorded real-NN replies; repeated roots are not independent new NN evaluations.

### Independently reconstructed arena totals

Each arm has 384 games. Signed payoff sums are shown separately from score; the utility column is the exact total difference `deltaY - .01*deltaOwnNN` relative to GEOM.

| Arm | Signed payoff sum | Score | Own NN | Utility difference vs GEOM |
|---|---:|---:|---:|---:|
| GEOM | 274 | 0.8567708333333334 | 350 | 0 |
| NATIVE_GEOM | 274 | 0.8567708333333334 | 350 | 0 |
| COMPACT_GEOM | 274 | 0.8567708333333334 | 350 | 0 |
| KX5 | 280 | 0.8645833333333334 | 1,585 | -6.35 |
| FULL_G | 286 | 0.8723958333333334 | 552 | +9.98 |
| M90_3 | 246 | 0.8203125 | 4,196 | -66.46 |
| GAUSS | 284 | 0.8697916666666666 | 810 | +5.40 |

JOINT, ADD, SHRINK, CANTELLI, KL, NOINFO and EVOLVED each have the same recorded payoff sum, score, own NN and zero utility difference as GEOM. Aggregate equality alone does not establish that every learned trajectory is identical; the explicit full-history parity check above concerns GEOM/native/compact. The parent analyzer separately counts rescue activations.

Raw own-turn CPU sums are 2,055,692,439 ns (GEOM), 1,539,940,169 ns (native), and 1,348,931,957 ns (compact). Corresponding response bytes are 4,909,550 / 3,949,770 / 1,948,835. These point totals agree with final AUDIT90; they are observations on this finite panel.

### Final aggregate/statistical interpretation check

The final analyzer's score, own calls/moves, per-game CPU/wall and byte totals match the independent raw reconstruction for all seven distinct result patterns above. Its remaining arms repeat the GEOM payoff/call result. All source hashes in final AUDIT90 match current files. MODEL90, policy90 and fit90 are byte-identical to their C07F commit versions; the post-holdout additions affect the analyzer and explanatory documents only.

- Compact versus native: own-turn CPU saving 0.12403612545806664, reported paired-family 95% percentile interval [0.07650880291248655, 0.18760949251830128]; wire saving 0.506595320740195. Score/call differences are exactly zero. Compact versus Python GEOM CPU saving is 0.3438065289298855, interval [0.2731327136996623, 0.4136294812880055].
- FULL_G versus GEOM: score difference 0.015625, interval [0.00520833333333337, 0.02864583333333337]. Priced utility is exactly `9.98/384 = 0.025989583333333333` per game, interval [0.004973307291666524, 0.05187630208333341]. The reported empirical-family Bayesian-bootstrap positive-utility fraction is 0.99875.
- GAUSS versus GEOM: priced utility is `5.40/384 = 0.0140625` per game, interval [-0.011146484375000001, 0.040886067708333265], which includes zero. This does not establish a positive priced-utility effect at that interval level.
- The final analyzer records 57 FULL_G rescue roots and 116 GAUSS rescue roots, with none for the newly fitted categorical/context/robust arms. Current CAL selection remains GEOM; these comparator outcomes did not change the selected model.

The independent review recomputed the point quantities and inspected the family bootstrap implementation. The intervals/probability fractions above are the parent's executed analyzer outputs, not a second independently implemented bootstrap. They are **marginal, unadjusted for multiplicity** across an exploratory panel of 14 arms. The Bayesian bootstrap is conditional on the 64 observed opening families, with the three frozen evaluators and both seats clustered within each family. It is not a population guarantee. FULL_G's descriptive advantage is useful evidence, but it is not proof that the new TRAIN/CAL rescue learner improved on GEOM.

## Provenance observed

- Binary90: `c703940728ad620ca6d94d4b7df1b5e7abda3c1540297c5c70590a9cb1e89372`.
- Frozen89 binary: `1928065d0dc1afd5f999928d13be71558ba81c112dd58947371016a558b72d63`.
- PLAN90: `5d37c7473f4a6996b524793d04b6a43aeb000a584c556f57fa355ba1c8956f04`.
- GA90: `88914d30ec857c1b266d9f0b8b80062549d8dd9abf230c2898f5a1676bbe0918`.
- Collector: `a6e695676b6f392d439414049f34c1aa3d678b1d55ea4dbf667aa634bd962641`.
- Common: `e4c4187cd68a115b9415c823cfb5008b58f1c44e14f6098761a881a568a18aba`.
- Bridge: `a439cfb23c87d6b3ec7ac938ec8b872b29448c8c5dc5d74137581213ac22f72c`.
- TRAIN lock after completion: `5ea69547f7d46d7da0cfa2fcde3d6ee7005a39108535649a2c31ded94d669a9b`.
- CAL lock after completion: `a5a7fb470a3840bb775584538b2ce3880816a563a0b68e126ab169f293732ee6`.
- Corrected fit at first actual model: `badb6d8e5d9b92c0694e59c89ec0e53d9463866bd771c1db429997b8e70c7179`.
- Corrected policy at first actual model: `bcefe445febb654e5055c060bd5083785a6529bc13cb72828d2a65adaa1fdb13`.
- Final policy, including the clarified EVSI scope, frozen in C07F: `127d596a0b9a16b623b0fdb3fbffaf8e60b8dfe95a70a07d5da510707673769c`.
- Frozen MODEL90 bound by final arena: `cb7aa8a559a3bf9944c1b1af3fee714dc0138a48e2bb99f300eb613e82e0a14d`.
- Final TEST lock: `bc44215feb11e8bebaecadd1045f60d0ab385e944494f9db3d161f78937d95af`.
- Final ARENA lock: `d52f15083edeab9ed8c574175b73350cdf26d3e54eb11218a0ecfd528f18cfb7`.
- Final AUDIT90: `69e0da22d07c02d9646812e757d4220706de8816045b0f3925804a00fcf4b85e`.
- Final audit90.py: `58e2c63f09a1ce52a87563a40b866d227b59b2bf5302d1eb93db7bfa56824e30`.
- Final THEORY90: `a5ef0ecf43d252ceee87ce1718972d2ea0e9f06ca190b032ef0ce8961abd451a`.
- Final DERIVATION90: `6976ebf54a66a2fc62800db58a42e3695f90efc75d1f781032fdd8f41cc284c6`.
- Final CONTRACT90: `29faebd0af80a235bb5b3201c6319cc77883b9b4729a38a30334147142bc0a45`.
- Reviewer read-only reconstruction runtime: host Python 3.12.3, GCC 13.3.0 build. Invoked bounded inline `python3` scripts under the repository root, reading locked JSON/gzip and printing checks only; no inference or output overwrite. Remote tool executions returned successful completion.

## Final claim disposition and boundary

- **Confirmed:** finite compact parity, native fallback/proof preservation on tested branches, same physical call accounting and exact deterministic dual PDL on all 240 TRAIN/CAL/TEST episodes (plus SMOKE), split integrity, per-family weighting, pre-test model identity, score normalization, and final point aggregation.
- **Rejected:** treating mixture EVSI as a derived single-Dirichlet value; treating this replay as equal retained-mass acquisition; treating no-data prior uncertainty as zero. All three defects are now closed by the documented repairs.
- **Inconclusive / not established:** general learned-policy improvement, calibrated unseen cost tails, exact prospective whole-family EVSI, population noninferiority or universal speedup. These are limitations of the admitted claim, not blockers for the completed finite experiment.
- **No new experiment or review cycle is required** by the inspected source/data findings. Proceed to C10 with the stated outcomes, repaired claim scope and durable artifacts.

Supplemental Rapfi boundary: at the parent's/native worker's invitation, read `audit_rapfi90.py`'s source/lock/statistics surface during this same pass. The code clusters both seats within each of 64 families, uses score2/2 and ratios of own-call aggregates, binds frozen C07F plan/runner/model, and explicitly states that per-leaf cache-key evidence is absent. No defect was found on that small surface. After its final artifact became available, independently hash-checked the two raw shards and recomputed every arm's score, own NN, own turns, total NN, history reconstruction and two-seat family counts. All raw point aggregates match RAPFI_AUDIT90:

| Rapfi arm | Games | Score2 sum | Own NN | Own turns | Total NN |
|---|---:|---:|---:|---:|---:|
| Q96 | 128 | 124 | 90,732 | 1,608 | 240,243 |
| Q64 | 128 | 122 | 65,705 | 1,659 | 219,935 |
| ADAPT | 128 | 125 | 72,757 | 1,720 | 234,362 |

The inspected paired-family analyzer gives Q64 score difference -0.0078125 with interval [-0.06640625, 0.04296875] and NN-per-move saving 0.2980961995341246 with interval [0.21180487697159253, 0.3749264514138717]. ADAPT has score difference 0.00390625 with interval [-0.05078125, 0.0546875] and saving 0.250326953183872 with interval [0.160381804468911, 0.336894721443956]. Thus neither comparator establishes the specified joint score noninferiority margin -0.05 and at least 30% NN-per-move saving. The conditional empirical-family Bayesian-bootstrap joint fractions are 0.448 and 0.11175, respectively. This is an unresolved target at this sample size, not a general impossibility claim.

Rapfi proof/wave-budget execution remains the separately performed native worker audit using the frozen auditor; this reviewer independently checked the new source/statistical surface and raw aggregate mapping, not every historical proof implementation. No per-leaf cache-key verification is claimed. Final RAPFI_AUDIT90 SHA256: `5308e40625ea5b75eb3761b07b82de8b5e2f074a7988be2b0a1d3043f58cb396`; audit source: `b4c6931beb871bc4813a3d54d64c34eeb4c2aad87e80b1dcbc2a141bb1f8212c`; raw lock: `cf2d6c0d3b1e8d74712e981d74332bd7655169a80c678d946f86937ec46e2f73`.

The parent reports the completed result artifacts committed in C08 `9970f884b0e3f6106709c3d99179d2318a7128b1`; the exact reviewed file identities are listed above. This independent C9 report is now ready for parent integration and C10 closeout.
