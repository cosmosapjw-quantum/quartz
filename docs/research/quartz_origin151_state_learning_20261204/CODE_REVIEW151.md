# Origin151 C09 independent change and scientific-integrity review

## Verdict

**Caution — no unresolved P0/P1 implementation blocker found for the frozen exploratory campaign.**

**Review Gate: PASS for the inspected implementation and bounded claim scope.** This is not a performance-promotion decision and is not C10 completion. The mandatory final cumulative-backup restore/readback remains a C10 obligation.

Reviewer: native subagent `/root/code_review151`. Review completed against the observed source state at **2026-12-04 10:28:12 UTC**. This was one bounded independent source/receipt review, with no child reviewers. Separate-agent review is not an independent experimental replication.

## Scope and authority

- Repository: `/home/cosmosapjw/quantum/research/quartz_origin151_state_learning_20261204`.
- Document directory D: `docs/research/quartz_origin151_state_learning_20261204`.
- Run directory RUN: `/home/cosmosapjw/quantum/research/quartz_origin151_state_learning_run_20261204`.
- Base commit: `54bc86f45301bb51baab0101cfe648b3dd132d5e`.
- Observed current/published HEAD: `e1dec735c4a7985c1680126a7fa0780798706bc6`.
- Binary SHA256: `42349b37a0659784408d5939421655b3ac663dbbcd142572e266fa5ec3db4d53`.
- Specification: D/R10.md with the prospective C05 S5→S5R/552-game amendment and C06 support-expansion clarification. R10 SHA256 is `04178695d65471cac271719320aa3efe0c1b070aa2276beed83626a893ee5a73`; C05 is `daaa4465f2622168ff52fbcad46ce4147ea5508ce10570278b211a4e3aaf4d25`; C06 is `8dc3c35c108f500a9578c27e95c39bb521c1955c36d3958e080100c42a70121c`.
- Applied Keystone change-review, its installed review/checkpoint gates, and PhysMath Research Loop 1.3 C09/policy integration. The latter's finite-review and selective-recheck boundary controls this handoff.
- Uncommitted reviewed code: D/analyze_learning151.py, D/audit_external151.py, D/inspect_openings151.py. Untracked completed analysis/exposure artifacts appeared while external execution finished; their existence was not treated as committed publication.
- Read-only confirmation: no project source, model, raw receipt, branch, commit, backup, or publication was modified. Only this audit and its companion JSON in RUN/staging were written. No new training, game, engine search, build, deletion, commit, or push was performed.

## Findings

### P0

None.

### P1

None.

### P2 — nonblocking runtime and scientific coverage limit

**Three MoHex executions ended with SIGSEGV; the Hex external paired panel is incomplete as scored evidence.**

- Evidence: RUN/external151/hex5_first_baseline.json, hex5_second_baseline.json, and hex5_second_candidate.json each report `EXECUTION_FAILED`, external return code `-11`, and an EOF during `genmove`. The remaining Hex candidate-first game reached native/OpenSpiel terminal agreement. The completed external summary contains all 68 planned receipts: 17 ply-censored, three execution failures, and 48 scored terminals.
- Runtime path: D/external151.py:387–412 preserves the exception, process exit codes, pending-query state, completed NN work and raw engine logs. D/audit_external151.py:77–84 checks WDL source/perspective and requires nonterminal failures/censors to remain unscored.
- Impact: this is **runtime/engine coverage**, not evidence that QUARTZ lost those three games and not an established QUARTZ implementation fault. It prevents a complete paired-color Hex strength comparison.
- Spec axis: R10 permits bounded execution failures provided they are attempted and separately retained. All 68 cells were attempted; this is not an unattempted-route spec miss.
- Minimal action: retain these three original failures and report Hex's one resolved / three unresolved cells. Do not replace them with forfeits or describe all 68 as resolved outcomes. No full rerun is required for C10. A future MoHex repair needs a diagnosed runtime change before another run.
- Tests: no QUARTZ source regression is required by the evidence currently available; a future engine-specific repair should replay the failing fixed opening in isolation.

### P3 — nonblocking numerical qualification

**The projection inequalities are mathematical identities up to float32 arithmetic, while the actual safeguard is the measured finite root-loss comparison.**

- Evidence: D/train151.py:165–170 invokes scripts/p2/learning151.py:113–198 using the pointwise float32 native model. The independently read 1,920 nonempty LC step receipts have minimum `root_dot_guarded = -4.082962280704209e-7` and maximum `guarded_norm_squared/root_norm_squared = 1.0000001204996645`.
- Impact: one must not claim bitwise-exact nonnegative dot products or exact norm inequalities in the implementation. These are small rounding residuals, not a failure of the finite guard. Every measured step satisfies both root-baseline and correction acceptance at the predeclared absolute tolerance `1e-7`; the maximum excess after subtracting tolerance was `-1e-7`.
- Minimal action: preserve “derived inequalities; finite-step protection numerically checked” wording. No tolerance change, parameter change, retraining, or campaign rerun is warranted.
- Tests: existing float64 projection tests prove the algebra on their fixture. If an exact float32 sign/norm contract is later required, add an actual-float32 regression and a separately justified numerical rule then. It is not a present gate.

## Requirements and correctness trace

### Typed state, terminal sign, and action identity

`src/game.rs:136–143` converts successor outcomes into the original mover's perspective using the product of current-player signs. `src/mcts/policy/tactical.rs:148–156,246–278` excludes immediate losing terminals from safe moves and routes all-losing alternatives to Lost. The counted certificate wrapper retains costs even when no certificate is found.

`src/mcts/state151.rs:60–87` resolves actions against the current typed legal list, rejects ambiguity/staleness before assignment, computes a successor before assigning it, and keeps complete typed history. `receipt:89–113` distinguishes terminal side-to-move, player+1, and actual Black perspectives; Chess player+1 is White. `search:173–251` is read-only and returns chosen packed move ID alongside policy index/display/wire. Chess960 castling keeps its native flags and uses king-to-rook-origin wire notation through `src/games/chess.rs:632–642`.

The bounded minimax verifier `state151.rs:116–171` admits +1 with a proven winning child but requires all children for a lower exact value. Unknown remains unknown. Certified winning support may be a proved subset; it is not presented as complete minimax enumeration.

Native arenas intentionally reuse the historical typed in-memory game loop: `hetero149.rs:3174–3237` selects the appropriate model by candidate-player sign and converts terminal values with `outcome * current_player * candidate_player`. Its serialized history is policy index plus display, rather than new packed-ID state receipts. The independent sweep checked **all 26,868 actual arena moves**: chosen (index, display) pairs were legal, model-side assignment matched candidate sign, and **no chosen serialization pair was ambiguous in this realized panel**. This is a finite-panel result, not a universal alias-elimination claim.

### Native learning and target coupling

D/train151.py:78–112 constructs both empirical and certified targets from the same exact-selected row. It verifies identical x, legal mask and weights, and passes the same usable revalidated subset to S5R and LC151. The signed objective in learning151.py:61–74 is the difference between policy CE and value squared-error terms at one shared forward. The value-square term cancels; target tensors are detached.

The S5R update's total-weight/root-count multiplier matches historical train150.py:129–134. All arms share initialization and root targets within a lane/seed; there is no checkpoint selection from post-play or inner diagnostics. LC trials restart from the original parameters and compare against a measured root-only baseline on the fixed grid. Empty-aux explicitly follows baseline SGD parameter semantics, as required by the frozen control.

The 475 revalidated producer rows are distinct from the **324 retained fit auxiliary rows** after existing partition/exclusion rules. The support audit reports 274 unchanged supports and 201 strict expansions; all 545 old-supported actions remain verified optimal, with 1,424 additional verified-support actions. There is no observed value correction or removal of old optimal support. Calling these 201 label errors would be incorrect; C06 already makes that distinction.

### NN7 split, sampling, optimizer and evaluator identity

exit_train.py:53–101 reconstructs each teacher game, validates moves/sides, requires a natural terminal, and assigns values in the row's side-to-move perspective. Families are separated before orbit exclusion and augmentation. The encoder remains the intentional 17-plane no-history convention.

exit_train.py:169–221 uses the fixed AdamW schedule and serializes/readbacks full state including BN buffers. The sampler helper preserves the original row sequence when multiplicities are equal. The actual 194-row matched training sets have unit multiplicity, so the C3LI balanced arm is a **tensor-identity control**. Six fits therefore produce four distinct tensor states; this null arm does not prove a balancing gain.

D/analyze_learning151.py:38–118 replays all 160 post-play games against the game adapter and checks used model SHAs. Its retained evidence reports zero train/validation orbit collisions among 1,167 post-play decision states. The 64 controller games from four distinct checkpoints are separated from alias repeats; the 32 sampler games remain an identity control. Each teacher's validation trajectories differ, so cross-teacher validation losses do not estimate performance on one common validation target set.

### Cost/controller accounting

D/cost151.py:87–125 selects a model/lane route only from calibration cells. D/cost151.py:573–619 freezes the route before heldout queries, rotates arm order and prevents heldout tuning. Search, model loading, certificate work, replay/open/close, wrapper CPU and transport-related work have measured scopes. Handler/search clocks are subsets and are not added to native-process CPU twice.

An independent raw reconciliation checked all **1,426 records** (1,380 same-root queries plus 46 games). Each pipeline CPU equals native-process plus wrapper-process CPU. Totals are 128,155,993,727 ns = 121,767,011,537 ns native + 6,388,982,190 ns wrapper, with 70,023 physical evaluator calls. The route's calibration SHA and READY's root SHA match. All 23 routes select baseline; all 276 heldout routed queries match baseline action, iterations and evaluator calls. Thus the 46 routed games are policy-alias controls, not strength evidence.

The cost audit correctly distinguishes per-pipeline CPU from the larger measured run block and paid preparation/startup. Python work outside that measured block is not declared zero. Freshness checks in cost151.py:326–330 concern archived root-record input/history fields, and exact matches rather than full symmetry orbits; no stronger full-state or all-auxiliary novelty claim follows.

### Outcome and evidence-credit accounting

D/outcomes151.py requires W/D/L only for validated receipts, gives unresolved/alias receipts no admitted WDL, deduplicates receipt IDs, and reports censoring identification bounds separately from confidence intervals. D/harness151.py:37–60 prevents the same candidate/context component from receiving empirical credit twice. Fixed heuristic priorities are not posterior probabilities.

The independently recomputed native per-contrast nonalias and alias tallies agree with ARENA151.json. Censored native games retain null WDL. Native scoring remains conditional on existing game rules; GNU Go adjudication is a separate engine judgment and is not silently substituted for all native Go outcomes. One native TTT opening matched an old test root; OPENING_IDENTITY151 and PANEL_AND_TARGETS151 preserve that exposure and the fixed-panel exclusion sensitivity without outcome-driven replacement.

The external runner uses frozen B1507 weights in both native search arms. It therefore tests controller transfer against external engines, not learning gains from the new151 models. All 37 frozen external source/input locks and all 68 final receipt hashes matched in the independent sweep. Budgets and rule-unsupported configurations remain explicit.

### Preservation and finalization

D/common151.py:37–71 creates cumulative bundles relative to the fixed base, verifies each bundle, places run payloads into content-addressed objects, verifies remote HEAD, and validates predecessor bundle/object hashes plus ancestry before deleting predecessor bundles in the same-cycle backup directory. D/restore151.py validates payload paths against absolute/traversal entries and restores into an isolated temporary repository.

At inspection, the latest backup was C06 at the reviewed HEAD; its bundle SHA and manifest SHA matched and none of 1,708 manifest paths were absolute or contained parent traversal. This source/readback review does not replace the prescribed final restore. The delta bundle intentionally requires the immutable base; it is not a standalone backup. Final C10 restore receipt was not yet present. Dropbox cloud synchronization is outside the tested claim.

## Validation and evidence

Reused actual existing evidence rather than rebuilding/retraining:

- RUN/C05_PY_INTEGRATION.log: 24 focused Python tests passed.
- RUN/GREEN_NATIVE_TEST.log: seven native state/rule regressions passed; no failures.
- D/NATIVE_BUILD151.json: successful release build, exact binary identity, ten source-file hashes independently rechecked.
- D/NATIVE_API_VALIDATION151.json: actual release protocol validation; 31 physical evaluator calls, zero benchmark games.
- Actual completed-run receipts: native 138 fits / 552 games; NN7 six fits / 80 teacher games / 160 post-play games; cost 1,380 queries / 46 games; external 68 attempted cells.

The independent read-only checks compared 46 matching-initialization groups, 138 serialized models, all 2,208 LC slots, all 138 arena raw-file hashes, 552 arena WDL records, and 26,868 arena action/side records; **zero mismatches**. They separately reconciled cost and external receipts as described above. No claim is made that these checks reran training or supplied an independent game referee for every family.

## Source identities

SHA256 values bind this review to the actual files, including uncommitted runners.

| Source | SHA256 |
|---|---|
| src/game.rs | 137827a35bc61cd51883a70aaf529da7e4005351738cb92d12838ebf2f7a2334 |
| src/mcts/policy/tactical.rs | d619ebad19fa62c7af92f33e5dc03daf4f648bc40a6c09119f44093d6bc78b7a |
| src/mcts/state151.rs | ec9955dfbe0f1bec89a6c0da7b9f27a4a6399e2815a1d198c268da3dff8b7228 |
| src/mcts/hetero149.rs | 7aafc66bc570522ba6b4f55858193a8136c8635f6d99f6213c4efd28e81bf8b6 |
| scripts/p2/learning151.py | f31fc67524d010f0d42525cc86aa9953997cc8aabb8e3f2a05916253517c70f6 |
| scripts/p2/exit_train.py | 213f8dbf2c6de8cd47af1aa5d3cb13cbc244dae743ba82ef0fd3920c623192de |
| D/train151.py | 98fa5b160177519fad7cd440110573250842ce50e1485091bc37b4c7f98b49c7 |
| D/certify_aux151.py | 3fe54217aeaebcbff842b0335ee65d9df761be9bcaf664d23e6eb7aba1e2e3e3 |
| D/nn7_151.py | 30d89be2204f2481ee144e6273045ad0304fc2198d5da94236dc23d1f61a9464 |
| D/cost151.py | f07390f22e32c4ec84a4d52c60952d2a46c8dba4280a54059d446b3f97b8b018 |
| D/external151.py | 69b9ff34cabee6b73929e05418c184aa57d27274a5ac30e1fc7af905c9cdaa33 |
| D/outcomes151.py | 735d235b14c74e48dd2204aea5beb4dacffd5c4bce0419103fcb75f37f6d0a78 |
| D/harness151.py | 0630e81f01c2d747571a8a3b95fe3a3233b4b8b65022c96c43919240b3547576 |
| D/analyze_learning151.py (untracked) | c4663142b4533e6133544c7b7392d3eb550de69d64c0f8663da6f3346aeffd4f |
| D/audit_external151.py (untracked) | a24581742fba195e4662a0521da5961d226435fe76dd939ad48f47bdaead2462 |
| D/inspect_openings151.py (untracked) | 8689797b9947fba5a6a484c5ed00d70a915e81bb5eebce747092d835b953afe5 |
| D/common151.py | e2001e74c51534b9a6a064a80dffe99f2b9d895a4f0da65381026a8f54e45ed3 |
| D/restore151.py | 00854d5099df5087526478aeba77d8fae3c817f7d8630477eff155c44819489e |

## Tests to add or update

No additional broad verification gate is required for the inspected frozen campaign. Preserve the existing losing-pass, typed Chess960 alias, atomic-rejection, same-state contrast, guard, split-before-augmentation, censoring, cost and evidence-credit tests. Future targeted checks are conditional on an actual change: MoHex runtime replay after a diagnosed engine repair, or an explicit stronger float32 projection contract.

## Handoff and checkpoint

- **Blockers:** none found in the inspected code/result scope.
- **Nonblocking follow-up:** retain MoHex runtime failures and all censor/alias/exposure qualifications; keep mathematical projection claims distinct from measured float32 guard behavior.
- **Next owner:** parent C07–C10 integration/finalization; this reviewer does not mutate or publish source.
- **C10 required first check:** bind final analysis/report files to the reviewed source hashes, include completed external receipts and this review, then perform the already-required final cumulative backup restore/readback and record the final source/head/input identities.
- **No new review cycle:** no full rebuild, retraining, or campaign replay is justified by this pass. If the parent changes a reviewed behavior to fix a newly observed bug, recheck only that behavior.

**Keystone checkpoint:** change-review → parent C10 finalization.
**Completed:** independent source/contract tracing, existing-test evidence review, raw model/guard/game/cost/external hash and accounting reconciliation.
**Blocked by:** none for this C09 handoff; final C10 restore proof is not yet produced.
**Action:** pending pointer to the authorized parent; continue the existing campaign.
**Todo tail:** Next / upcoming task: parent integrates this C09 result, completes the final claim/preservation package, and runs the final isolated restore check.

## Handoff identity observation

After this bounded review completed, the parent published C07 at `25e470ac74307e96ee7e765db55537f24e98de9e`. The 18 source identities in the table were selectively rechecked and remain identical. This review remains bound to the inspected source at `e1dec735c4a7985c1680126a7fa0780798706bc6`; the subsequently added `aggregate151.py` and C07 normalized scorecards were not included in this independent pass. This is an explicit scope boundary, not a newly imposed blocker or request for another review cycle.
