# QUARTZ Origin171 Research Lab Log (N10 Independent Replication & N12 Decision)

## R01 Audit root mission, Origin170 restore receipt and Go9 non-pass cause

Reconciled Origin170 HEAD 9ac6bf2d8b84ca125c47c24f1c205ab42e2a2417 (tree 499155b87aaca7e7af7918c4971bcfcbf188c84d), remote origin, and RESTORE170.json (21 commits, 96 checkpoints, 216-input byte-identical replay). Re-checked original mission (15f3a198..9ac6bf2d): shared multi-game architecture/algorithm, CPU PlasticCTM strictly observer, explicit mathematical controller, zero distillation, production HOLD preserved. Identified exact structural cause of Go9 0/48 CPU-rollout termination in src/games/go.rs:1602-1631 (random_legal_move never returns pass_action while any empty intersection is legal, and ShortRollout(10) truncates at 0.0 before double-pass); Go9 rules remain untouched.

Mutation — Initialize Origin171 N10/N12 workspace paths and record structural diagnosis of Go9 rollout non-termination without altering game rules.

## R02 Prove zero-salvage per-move HardBudget KKT dominance theorem

Proved that under symmetric per-move HardBudget(B) with zero inter-move carryover, unused time has salvage shadow price rho_salvage = 0. Charging rho > 0 against Stop (as SignedSwitch did in N09) causes premature termination at 32 sims (p_err=0.2486, MSE=0.00781) vs full-budget 256 sims (p_err=0.0274, MSE=0.000977; 9.06x error reduction). Under HardBudget, Stop is strictly dominated whenever remaining time fits a guarded compute block.

Mutation — Formalize zero-salvage KKT dominance separating per-move HardBudget allocation from DynamicBank early stopping.

## R03 Derive two-operator bang-per-buck allocation and 3-arm starvation counterexample

Derived optimal bang-per-buck allocation between CpuFastBlock (broad PUCT) and FocusTop2Block (concentrated top-2 edge variance reduction) under Tie162::Eb: capping FocusTop2 to mature contested roots (blocks_done >= 4, focus_done * 3 <= blocks_done, 0 < gap_12 < 1.25 * top1_std, r_focus > r_cpu + 0.02) cuts top-2 Q-difference variance ratio to 0.6667 while keeping >= 2/3 broad exploration floor. Explicit 3-arm counterexample shows unbounded FocusTop2 starves an optimal 3rd arm (1 visit vs 49 visits under capped BudgetAlloc).

Mutation — Design BudgetAlloc mathematical allocation law with maturity floor, focus cap, SNR band, and conformal OOD fallback.

## R04 Formalize 1,352-lineage clone-invariant quotient and component recovery

Extended behavioral action-signature equivalence quotienting to 1,352 lineage rules (1,331 Origin170 descendants + 21 Origin170 stages), proving exact rational clone invariance (class mass = 1/501 for k=1 and k=832 identical clones). Maps N06 component deletion findings directly into BudgetAlloc: preserve load-bearing lifetime_age maturity while removing destructive prior_switch early-stop under HardBudget.

Mutation — Connect 1,352-rule lineage quotienting and N06 component recovery to BudgetAlloc controller design.

## R05 Derive 3x3 crossed Source x Head nested-panel factorial estimator

Formalized the 3x3 crossed factorial (Source in {fixed, signed, alloc} x Head in {mean, spread, matched_mean}) nested across P=4 sealed D4/Z2-deduplicated panels x S=3 seeds (108 GPU checkpoints), with exact orthogonal decomposition into grand mean, source main effects, head main effects, and source-head interaction (reconstruction max err = 0.0, sum constraints = 2.22e-16), plus Connect4-excluded common4 and LOFGO jackknife.

Mutation — Specify full 108-model 3x3 crossed factorial isolating controller source, representation head, and their interaction.

## R06 Prove Ockham parsimony selection rule for N10 combination vs standalone

Pre-registered N10 parsimony criterion per DAG.md: a combination (e.g. alloc+spread) is selected over the simpler standalone candidate (fixed+spread) only if it improves both common5 and common4 in >= 3/4 sealed panels (null binomial tail 5/16) with lower macro MSE and non-inferior policy CE; otherwise retain the simpler standalone candidate.

Mutation — Bind N10 combination selection to pre-registered panel-concordance Ockham parsimony rule.

## R07 Prove coordinate-aligned diagonal variance vs isotropic trace separation

Constructed two explicit 16x4 centered capsule clouds with identical mean (diff=0.0) and identical isotropic Frobenius trace (diff=0.0) that separate by L2=3.4641 under relative diagonal variance spread while maintaining exact slot-permutation invariance (diff=0.0), explaining why coordinate-aligned second-moment readout captures anisotropic tactical dispersion invisible to mean or isotropic trace.

Mutation — Establish theoretical basis-sensitivity separation of diagonal spread from isotropic norm and mean readouts.

## R08 Prove color-swapped pair bias cancelation and exact censored interval bounds

Proved algebraically that color-swapped pair averaging cancels arbitrary first-player advantage beta0 identically (pair mean = 1/2 + tau = 11/20 exactly) and that worst-case [0,1] censoring interval width equals the exact censoring fraction c (e.g. 49/288).

Mutation — Fix exact color-swap pairing and worst-case [0,1] censoring interval estimator for N10 arenas.

## R09 Compute prospective N10 sealed arena power table from Origin170 pair SDs

Using Origin170 empirical pair SDs (0.2697 wide NN, 0.2742 small NN, 0.1443 Rapfi), proved that 32 sealed pairs/lane x 9 lanes = 288 pairs (576 games/suite) achieves 88.22% power on wide NN and 87.18% power on small NN at delta=0.05, and 64 sealed pairs (128 games) on Rapfi gomoku15_free achieves 79.14% power at delta=0.05 and 99.98% at delta=0.10.

Mutation — Size N10 sealed paired arenas to 2,144 total games for >=80% statistical power at delta=0.05.

## R10 Freeze pre-registered N10 confirmation protocol and N12 HOLD gate matrix

Froze sealed seeds (panels 17100000+, training seeds 1711-1713, arenas 1719000+, regret 1710300), all 9 deterministic proofs in proofs171.json (OPENBLAS_NUM_THREADS=1 for exact bit-identity), independent N10 endpoints (Latency, Learning, Arena), and N12 production HOLD contract pending verified restoration of G_PROD_02/04(full)/05/06.

Mutation — Seal Origin171 R01-R10 theoretical specification and pre-registered confirmation criteria before running C01-C10.

## C01 Verify 216 historical replay inputs, Go9 non-pass cause and N11 gate status

Verified verify168 (98 inputs), verify169 (98+91 inputs), and verify170 (98+91+27=216 inputs) all replay byte-identically on the Origin171 checkout. Measured Go9 CPU-rollout non-pass diagnostic on baseline170 (4 games, 0/4 finished, 0 root pass selections) confirming src/games/go.rs:1602-1631 structural cause with rules untouched. Re-recorded N11 production gate ledger (G_PROD_01/03/07/08+SB4 pass; G_PROD_02/04(full)/05/06 NOT_VERIFIED -> HOLD).

Mutation — Confirm 216-input baseline provenance, Go9 structural non-pass diagnostic, and preserved production HOLD before Rust controller edits.

## C02 Implement BudgetAlloc zero-salvage KKT controller and symmetric hard exact_regret in Rust

Added ControllerMode166::BudgetAlloc ('budget_alloc'/'alloc') and focus_done counter to src/mcts/controller166.rs implementing R02-R04 zero-salvage KKT allocation (never returns Stop while remaining_ns > 0; enforces maturity floor blocks_done >= 4, broad exploration floor focus_done*3 <= blocks_done, contested top-2 SNR band 0 < gap_12 < 1.25*max(top1_std, 0.02), marginal bang-per-buck rate r1 > r0 + 0.02, and conformal OOD fallback to CpuFastBlock). Extended src/mcts/coevol166.rs exact_regret with symmetric 'hard' HardBudget flag and telemetry. Release build 3526763a7083f251 (0 errors, 154 warnings = 0 new warnings); cargo test default 907/907 passed, --features idea-foundry 948/948 passed.

Mutation — Replace destructive HardBudget early-stopping with budget-conserving two-operator bang-per-buck allocation backed by explicit unit tests.

## C03 Quotient 1,352 lineage rules, verify exact regret recovery and freeze BudgetAlloc contract

Evaluated 1,352 lineage descendants (1,331 Origin170 + 21 Origin170 stages) under clone-invariant action-signature quotienting: collapsed to 505 unique behavioral signatures (847 duplicate behaviors quotiented out, zero duplicate evidence, parent_requalified=False). Symmetric HardBudget(4000 us) exact simple regret over 64 positions/lane: TicTacToe fixed=0.0625 vs signed_switch=0.3125 vs budget_alloc=0.0625 (full recovery); Othello6 fixed=0.0938 vs signed_switch=0.3125 vs budget_alloc=0.0938 (full recovery). Froze BudgetAlloc controller contract with 4 isolated MathHarness endpoint ledgers and two-block continuation held at SHADOW_HOLD.

Mutation — Quotient 1,352-rule lineage, demonstrate full exact-regret recovery of BudgetAlloc over SignedSwitch under symmetric HardBudget, and freeze N10 controller contract.

## C04 Verify 9-lane GPU wire parity and BudgetAlloc HardBudget(8ms) latency gate

Verified Origin171 binary (3526763a7083f251) with wide 1.32M checkpoint across all 9 lanes on exclusive RTX 3070 (7,760 MiB free): wire parity json_unix vs bin_io_fast_unix <= 1e-4, graph vs eager <= 1e-4, 0 false cache hits. HardBudget(8000 us) F4 diagnostic comparing BudgetAlloc vs FixedV5Eb across all 9 lanes passed: all_families_p95_le_8ms=True, max_p95=7.81ms, over8=1/1,136 (0.088%), 0 block-0 overruns, and BudgetAlloc recovered full symmetric simulation volume on every lane (Connect4 993 vs 991, Hex5 838 vs 864, Chess 198 vs 200, Omok15 147 vs 150, Go9 217 vs 224 sims).

Mutation — Add arbitrary-checkpoint DeployReader171 loader and verify BudgetAlloc preserves N03 HardBudget(8ms) compliance and 1e-4 wire parity.

## C05 Cross-validate all 8 external engines, OpenSpiel Othello and Chess SB4 on Origin171 binary

Re-verified all 8 external game engines across 19 cells x 8 roots = 152 probes on Origin171 binary (3526763a7083f251): 150 legal moves, 2 GNU Go resignations, 0 illegal moves, 0 errors (diagnostic_only=True, teacher_targets=False). Re-verified G_PROD_07 pinned OpenSpiel Othello6/Othello8 (500+500 games = 0/500, 0/500 mismatches) and SB4 Chess 500-game codec (0 mismatches) on Origin171 binary alongside symmetric HardBudget(4000 us) exact simple-regret recovery of BudgetAlloc over SignedSwitch.

Mutation — Re-verify all 8 external diagnostic engines and G_PROD_07/SB4 rule parity on the BudgetAlloc Origin171 release binary.

## C06 Generate N10 sealed 4-panel x 3-source self-play dataset and D4/Z2 symmetry audit

Generated 4 brand-new sealed self-play panels (seeds 17100000+) across 9 lanes x 3 controller sources (fixed, signed, alloc): 2,592 main games (2,078 finished) + 72 extended-ply Chess games (max_plies=180; alloc 24/24=100%, fixed 23/24, signed 15/24 finished). Exact + canonical D4/Z2 board-symmetry orbit deduplication against the union of all 3 training arms removed 11,784 exact overlaps plus 360 extra symmetry-leaked eval states. Generation wall time: fixed=177.65s, alloc=178.15s (symmetric cost), signed=140.88s.

Mutation — Seal 2,664 fresh 3-source self-play games with matched sample/terminal counts and union-train D4/Z2 symmetry-orbit filtering for N10 3x3 factorial training.

## C07 Train 108-checkpoint 3x3 Source x Head GPU factorial and causal interventions

Trained 4 sealed D4/Z2-deduplicated panels x 3 seeds x 9 arms (Source in {fixed, signed, alloc} x Head in {mean, spread, matched_mean}) = 108 GPU checkpoints (1,320,292 params each; peak_reserved=1,502.0 MiB; all 108 SHA-256 and zero-variance finiteness verified). 3x3 common5 / common4 / policy CE means: alloc_mean 0.77236/0.70103/2.65135, alloc_spread 0.77573/0.70831/2.62951, alloc_matched_mean 0.81874/0.73693/2.62747, fixed_spread 0.80362/0.73188/2.62094, fixed_mean 0.87682/0.82794/2.63198, fixed_matched_mean 0.91618/0.88131/2.65273, signed_mean 0.86739/0.77017/2.75602, signed_spread 0.87491/0.77191/2.75577, signed_matched_mean 0.92869/0.84854/2.73387. Orthogonal 3x3 main effects (c5/c4/CE): Source alloc (-0.0593/-0.0599/-0.0372) beats fixed (+0.0173/+0.0384/-0.0381) and decisively beats signed (+0.0421/+0.0215/+0.0753); Head spread (-0.0302/-0.0380/-0.0046) beats mean (-0.0094/-0.0090/+0.0065) and matched_mean (+0.0396/+0.0469/-0.0019). All 5 causal interventions verified across all 108 models: spread exhibits centered orthogonal rotation sensitivity rot_abs_dv=0.2427-0.3621 and disable==collapse=0.2795-0.3954 vs 0.0000 for mean and matched_mean, with slot_perm_max_dv<=5.36e-7. Logged p2 go9_cn empty_eval_splits=['tsign'] due to deterministic SignedSwitch early-stopping overlap.

Mutation — Complete N10 108-checkpoint 3x3 crossed GPU factorial separating BudgetAlloc/SignedSwitch/FixedV5Eb data sources from Spread168/Mean/MatchedMean value heads under all 5 causal interventions.

## C08 Execute 2,144-game N10 sealed same-evaluator paired arenas under HardBudget(8ms)

Executed 2,144 sealed real-time paired games (64,858 moves) under HardBudget(8000 us) with strictly identical evaluator SHA-256 on both arms of every pair across 5 suites (all 5 suites all_families_p95_le_8ms=True; total over8=61/64,858 = 0.0941%, block0_overruns=2, peak_arena_vram=1,030.0 MiB). Recovery diagnostic suite4 (Wide169 BudgetAlloc vs Origin170 SignedSwitch, 288 games): macro_7family=0.6875 (158W/71D/59L, 95% CI [0.6337, 0.7118], censored [0.5848, 0.7902], SUPERIOR_PASSED). Primary BudgetAlloc vs FixedV5Eb suites: suite1 128K (576 games) 0.4877 (95% CI [0.4731, 0.5043], recovered from N09 0.278), suite2 Wide169 (576 games) 0.5006 (95% CI [0.4878, 0.5148], recovered from N09 0.301), suite3 sealed Origin171 alloc_spread (576 games) 0.5078 (208W/167D/201L, 95% CI [0.4922, 0.5208], zero losing lanes), suite5 shared Rapfi NNUE gomoku15_free (128 games) 0.4531 (52W/12D/64L, 95% CI [0.4062, 0.5000], borderline parity showing FocusTop2 slightly narrows broad tactical refutations on 15x15 NNUE Gomoku). Overall primary arena verdict: PARITY_RECOVERED_VS_FIXED_NOT_SUPERIOR.

Mutation — Complete powered N10 same-evaluator 2,144-game HardBudget(8ms) paired arena suite proving complete recovery over SignedSwitch and parity with FixedV5Eb under 0.094% >8ms compliance.

## C09 Synthesize N10 replication.json and N12 decision.md preserving production HOLD

Deterministically synthesized N10 replication.json and N12 decision.md across all three independent sealed endpoints: Latency PASS_ADOPT_RESEARCH_BRANCH (wire max diff 0.00e+00 <= 1e-4, 61/64,858 = 0.094% >8ms, all 5 suites p95 <= 8.0 ms), Learning COMBO_PARETO_ADOPT_RESEARCH_SUBADDITIVE_INTERACTION (alloc_spread strictly dominates baseline fixed_mean in 3/4 panels on common5 -0.10110, common4 -0.11963, CE -0.00247 and 5/5 LOFGO; beats fixed_spread on value in 3/4 panels -0.02790/-0.02357 at +0.00857 CE cost; ties alloc_mean on value +0.00336 with -0.02184 better CE; beats alloc_matched_mean in 3/4 panels -0.04302; SignedSwitch source decisively rejected), Arena PARITY_RECOVERED_VS_FIXED_NOT_SUPERIOR (vs SignedSwitch 0.6875 SUPERIOR_PASSED; vs FixedV5Eb s1=0.4877, s2=0.5006, s3=0.5078, s5=0.4531), and N12 Production Gate HOLD preserved (G_PROD_02/04(full)/05/06 NOT_VERIFIED).

Mutation — Close DAG N10 and N12 with deterministic replication ledger and transparent Korean decision document preserving production HOLD.

## C10 Seal PANEL171 218-input replay, closeout docs and result.json preserving HOLD

Packed PANEL171.tar.gz (2 regret traces, sha256=41ba13b96b83b3fa) + PANEL171.json and verified full offline CPU-only byte-identical replay across 98+91+27+2=218 evidence inputs for proofs171.json, lineage171.json, frozen_controller.json, descendants171.jsonl, replication.json, and decision.md. Wrote README.md, DAG.md (closing all N00-N12 nodes), HANDOFF_KO.md (post-DAG Origin172 contract), and result.json (32 output_hashes, 4 isolated MathHarness endpoint ledgers, production_promotion=HOLD).

Mutation — Complete Origin171 20-stage cycle (R01-R10, C01-C10) with byte-identical 218-input offline verification and clean tree ready for RAW171 archive and RESTORE171 temp-clone verification.
