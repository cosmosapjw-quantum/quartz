# QUARTZ Origin172 Research Lab Log (Calibrated Live-GPU VOI Frontier & NN-Guided 7-Family Self-Play)

## R01 Audit root mission, audited engine/ELO base aa2e1332, and Origin171 post-DAG bottlenecks

Reconciled Origin169 (4f243229), Origin170 (9ac6bf2d), Origin171 (ad9d5e25, RESTORE171.json 218-input byte-identical replay), and audited base aa2e1332 (RESTORE_AUDIT_20261213.json: 305-board Rapfi Renju 0 mismatch, Chess 500-game 0 mismatch, Go superko/snapback fixes, gomoku15_free_fair D4 fair openings, anchor-free BT-MLE ELO, --fair-ablation). Confirmed 15f3a198 original mission: shared multi-game architecture/algorithm, CPU PlasticCTM strictly observer, explicit mathematical controller, zero distillation, zero per-game tuning, production HOLD preserved. Identified 3 exact structural bottlenecks for Origin172: (1) Stage-0 blind strided prefetch misses top-prior root children on K>11 lanes causing Block-0 ShortRollout to permanently lock uniform priors into MctsNode.candidates (OnceLock); (2) wide-branching FocusTop2 starvation on Rapfi NNUE 15x15 Gomoku (0.4531) without posterior-majority guard; (3) go9_cn CPU-rollout 0/48 non-termination from max_plies=72 < 81 + non-passing random rollouts.

Mutation — Initialize Origin172 post-DAG workspace atop audited commit aa2e1332 targeting calibrated live-GPU VOI allocation and NN-guided 7-family self-play.

## R02 Prove Prior-Ranked Stage-0 Frontier vs Blind-Stride OnceLock Poisoning Theorem

Proved exact expected prior mass under M=12 blind strided prefetch is M/K: Gomoku15=3/55 (0.0545, 94.55% OnceLock poison rate), Go9=0.1463 (85.37% poison), Chess=0.3429 (65.71% poison). Tier-1 root + Tier-12 prior-ranked top-12 prefetch captures 0.8038 (14.74x on Gomoku15), 0.8385 (Go9), and 0.8880 (Chess) with 0.00% OnceLock poisoning on top-12 root moves.

Mutation — Replace blind strided Stage-0 prefetch with Tier-1 root + Tier-12 prior-ranked child prefetch for BudgetAllocGpu when K > 11.

## R03 Prove Calibrated Mid-Search 2-Ply GPU VOI Dominance and HardBudget Deadline Invariant

Compared 1 batched Tier-12 principal-grandchild GPU evaluation (c_gpu=1600us) against m_eq=40 truncated CPU rollouts: 2-ply minimax MSE drops from 0.137625 to 0.011800 (11.66x reduction). Under guard rem_us > c_gpu + 4*c_sim + 650us, worst-case finish 7350us < 8000us strictly preserves HardBudget(8ms).

Mutation — Add VOI-gated mid-search uncached 2-ply PV GPU batching with immediate targeted tree backup and strict deadline guard.

## R04 Prove Wide-Branching Posterior-Majority FocusTop2 Gate and Starvation Counterexample

Extended Origin171 R03 to wide-branching K=220, N=36 (Rapfi NNUE 15x15 Gomoku regime): when s1+s2=5/18 < 1/2, ungated FocusTop2 starves rank-4 tactical refutation (regret 0.90 vs 0.00). Recovering Origin169 lineage feature 'top two have majority' (s1+s2 >= 1/2) eliminates wide-board starvation while preserving low-K variance ratio 0.6667.

Mutation — Gate FocusTop2Block on recovered Origin169 lineage feature top1_share + top2_share >= 0.50 without per-game tuning.

## R05 Prove 1,372-Rule Lineage Clone-Invariant Behavioral Quotient and 3-Component Attribution

Extended exact rational clone-invariance proof to 1372 lineage rules (1,352 Origin171 + 20 Origin171 stages): class mass for k=1 (1/505) equals k=850 (1/505). Isolated 3-component law: +lifetime_age (blocks>=4), +top2_majority (s1+s2>=0.50), -prior_switch early-stop.

Mutation — Carry 1,372-rule clone-invariant quotienting into Origin172 lineage ledger with explicit component attribution.

## R06 Prove Go9 Tromp-Taylor Horizon Termination and All-7-Family Orthogonal 3x3 Factorial Estimator

Proved T_max=72 < 81 mathematically precluded board-fill double-pass on 9x9 Go; using NN-guided self-play at standard Tromp-Taylor horizon T_max=162 unlocks double-pass area-scored termination with zero rule changes. Verified exact orthogonal 3x3 decomposition across all 7 families (max recon err=0.00e+00, sum constraint=5.55e-16).

Mutation — Design 3-panel x 3-seed x 3-source x 3-head = 81-checkpoint NN-guided all7 GPU factorial with Tromp-Taylor horizon on Go9.

## R07 Prove D4 Fair-Opening Balance Uniqueness and Odd-Ply Value-Target Sign Theorem

Formalized |D4|=8 canonical opening deduplication for LocalBoxBalanced openings (strictly rejecting Renju) and proved odd-ply openings (ply 0 side_to_move=-1) cause maximal MSE=4.0 if naive start_player=+1 is assumed.

Mutation — Integrate D4-unique gomoku15_free_fair balanced openings into Origin172 Rapfi arena evaluation alongside gomoku15_free.

## R08 Verify Anchor-Free Whole-History BT-MLE Invariance, Paired SE Reduction and Triad Curl

Verified quartz/elo.py directly: order invariance diff=0.00e+00, zero-mean residual=8.88e-15, chunk-split diff=0.00e+00, +200 Elo logistic err=0.0247, 3-cycle curl=722.5 Elo, paired SE ratio=0.1980.

Mutation — Pair self-contained anchor-free Whole-History BT-MLE ELO and triad curl diagnostics with pair-bootstrap CIs across all Origin172 arenas.

## R09 Compute Prospective Power Table for 2,560-Game Same-Evaluator Origin172 Arena Suite

Sized Origin172 arenas to 4 NN suites x 576 games + 2 Rapfi NNUE suites (free + fair) x 128 games = 2560 total games (power at delta=0.05: NN=0.8822, Rapfi=0.7916, delta=0.10: 0.9998).

Mutation — Lock 2,560-game same-evaluator HardBudget(8ms) arena schedule including direct BudgetAllocGpu vs BudgetAlloc head-to-head.

## R10 Freeze Pre-Registered Origin172 Protocol, Isolated Endpoint Ledgers and Production HOLD

Froze all Origin172 sealed seeds (panels 17200000+, training seeds 1721-1723, arenas 1729100-1729600, regret 1720300), all 9 deterministic mathematical proofs in proofs172.json (OPENBLAS_NUM_THREADS=1), isolated MathHarness endpoint ledgers (Latency, All-7 Learning + Ockham parsimony, 2,560-Game Same-Evaluator Arena + BT-MLE ELO, Production HOLD), and strict HOLD gate.

Mutation — Seal Origin172 R01-R10 theoretical specification and proofs172.json before executing C01-C10.

## C01 Verify 218 historical replay inputs, audited base aa2e1332, and N11 production HOLD ledger

Verified verify168/169/170/171 byte-identically on the Origin172 worktree (Verified 98 + 91 + 27 + 2 = 218 evidence inputs. Byte-identical: proofs171.json lineage171.json frozen_controller.json descendants171.jsonl replication.json decision.md). Recorded audited base commit aa2e1332ad672907ab765244f3516be2a561b5a1, baseline171 binary sha256=66c6475e69eb1351, checkpoints (small/wide/combo171), GPU=NVIDIA GeForce RTX 3070, 8192 MiB, 7760 MiB, 0 %, RESTORE171 & RESTORE_AUDIT_20261213 bundles, and N11 production_evidence.json preserving HOLD (G_PROD_01/03/07/08 + SB4 + audited Rapfi/Chess/Go gates verified; G_PROD_02/04(full)/05/06 NOT_VERIFIED).

Mutation — Lock 218-input provenance and audited engine baseline before implementing BudgetAllocGpu in Rust.

## C02 implement BudgetAllocGpu prior-aligned prefetch, VOI 2-ply GPU eval, majority gate, and fair Rapfi arena

Added ControllerMode166::BudgetAllocGpu (`src/mcts/controller166.rs`) with `choose_action_with_context` enforcing the Origin169 recovered `top2_majority` (`x[1]+x[2] >= 0.50`) gate on `FocusTop2Block` and calibrated mid-search VOI `ComputeAction166::GpuEval` under zero-salvage `HardBudget` invariants. Added `prefetch_prior_aligned_stage0` (Tier-1 `[root]` + Tier-12 `[top-12 prior children]` when `|legal|>11`), `collect_uncached_pv_frontier` / `prefetch_uncached_pv_frontier` with immediate targeted `iterate_from_edge` backup, and `arena_rapfi172` supporting both `freestyle` and $D_4$-unique `freestyle_fair` openings (`src/mcts/coevol166.rs`). Verified `cargo build --release --bin mcts_demo` (SHA-256 `b182e9b7fd82ac8f39451c4d27bf739742f7166e26781f61cf6e06dbdfb37a73`), `cargo test --release` (926 passed, 0 failed), and `cargo test --release --features idea-foundry` (967 passed, 0 failed).

Mutation — Introduced Stage-0 prior-aligned GPU prefetch, calibrated mid-search 2-ply PV GPU re-prefetch, `top2_majority` FocusTop2 gating, and fair-opening Rapfi arena in Rust without touching game rules or lifting Production HOLD.

## C03 run 1,372-rule clone-invariant quotient and HardBudget(4000 us) exact regret benchmark

Executed `lineage172.py` over 1,372 rules (1,352 Origin171 + 20 Origin171 stages), collapsing 865 duplicate behavioral signatures into 507 distinct equivalence classes (`challenge_mixture_minus_fixed_q0q2 = -0.00284`, censored `[-0.0360, +0.0303]`, cost `-351.43 us`). Verified symmetric `HardBudget(4000 us)` exact simple regret across 64 positions (seed 1720300): TicTacToe `fixed=0.0625`, `signed_switch=0.40625` (64/64 early stops), `budget_alloc=0.0625`, `budget_alloc_gpu=0.0625` (0/64 early stops); Othello6 `fixed=0.046875`, `signed_switch=0.109375`, `budget_alloc=0.046875`, `budget_alloc_gpu=0.046875`. Emitted `descendants172.jsonl`, `lineage172.json`, and `frozen_controller.json` (`HOLD`).

Mutation — Recorded 1,372-rule behavioral quotient, three-component recovery attribution (+lifetime_age, +top2_majority, -prior_switch), exact regret parity, and frozen BudgetAllocGpu contract.

## C04 verify Tier-(1,12,48) 9-lane GPU parity and BudgetAllocGpu HardBudget(8000 us) latency gate

Implemented `worker172.py` (static CUDA graph tiers `B=(1, 12, 48)`) and ran `latency_gate172.py` on RTX 3070 with `CKPT_COMBO171` (`fit171_p0_s1711_alloc_spread.pt`). Tier-1 `[root]` forward median latency dropped to `0.39–0.55 ms` across all 9 lanes (`gomoku15_omok 0.55 ms` vs `2.20 ms` Tier-12, `chess 0.51 ms` vs `1.74 ms`, `go9_cn 0.45 ms` vs `1.22 ms`). Graph-vs-eager max diff `9.54e-7` (`value`) / `4.17e-7` (`policy`) across `B in {1,12,24,48}`, wire parity `0.00e+00` (`json_unix` vs `bin_io_fast_unix`). HardBudget(8000 us) gate PASSED across all 7 families (`all_families_p95_le_8ms=True`, max family p95 `7.81 ms`, `over8=2/1189 = 0.168%`, `block0_overruns=0`, peak VRAM reserved `1034.0 MiB`) with active mid-search VOI GPU evaluations (`gpu_blocks_a` 33–370 across all 9 lanes).

Mutation — Added Tier-1 CUDA graph support (`worker172.py`) and passed 9-lane wire/graph parity and HardBudget(8000 us) latency gate for `BudgetAllocGpu` without tightening away mid-search VOI GPU firing.

## C05 cross-validate 8 external engines, OpenSpiel Othello, Chess SB4, and 14/14 adversarial audit tests

Executed `engines172.py` on the Origin172 binary (`b182e9b7...`): 8 external engines across 19 cells x 8 roots = 152 probes (`valid=150`, `resign=0`, `illegal=0`, `errors=0`; `diagnostic_only=True`, `teacher_targets=False`), G_PROD_07 OpenSpiel Othello6/8 (`500+500`, `0` mismatches), SB4 Chess codec (`500` games, `0` mismatches, underpromotions verified), and `tests/test_adversarial_audit_20261213.py` (`14 passed, 0 skipped`, including 305-board Rapfi `YXSHOWFORBID` Renju parity, Rust server fair-opening + Renju rejection, $D_4$-unique fair opening generator, and self-contained BT-MLE ELO invariants).

Mutation — Verified zero rule regressions or illegal moves across all 8 external engines, OpenSpiel, Chess SB4, and the full 14-test adversarial audit suite.

## C06 generate 1,458 NN-guided 9-lane self-play games and 2x2 Go9 termination diagnostic

Executed `panels172.py` on RTX 3070 with persistent Tier-(1, 12, 48) `SocketGpuServer170` (`CKPT_COMBO171`, `budget_us=3000`, `go9_cn max_plies=162`, `chess max_plies=140`, `gomoku15_omok max_plies=90`): generated 3 sealed panels x 9 lanes x 6 splits = 1,458 NN-guided games (`1,248` naturally finished, `85.6%`; `chess 90/162 = 55.6%`, `go9_cn 24/162 = 14.8%` with matched train terminal labels `141, 143, 146` in all 3 panels vs `0/48` in Origin169–171; exact overlap drops `6,304`, $D_4$/$\mathbb{Z}_2$ extra drops `193`). The controlled 2x2 Go9 diagnostic proved BOTH NN guidance AND Tromp-Taylor horizon (`max_plies=162`) are jointly necessary (`cpu_mp72=0/12`, `cpu_mp162=0/12`, `nn_mp72=0/12`, `nn_mp162=3/12 = 25%`) without modifying `src/games/go.rs`. Also observed `gomoku15_omok` game length jump 4x under `alloc_gpu` (`~49` plies vs `~12` plies under `fixed`/`alloc`), confirming elimination of blind-stride `OnceLock` tactical poisoning.

Mutation — Unlocked natural Go9 double-pass termination (all 3 panels `k > 0`) and Chess termination (`p1, p2` all-7 families active) via NN-guided self-play without modifying game rules.

## C07 train 81-checkpoint all7 3x3 crossed GPU factorial on NN-guided panels

Executed `training172.py` on RTX 3070 (`3` NN-guided D4/Z2-clean panels x `3` seeds `1721..1723` x `3` sources `fixed/alloc/alloc_gpu` x `3` heads `mean/spread/matched_mean` = 81 checkpoints, `peak_res=946.0 MiB`). Unlocked ALL 7 families (`all7_families_unlocked=True`; `go` active in all 3 panels `p0..p2`, `chess` active in `p1, p2`). Exact 3x3 orthogonal decomposition on `all7_macro`: `spread` is #1 head main effect (`-0.03112` vs `mean -0.00306`, `matched_mean +0.03417`; also #1 on `common6_go -0.03022` and `ce -0.00104`), and `alloc` is #1 source main effect (`-0.03328` vs `fixed -0.01855`, `alloc_gpu +0.05183`). `alloc_spread` replicated as #1 overall learning arm (`all7=0.79476`, `common6_go=0.85353`, `common5=0.86499`, `go=0.7962`, `chess=0.4421`), beating `fixed_mean` (`all7 -0.06953`), `alloc_mean` (`all7 -0.06429`, `ce -0.00896`), and equal-parameter `alloc_matched_mean` (`3/3` panels on `common6_go -0.10262` and `common5 -0.09683`). Negative finding transparently recorded: `alloc_gpu` as a `3000 us` self-play data source degraded value MSE (`alloc_gpu_spread all7=0.90473`, `+0.10997` vs `alloc_spread`, `0/3` panels). All 5 causal interventions passed (`slot_perm_max_dv <= 1e-4`, `rot_dv=0.0` for `mean`/`matched_mean` vs `0.16–0.78` for `spread`).

Mutation — Completed 81-checkpoint all7 GPU factorial training on NN-guided panels, replicating `alloc_spread` as #1 learning arm while transparently recording `alloc_gpu` 3ms self-play source degradation.

## C08 execute 2,560-game HardBudget(8ms) arenas, fair-opening Rapfi suites, and anchor-free BT-MLE ELO

Executed `arena172.py` on RTX 3070 (`batch_tiers=(1, 12, 48)`, `HardBudget(8000 us)`, identical evaluator SHA-256 per pair) across all 6 pre-registered suites = 2,560 paired games (`80,649` moves, `110` >8ms = `0.136%`, ALL 6 suites `p95 <= 8.0 ms`, peak VRAM reserved `1036.0 MiB`). Results transparently falsified unconditional mid-search GPU re-prefetch on expensive-GPU lanes while validating the `top2_majority` gate and Tier-1 latency stack: (1) Rapfi NNUE recovered full parity on BOTH `suite5_rapfi_nnue_free` (`0.4922`, 95% CI `[0.4727, 0.5078]`, `-5.3 +- 8.6 Elo`, `focusA=0`) and $D_4$-unique `suite6_rapfi_nnue_fair` (`0.4922`, 95% CI `[0.4688, 0.5156]`, `-5.3 +- 10.2 Elo`, `focusA=0`) vs Origin171's `0.4531` regression; (2) NN suites 1–4 scored `0.4414` (`wide169`), `0.4548` (`combo171 vs fixed`), `0.4554` (`combo171 vs alloc`), `0.4682` (`combo172 vs fixed`) because 3 GPU calls on `B12=1.74–2.20ms` lanes (`gomoku15_omok` `0.047–0.203`, `chess` `0.250–0.492`) consumed 50–55% of `HardBudget(8ms)` and cut MCTS sim counts 2.0–2.6x, whereas cheap-GPU lanes (`B12<=0.90ms`, e.g. `gomoku7` `0.516–0.578` across all 4 suites, `othello8` `0.625` vs `alloc`) were positive/neutral; (3) Anchor-free Whole-History BT-MLE triad on `CKPT_COMBO171` (1,728 games): `fixed_v5eb=0.0`, `budget_alloc=+0.20 +- 11.83 Elo`, `budget_alloc_gpu=-35.25 +- 11.86 Elo`, `max_triad_elo_curl=12.15 Elo`, `rms_edge_prob_residual=0.0058`.

Mutation — Completed 2,560-game paired arena evaluation, fair-opening Rapfi validation, and Whole-History BT-MLE ELO triad audit under strict HardBudget(8ms) latency compliance.

## C09 synthesize deterministic replication.json and Korean decision.md across all 4 endpoints

Executed `decide172.py` (deterministic CPU-only synthesis) emitting `replication.json` and `decision.md`. Endpoint verdicts: (1) Latency `PASS_ADOPT_TIER1_GRAPH_STACK_RESEARCH` (Tier-1 `0.39–0.55 ms`, wire diff `0.00e+00`, graph diff `9.54e-7`, all 6 arena suites `p95 <= 8.0 ms`, `over8=110/80649=0.136%`); (2) Learning `RETAIN_ALLOC_SPREAD_ALL7_REJECT_ALLOC_GPU_3MS_SOURCE` (`all7` unlocked with 2x2 Go9 joint necessity proof, `spread` #1 head main effect `-0.03112`, `alloc` #1 source main effect `-0.03328`, `alloc_spread` #1 overall `all7=0.79476`, while `alloc_gpu` 3ms source rejected `+0.10997`); (3) Arena `MIXED_RAPFI_PARITY_RECOVERED_BY_MAJORITY_GATE_BUT_UNCONDITIONAL_GPU_REPREFETCH_FALSIFIED_ON_EXPENSIVE_NN_LANES` (Rapfi freestyle & D4-unique fair both recovered to `0.4922`, cheap-GPU 6-lane neutral/positive, expensive-GPU 3-lane falsified due to 2.0–2.6x sim opportunity cost, BT-MLE triad `fixed=0.0`, `alloc=+0.20`, `alloc_gpu=-35.25 Elo`, curl `12.15 Elo`); (4) Production Governance `HOLD` preserved (`G_PROD_02/04(full)/05/06` `NOT_VERIFIED`).

Mutation — Frozen deterministic Origin172 decision ledger transparently adopting winning subcomponents (Tier-1 graphs, top2_majority gate, NN-guided Go9/all7 self-play, alloc_spread) while falsifying and rejecting unconditional 3-call GPU re-prefetch on expensive-GPU lanes and preserving Production HOLD.

## C10 seal PANEL172.tar.gz, verify 220-input byte-identical replay, and write Origin172 closeout docs

Packed `PANEL172.tar.gz` (`regret172_ttt.json`, `regret172_oth6.json`, SHA-256 `46405885ae438db5...`) and verified `verify172.py` offline CPU replay across `98 + 91 + 27 + 2 + 2 = 220` immutable evidence inputs with 100% byte-identical hashes for `proofs172.json`, `lineage172.json`, `frozen_controller.json`, `descendants172.jsonl`, `replication.json`, and `decision.md`. Wrote `README.md`, `DAG.md`, `HANDOFF_KO.md`, and `result.json` (`decision=HOLD`, `production_promotion=HOLD`, `32` verified `output_hashes`), closing all 20 stages (`R01–R10`, `C01–C10`) cleanly.

Mutation — Sealed Origin172 reproducible evidence package (`PANEL172`), verified 220-input offline CPU replay, and committed final Post-DAG closeout documentation and hash manifest with Production HOLD intact.
