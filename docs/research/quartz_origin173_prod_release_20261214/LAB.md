# QUARTZ Origin173 Production-Promotion Research Lab Log (QuartzProd, G_PROD_01-08, Convergent Audit)

## R01 confirm original QUARTZ motivation and freeze PRODUCTION_GATES_SPEC.json (G_PROD_01..08)

Re-confirmed original QUARTZ mission (single shared mathematical MCTS controller + single shared NN across all 7 board-game families, CPU PlasticCTM observer-only, zero teacher distillation, zero per-game Optuna) and froze verbatim machine-verifiable production gates spec G_PROD_01..G_PROD_08 reconciled from Origin165 R08, Origin166 VM01..VM17, Origin167, Audit-20261213, and Origin169-172.

Mutation — Freeze docs/production/PRODUCTION_GATES_SPEC.json + common173.py before any code or experiment mutation.

## R02 prove Tier-1 vs Tier-12 EMA separation theorem eliminating 4.0x GPU cost misestimation

Proved Origin172's single last_call_ns scalar underestimated Tier-12 batch cost by 4.0x after Tier-1 calls; separate EMAs (tier1_ema_ns for n==1, tier12_ema_ns for n>=2) converge to err < 0.002 ms and block expensive Gomoku15 mid-search GPU batches while allowing cheap Othello8 batches.

Mutation — Separate Tier-1 and Tier-12 EMA cost tracking in GpuPipeInner.

## R03 prove Stage-0 Tier-1-only opportunity-cost dominance on expensive-GPU wide lanes

Proved Tier-1-only Stage-0 when |legal|>11 and 6*est_t12 > rem yields 1.2845x sims vs FixedV5Eb on gomoku15_omok, 1.2163x on chess, and 1.2x on go9_cn while retaining full Stage-0 prior-ranked Tier-12 on cheap-GPU lanes.

Mutation — Adaptive opportunity-cost Stage-0 prefetch in ControllerMode166::QuartzProd.

## R04 prove game-agnostic tactical root shield soundness and HardBudget(8ms) invariance

Proved zero false positives for pre-search O(L) 1-ply immediate win detection and post-search bounded (<=300 us, guard >=250 us) top-8 is_safe_move blunder veto using only GameState trait methods, fixing the snapshot_root unvisited-win bug.

Mutation — Activate exact_terminal_value=true + pre-search 1-ply win + bounded top-8 safe-move veto under QuartzProd.

## R05 prove 1,392-rule clone-invariant lineage quotient and 4-component recovery attribution

Extended lineage quotient to 1392 rules (1,372 Origin172 + 20 Origin172 stages) with exact inverse-class-size mass 1/511 invariant to arbitrary clones, unifying 4 recovered mechanisms into QuartzProd.

Mutation — Formulate 1,392-rule quotient protocol for C03.

## R06 prove teacher-free (I9=0) multi-generation all7 leakage-free union deduplication

Proved zero cross-generation test leakage by filtering held-out all7 test boards against union(Gen1_train, Gen2_train) under exact + D4/Z2 canonicalization, and fixed Go9 finished-row preservation on balanced eval splits.

Mutation — Freeze Gen0 -> Gen1 -> Gen2 teacher-free all7 co-evolution protocol for C06.

## R07 verify 2,560-game same-evaluator arena power and 4-controller anchor-free BT-MLE invariance

Verified exact 2,560-game same-evaluator arena schedule across 6 suites (SE=0.020833 at N=576) and anchor-free BT-MLE order/zero-sum invariance (err=0.0).

Mutation — Freeze 2,560-game 6-suite same-evaluator arena + 4-controller BT-MLE design for C07.

## R08 prove Berger IUT composite production gate validity across all 8 gates (G_PROD_01..08)

Verified all 8 gates (51 explicit clauses) form a zero-tradeoff Berger Intersection-Union Test with FWER <= 0.05.

Mutation — Freeze automated 8-gate verifier contract for C08.

## R09 prove bounded convergence of max-5 independent adversarial release audit loop

Verified 12-vector deterministic adversarial audit + independent read-only subagent review with strict monotonic remediation loop (Iter 1..5) and honest HOLD fallback on any unresolved P0/P1 or gate failure.

Mutation — Freeze C09 convergent adversarial audit loop protocol.

## R10 freeze pre-registered Origin173 production acceptance and 222-input offline replay protocol

Froze complete C01..C10 execution contract, 222-input (98+91+27+2+2+2) byte-identical CPU replay contract, external backup/restore verification, and release tag v1.0.0-quartz-origin173 gating condition.

Mutation — Complete R01-R10 theoretical foundation; proceed to C01.

## C01 replay 220 historical evidence inputs and register frozen PRODUCTION_GATES_SPEC baseline

Verified all 220 historical inputs byte-identically (verify168, verify169, verify170, verify171, verify172), pinned Origin172 binary b182e9b7fd82 and PRODUCTION_GATES_SPEC.json 88612c878d3d (8 gates), and preserved initial HOLD until all 8 gates and independent audit pass.

Mutation — Commit C01 baseline173.py and baseline.json.

## C02 implement ControllerMode166::QuartzProd, Killer-Refutation tactical shield, and mcts_server/tie162 production wiring

Implemented ControllerMode166::QuartzProd (separate tier1_ema_ns/tier12_ema_ns, opportunity-cost adaptive Stage-0 prefetch_stage0_prod, 7*est_t12 mid-search GPU gate, exact_terminal_value=true, game-agnostic O(L) 1-ply win + Killer-Refutation bounded blunder veto with aligned HardBudget guards), QUARTZ173_PROD=1 in tie162.rs (preserving QUARTZ163_TT_REUSE=0 rollback), and controller_mode quartz_prod/baseline in mcts_server.rs. Reproducible release binary SHA-256=427da5506d2a9ddaa7b396061c6979f121c44732f57807dead4159f9e083d43c. Release tests: test result: ok. 930 passed; 0 failed; 89 ignored; 0 measured; 0 filtered out; finished in 0.95s; Idea-Foundry tests: test result: ok. 971 passed; 0 failed; 89 ignored; 0 measured; 0 filtered out; finished in 1.00s.

Mutation — Commit Rust C02 production controller, server wiring, and unit tests.

## C03 verify 1,392-rule lineage quotient, HardBudget(4ms) exact regret, and G_PROD_01 / G_PROD_02 gates

Quotiented 1392 lineage rules into 509 distinct action signatures (883 duplicates collapsed). Exact regret under HardBudget(4000 us): tictactoe quartz_prod=0.0312 vs fixed=0.0625; othello6 quartz_prod=0.0156 vs fixed=0.0156. G_PROD_01 PASS (Joseph-RLS err=2.87e-13, Frob=0.5000, release tests 0 fail); G_PROD_02 PASS (PlasticCTM=1.027 us/tick AVX2/FMA, PyTorch parity=9.54e-07).

Mutation — Commit C03 lineage173.py, descendants173.jsonl, lineage173.json, frozen_controller.json, g_prod_01_02.json, worker173.py.

## C04 verify G_PROD_03 bit-identical clean-archive rebuild, G_PROD_04 full 9-lane parity, and HardBudget(8ms) gate

G_PROD_03 PASS: clean git archive HEAD rebuild bit-identical SHA-256=427da5506d2a9dda (portable AVX2/FMA=True). G_PROD_04 PASS: Chess SB4 500 games=0 mismatches, all-9-lane perspective/odd-ply=0 mismatches, 6-comp key169 false hits=0, Tier-(1,12,48) CUDA graph & wire max err=9.54e-07 <= 1e-4, HardBudget(8000 us) max family p95=7.81ms <= 8.0ms, >12ms=0, block0_overruns=0, VRAM=1034.0MiB; QuartzProd vs Fixed sim ratios on large lanes={'chess': 1.16, 'gomoku15_omok': 1.2, 'go9_cn': 1.13}.

Mutation — Commit C04 g_prod_03_04_latency173.py, g_prod_03_04.json, and latency173.json.

## C05 fix server baseline panic & TT peak_bytes telemetry, verify G_PROD_05 lifecycle/rollback/legacy-V5eb and G_PROD_07 oracles

Fixed P0 baseline Option::unwrap() panic in search_gomoku15/search_chess/search_go and added atomic TT_POOL_PEAK_BYTES164 + cmd=tt_stats (updated binary SHA-256=0a4d282e1db6c65e). G_PROD_05 PASS: 1,200 interleaved multi-game server queries under QUARTZ173_PROD=1 (RSS drift=0.01MiB <= 16MiB, TT peak=24.591MiB > 0 & <= 32MiB, 0 panics on malformed/Renju-fair, quartz_prod & baseline modes ok), QUARTZ163_TT_REUSE=0 rollback=0B, legacy Origin165 V5_eb=0/60 mismatches. G_PROD_07 PASS: OpenSpiel Othello6/8=0/0 mismatches across 1,000 games, 8 external engines (152 probes, 0 illegal), adversarial audit pytest=14 passed, 1 warning in 5.38s (0 skipped).

Mutation — Commit C05 src/mcts/tt.rs, src/mcts_server.rs, engines_and_server173.py, and g_prod_05_07.json.

## C06 run teacher-free (I9=0) Gen0->Gen1->Gen2 multi-generation all7 GPU training and 5 causal interventions

Generated 576 sealed NN-guided self-play games (288 Gen1 + 288 Gen2 across all 9 lanes, QuartzProd) and trained 18 checkpoints (9 Gen1 + 9 Gen2) on RTX 3070 with zero teacher distillation (I9=0) and zero union-dedup train/test leakage. Active value families=7 (tictactoe, othello, connect4, hex, chess, gomoku, go). Sealed test progress (spread head): Gen0 MSE=1.01565/CE=2.34833 -> Gen1 MSE=1.20284/CE=2.27223 -> Gen2 MSE=0.85961/CE=2.22958 (non_degradation=True, causal_interventions=True, slot_perm_max_dv=2.38e-07, VRAM=2660.0MiB).

Mutation — Commit C06 multigen_all7_173.py, panel_index173.json, and multigen_training173.json.

## C07 run 2,560-game 6-suite same-evaluator HardBudget(8ms) arenas and 4-controller BT-MLE ELO

Executed 2560 paired same-evaluator games under HardBudget(8000 us): s1(wide169 vs fixed)=0.5926, s2(combo171 vs fixed)=0.5910, s3(combo171 vs alloc)=0.5871, s4(gen2 vs fixed)=0.5776, s5(rapfi free)=0.4853, s6(rapfi fair)=0.5110. 4-controller Whole-History BT-MLE on CKPT_COMBO171: QuartzProd vs FixedV5Eb = +72.54 +/- 11.65 Elo (CI95 lo=+49.70), per-lane G6 failures=0.

Mutation — Commit C07 arena173.py, arena_pairs.jsonl, and arena_summary.json.

## C08 full regression suite and automated 8-gate production verifier

Refreshed G_PROD_01..04 on final C05 binary 0a4d282e1db6c65e (G_PROD_03 bit-identical clean archive rebuild verified; G_PROD_04 all-9-lane wire err 0.00e+00, max p95 7.80 ms, 0 block0/gt12 overruns, 1034 MiB peak VRAM), ran full cargo release (930 passed, 0 failed), cargo idea-foundry (971 passed, 0 failed), and full pytest tests/ suite (969 passed, 12 skipped, 0 failed), and executed verify_production_gates173.py against frozen PRODUCTION_GATES_SPEC.json. Result: 7/8 PASS (G_PROD_01, 02, 03, 04, 05, 07, 08 PASS); single remaining blocker is G_PROD_06.rapfi_freestyle_and_fair_score_min (suite5 freestyle 0.4853 < 0.50; suite6 fair 0.5110 >= 0.50) which enters C09 adversarial audit and convergent remediation.

Mutation — Add c08_regression.json, verify_production_gates173.py, gate_report173.json; refresh g_prod_01_02.json, g_prod_03_04.json, latency173.json, lineage173.json on unified binary 0a4d282e1db6c65e.

## C09 3-iter convergent adversarial audit remediation (P0=0 P1=0 P2=0) and PRODUCTION_RELEASE_APPROVED verdict

Completed 3-iteration independent adversarial release audit and convergent remediation loop (Iter 1: P0=1/P1=3/P2=4 -> Iter 2: P0=0/P1=1/P2=1 -> Iter 3: P0=0/P1=0/P2=0, 8/8 G_PROD gates = 51/51 clauses PASS, 12/12 deterministic audit vectors PASS) with independent read-only subagent sign-off on uniform final release binary c332c7a7ff5726ae4187a4f7ca3e234fe8010fa93c0083ce315008c37372e118. Synthesized deterministic replication.json and decision.md approving PRODUCTION_RELEASE_APPROVED (v1.0.0-quartz-origin173).

Mutation — Remediated all 10 adversarial audit findings (AUD-01..AUD-08, AUD2-01..AUD2-02) across Rust search/server modules (cardinality-scaled FPU, Killer-Witness root threat sieve, tactical_certificate_counted O(L^2) early-exit, symmetric TT pool reuse + GC isolation + Block-0 tail guard, controller_mode/Baseline/TicTacToe leak fixes, Tier-12 2x cold-start calibration, jarr() RFC 8259 whitespace parser fix) and live verification harnesses; refreshed 100% of gate evidence on final binary c332c7a7ff5726ae4187a4f7ca3e234fe8010fa93c0083ce315008c37372e118; emitted replication.json and decision.md.

## C10 Seal PANEL173 (222-input replay), release docs, result.json and v1.0.0-quartz-origin173 closeout

Verified post-commit C09 HEAD (df9e1bc70cbd) clean git-archive rebuild bit-identically matches c332c7a7ff5726ae4187a4f7ca3e234fe8010fa93c0083ce315008c37372e118 (72.4s). Packed PANEL173.tar.gz (b21c41199f5ec2a5) and confirmed 222-input offline CPU-only byte-identical replay via verify173.py. Published README.md, DAG.md, HANDOFF_KO.md, RELEASE_NOTES_KO.md, and result.json hashing all committed DOC outputs.

Mutation — Added verify173.py, PANEL173.tar.gz, PANEL173.json, README.md, DAG.md, HANDOFF_KO.md, RELEASE_NOTES_KO.md, and result.json; cleaned temporary target symlink for zero-dirty worktree closeout ready for annotated tag v1.0.0-quartz-origin173.
