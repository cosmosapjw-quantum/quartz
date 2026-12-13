
## R01 Audit root mission, historical anchors and gate scope

Quartz Origin170, 2026-12-13. Verified clean local/remote parent HEAD 4f2432294b7d32d5e6fd49d37c9f84a053f6da8e (tree ffa1399b066c44d41ea0864f0a98ebc9eddf9859) and RESTORE169.json (bundle 6cc80075..., raw d42fc4fc..., fsck=true). Re-verified initial 15f3a198 README (adaptive root risk, P_flip stopping, prior refresh, zero per-game tuning), af2f4c19/79ed984b scoped Gomoku7 P2 evidence, 1a5b0e64 OpenSpiel perspective/observer isolation fix, Origin165 G1-G7+G5d, Origin167 GATE_STATUS167.json (G_PROD_01/03/07/08 passed/with-skips; G_PROD_02/04/05/06 NOT_VERIFIED without committed verbatim thresholds), and actual RTX 3070 8 GiB hardware superseding stale AGENTS.md 5070 Ti inventory. Assumptions: latency compliance, real-time strength, downstream learning, and production HOLD are strictly separated. Counterexample against transfer conflation: historical Gomoku7 P2 (48.4% NN evals, 600 games) does not certify multi-game 8 ms wall-clock budgets. Lineage: 15f3a198 -> af2f4c19 -> 79ed984b -> 1a5b0e64 -> c9fadfad -> abdf8fa0 -> 4f243229.

Mutation — Audit G_PROD_01..08 provenance against live source consumption paths while keeping production HOLD invariant across latency experiments.

## R02 Prove two-tier cache quotient isomorphism and pass-ply counterexamples

Proposition R02.1 (Quotient-Then-Exact Cache Equivalence): For composite key k=(h(k), b(k)) with header h=(lane_id, encoder_rev, weights_digest, player, ply, tt_hash) and canonical payload b=input_bytes169(planes_f32_le, ply, n_actions, legal_order), checking h in an auxiliary header-count map before allocating/constructing b and testing full k in HashMap<StaticGpuCacheKey166,_> is functionally isomorphic to direct lookup (0 false hits even under forced tt_hash collisions; 0 false misses; O(1) zero-alloc miss fast-path). Verification (theory170.py R02): 9/9 probes matched exact lookup (1 hit, 8 misses, 5 fast header rejects, 0 aliasing under 1-ULP FP32, legal permutation, n_actions, ply, player, rev, weights, lane mutations). Counterexample: Othello forced pass increments chronological ply while disc count sum(obs)-4 stays constant (gap=1 in exp_f_learning167.py:21), and same board at different ply shifts NN input G[1]=ply/max_ply. Mission preserved: exact evaluator parity with zero per-game rules hacks. Lineage: Origin166 StaticGpuCache166 -> Origin169 key169.

Mutation — Gate StaticGpuCache166 misses by an exact O(1) header-count pre-index before invoking encode_planes() and legal_moves().

## R03 Derive length-checked IEEE-754 binary framing and multi-root queuing law

Proposition R03.1 (Length-Checked IEEE-754 Wire Bijection): Fixed-header binary request QZ170B01 (24B header + per-item 16B header + u32 legal_order + le-f32 planes) and packed binary response QZ170R01 (24B header + per-item n_legal, f32 value, f32[n_legal] policy + optional 20B timing trailer) preserve IEEE-754 f32 bit patterns with 0-ULP drift and exact legal move ordering while rejecting any truncated/oversized frame before tensor mutation. Verification (theory170.py R03): Omok15 1-item frame 15,360B round-tripped at 0-ULP diff with non-sorted legal order preserved; truncated frame rejected. Queuing counterexample: M=8 concurrent roots with unbounded wait window tau_w=6.0ms lifts batch throughput yet produces 9.20ms per-request latency (>8ms), whereas bounded tau_w=0.15ms holds per-request latency at 3.35ms. Mission preserved: isolates real transport/pack overhead without altering MCTS semantics. Lineage: Origin169 C09 single-buffer JSON write_request169 -> Origin170 QZ170B01/QZ170R01 direct Unix socket.

Mutation — Replace JSON+bridge pipe hops with direct UnixSocket length-checked IEEE-754 binary frames and bounded-window multi-root coalescing.

## R04 Derive common hard-budget stopping guard vs dynamic bank asymmetry

Proposition R04.1 (Dynamic Bank Asymmetry & Hard-Cap Stopping): In Origin169 arena, signed_switch multiplied remaining nominal bank by 9/5 vs 1 for fixed; after 5 early stops at 2ms over a 20-move game (8ms nominal), arm A dynamic allocation inflates to 18.0ms while arm B stays at 8.0ms (verified in theory170.py R04), confounding over-8ms with over-allocation. Moreover, unguarded block launch at 7.9ms with 0.8ms block cost systematically overshoots to 8.7ms. HardBudget law: assign identical 8000us hard budget to both arms, execute mandatory Block 0 completely and log mandatory_block0_overrun, warmup_ms, and deadline_miss explicitly, and enforce post-Block-0 per-block and inter-simulation stopping guard t_elapsed + c_hat + delta_guard <= B. Mission preserved: honest real-time accounting matching 15f3a198 adaptive stopping. Lineage: Origin169 C09 move_times169 -> Origin170 HardBudget mode.

Mutation — Implement a symmetric hard per-move deadline mode with explicit block-0 overrun telemetry and post-block-0 inter-simulation guard.

## R05 Decompose pure conditional VOI, prefix tree synergy and single-block substitution

Proposition R05.1 (Three-Way Same-Root Option Decomposition): On matched cloned root trees, delayed gain after q0 decomposes identically as E[U(q0,d)-U(q0)] = E[U(q0,d)-U(q0,r*)] (pure conditional VOI) + E[U(q0,r*)-U(direct r*)] (prefix tree-state synergy) + E[U(direct r*)-U(q0)] (single-block substitution). Exact-fraction counterexample (theory170.py R05): delayed_no_switch = 1/2 > 0 while pure_conditional_voi = 0, prefix_synergy = 0, and net utility of skipping q0 (direct q2) beats two-block (q0, d) by +1/10 at cost price rho=1/10. Assumptions: identical post-decision CRN continuation law applied to all branches of the same root. Mission preserved: tests whether extra computation genuinely creates adaptive decision value rather than fixed-depth substitution. Lineage: Origin169 R03-R07 option169.py -> Origin170 counterfactual_fork170.

Mutation — Clone root MCTS trees across all six branches {stop, q0, direct_q2, (q0,q0), (q0,q1), (q0,q2)} under identical CRN rollouts to isolate pure conditional VOI.

## R06 Bound proxy-mismatch regret between deeper CPU q2 and incremental GPU prefetch

Proposition R06.1 (Proxy-to-GPU Regret Bound): Substituting live incremental GPU frontier evaluation (true gain g_gpu, cost c_gpu) for an observer channel calibrated on CPU ShortRollout(20) proxy (g_cpu, c_cpu) incurs net-utility regret bounded sharply by |g_gpu - g_cpu| + rho * |c_gpu - c_cpu|. Verification (theory170.py R06): exhaustive 648-point grid check gave max bound violation 0.0. Counterexample: a positive CPU proxy gain (+0.05 at 0.4ms) mis-triggers an expensive GPU prefetch (+0.01 at 2.0ms), yielding negative net value. Operational rule: calibrate live q2_gpu separately and hold any unverified or zero-crossing continuation controller in shadow status. Mission preserved: CPU PlasticCTM observes only; mathematical controller refuses uncalibrated GPU triggers. Lineage: Origin168 signed_switch -> Origin169 R08 -> Origin170 live q2_gpu calibration.

Mutation — Measure live GPU incremental prefetch cost-gain directly on cloned roots and retain unverified continuation triggers in shadow mode.

## R07 Formalize action-signature equivalence quotient and component ablation over 1,331 rules

Proposition R07.1 (Clone-Invariant Action-Signature Quotient): Partitioning the 1,331 lineage rules (1,311 Origin169 descendants + 20 Origin169 R01-C10 stage mutations) by observed decision vector sigma(c) in {-1,0,1,2}^n and weighting each equivalence class with uniform class prior 1/|sigma(c)| times exp(score) yields strictly clone-invariant class probability mass (theory170.py R07: k=1 vs k=50 identical clones gives class mass 0.5024999792, error 0.0). Counterexample: naive rule-level weighting lets 50 syntactic clones of one rule absorb >98% posterior mass with zero new data. Isolate salvaged components from failed ancestors via single-feature deletions (-lifetime, -visit_gap, -prior_switch) across 4 separate MathHarness ledgers (cost, value, policy, arena) with parent_requalified=False. Mission preserved: zero duplicate evidence, no unearned historical credit. Lineage: Origin166 1,271 -> Origin168 1,291 -> Origin169 1,311 -> Origin170 1,331.

Mutation — Quotient all 1,331 lineage descendants by exact action-vector signature and evaluate single-feature deletions across four isolated endpoint ledgers.

## R08 Derive dihedral/reflection orbit deduplication and 4-panel 2x2 nested source estimator

Proposition R08.1 (Symmetry-Orbit Leakage & Nested Panel Estimator): Exact (player, planes, sorted_legal) deduplication fails to catch up to 7 non-identity dihedral D4 equivalents on square boards (tictactoe, othello6, othello8, gomoku7, gomoku15_omok, go9_cn) and Z2 mirror/transpose equivalents on gravity_connect4 and hex5. Verification (theory170.py R08): 90-degree rotated 7x7 board bypassed exact equality yet collided under D4 canonical orbit hashing. Experimental estimator: P=4 independent generation panels with S=3 nested initialization seeds under a 2x2 (policy_source x value_source) factorial using each state genuine labels, reporting per-panel outcomes, common5, common4 (excluding Connect4), all LOFGO signs, and symmetric extended-ply Chess/Go9 completion. Mission preserved: shared network, zero teacher distillation, zero per-game HPO. Lineage: Origin168 split -> Origin169 2-panel -> Origin170 4-panel symmetry-clean N04/N07.

Mutation — Filter train-vs-eval leakage by canonical D4/Z2 board symmetry orbits and run a 4-panel x 3-seed 2x2 policy/value source factorial.
