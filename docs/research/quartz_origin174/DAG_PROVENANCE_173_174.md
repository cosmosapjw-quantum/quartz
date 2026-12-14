# QUARTZ Origin173 & Origin174 — Reconciled DAG Provenance & Attempt History (`[P1-04]`)

## 1. Origin173 Provenance Reconciliation (`R01–C10`, Preserving Immutable Origin173 Records)

Origin173 (`b66c03887ea3c16d7f7034089a3f86016999ec5b`, tag `v1.0.0-quartz-origin173`) contained a label misalignment between `docs/research/quartz_origin173_prod_release_20261214/DAG.md` and actual `R02–R08` commits / `theory173.py` functions (`[P1-04]`). The original Origin173 files remain completely untouched; the authoritative reconciled mapping (established in `R01` `claims.md`) is:

| Node | Origin173 Commit | Actual Commit Subject & `theory173.py` Function | Historical `DAG.md` Label | Status |
|---|---|---|---|---|
| `R01` | `15064b42` | `r01_production_release_invariants` (production invariants & spec freeze) | Production invariants & spec freeze | ALIGNED |
| `R02` | `1350a8a3` | `r02_avx2_fma_observer_latency_and_regret_bound` (AVX2/FMA observer & regret) | CPU PlasticCTM observer & exact regret (`G_PROD_01/02`) | **MISMATCH (reconciled)** |
| `R03` | `848f1f37` | `r03_stage0_opportunity_cost_dominance_theorem` (Stage-0 opportunity cost) | Tier-(1,12,48) calibration & HardBudget(8ms) | **MISMATCH (reconciled)** |
| `R04` | `7655ae9f` | `r04_game_agnostic_tactical_root_shield_soundness` (Tactical root shield) | 9-lane perspective / odd-ply & `key169` collision bound | **MISMATCH (reconciled)** |
| `R05` | `299f408d` | `r05_lineage_1392_quotient_and_recovery` (1,392-rule lineage quotient) | Server TT pool atomic peak cap & rollback | **MISMATCH (reconciled)** |
| `R06` | `ddb0eaae` | `r06_multigen_all7_teacher_free_leakage_theorem` (Teacher-free `all7` dedup) | 2,560-game same-evaluator arena & 4-ctrl BT-MLE | **MISMATCH (reconciled)** |
| `R07` | `4bd97ef8` | `r07_powered_2560_game_same_evaluator_and_bt_mle` (2,560-game arena & BT-MLE) | Teacher-free multi-gen `all7` co-evolution | **MISMATCH (reconciled)** |
| `R08` | `a2642139` | `r08_berger_iut_composite_production_gate` (Berger IUT composite gate) | External oracle parity matrix (`G_PROD_07`) | **MISMATCH (reconciled)** |
| `R09` | `44fa388b` | `r09_convergent_adversarial_audit_termination` (<=5-iter adversarial loop) | 12-vector adversarial release audit protocol | ALIGNED |
| `R10` | `75fafb5e` | `r10_pre_registered_production_acceptance_protocol` (`theory173.py` freeze) | Deterministic `proofs173.json` freeze | ALIGNED |
| `C01–C10` | `7ac6a617..b66c0388` | Coding, training, 2,560-game arena, regression, audit, `v1.0.0-quartz-origin173` | Same | ALIGNED |

## 2. Origin174 Multi-Attempt Execution & Honest Remediation Lineage (`attempt-1 -> attempt-2 -> attempt-3`)

Every attempt, failed gate, invalidation closure (`check_plan.py C03`), and binary SHA transition is preserved verbatim on branch `research/quartz-origin174-production` and orphan branch `evidence/quartz-origin174-production`:

- **Attempt 1 (`k = 1`, $\alpha_1 = 0.025$)**: Executed `N00`, `R01–R10`, `C01–C08` on binary `72dd2ba9...`. Fixed `[P0-01]`..`[P1-04]`, achieved `2,559/2,560` genuine terminations, `BT-MLE = +103.8 Elo`, `G_PROD_07 PASS`, but **failed `G_PROD_06A` per-lane floor** on `suite1_wide169:othello8` (`11/0/21`, `0.34375 < 0.40`) under contended Tier-12 latency (`est_t12*6 <= rem_ns` starved midgame GPU evals). Preserved honestly as `FAILED_GATE_REMEDIATING` (`dbfc2a77`), demoted panel to `DIAGNOSTIC_ONLY`, computed downstream invalidation closure (`C03 -> C04, C06, C07, C08, C09, C10, A01, A02, P01, P02`), advanced to `attempt-2`.
- **Attempt 2 (`k = 2`, $\alpha_2 = 0.05/6 = 0.008333$)**: Added `should_allow_stage0_tier12_174` & `has_cpu_ceiling_gpu_slack174` in `src/mcts/coevol166.rs` (`b31b5877`, binary `631c964a...`). Re-executed `C03, C04, C06, C07, C08`. Cured `suite1:othello8` (`0.3438 -> 0.6250`, `20/0/12`), **but regressed `suite1:othello6` to `9/2/21` (`0.3125 < 0.40`)** because Block-2+ mid-search PV Tier-12 fired on already Stage-0-saturated small frontiers (`L <= 11`), displacing exact 10-ply `ShortRollout` with untrained `CKPT_WIDE` depth-2/3 estimates. Preserved honestly as `FAILED_GATE_REMEDIATING` (`0ba54f41`), demoted panel to `DIAGNOSTIC_ONLY`, advanced to `attempt-3`.
- **Attempt 3 (`k = 3`, $\alpha_3 = 0.05/12 = 0.004167$)**: Enforced **Full-Frontier Saturation Principle (`leg_len > 11`)** on mid-search PV Tier-12 GPU dispatch (`cd16a342`, canonical binary `d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b`), matching existing `prefetch_frontier(root, ply, 11)`. Re-executed `C03, C04, C06, C07, C08, C09` with fresh `attempt-3` HMAC seeds:
  - `C04`: `117/117` bit-identical `VirtualClock174` parity, `max_lane_search_p95_ms = 7.807 ms`, `G_PROD_01/02/04/05` PASS.
  - `C07`: 36 causal GPU fits + 9 leak-free teacher-free (`I9=0`) multi-gen `all7` Gen2 fits (`G_PROD_06B` PASS, `mean` head `MSE 0.6097` best).
  - `C08`: 2,560 paired full-termination `--server` games (`2,557/2,560` genuine terminations, **`0` per-lane failures across all 6 suites**, `othello6 = 0.5625`, `othello8 = 0.5313`, `BT-MLE = +109.12 Elo [+85.73, +132.50]`) + `G_PROD_07` PASS.
  - `C09`: **51/51 frozen clauses PASS**, 2× bit-identical clean `git archive` rebuilds (`d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b`), Rust `933/933`, Foundry `974/974`, `probe_server` `40/40`, `pytest tests/` `992/992`, `verify173` `222/222`.

### Pre-C10 Verified Commit Ledger (`b66c03887ea3..HEAD` before C10 commit)
| Short SHA | Commit Subject |
|---|---|
| `3f4a3242` | plan(quartz): hand off Origin174 from verified 173 defects through audited production release |
| `c3ff9875` | origin174(attempt-1/N00): establish Origin174 baseline, reconcile RTX 3070 hardware docs, and reproduce all 6 Origin173 audit defects |
| `c6f4b83d` | origin174(attempt-1/R01): R01: fix QUARTZ research motivation, 4-sort epistemic claim lattice, and reconcile Origin173 DAG provenance |
| `f0991deb` | origin174(attempt-1/R02): R02: audit primary literature assumptions and explicit QUARTZ failure counterexamples |
| `688d54e1` | origin174(attempt-1/R03): R03: formalize RFC 8259 request quotient semantics and 9-lane canonical state validation |
| `a6932494` | origin174(attempt-1/R04): R04: prove block-induction search path equivalence between --server and --coevol166 |
| `b7cde7d8` | origin174(attempt-1/R05): R05: reconstruct 1,392-rule lineage, verify clone invariance, and derive QuartzVoiLc174 candidate |
| `ec8782b6` | origin174(attempt-1/R06): R06: derive Manski censoring bounds, re-aggregate 2,560 Origin173 games, and specify finite termination |
| `f892e19c` | origin174(attempt-1/R07): R07: formalize 36-fit causal 2x3 QCN training design and game-legal symmetry isolation |
| `f465c5ea` | origin174(attempt-1/R08): R08: resolve Berger IUT gaps and verify weighted Hoeffding sequential alpha-spending |
| `06f021b9` | origin174(attempt-1/R09): R09: specify 6 adversarial fault counterexamples and DAG invalidation closures |
| `0fb15f18` | origin174(attempt-1/R10): R10: seal pre-registered Origin174 protocol, HMAC seed commitments, and v1.0.1 target contract |
| `2d81707e` | origin174(attempt-1/C01): C01: add zero-trust raw-byte verifier, 9 fault-injection tests, and preserved Origin173 red test |
| `4a7b71cc` | origin174(attempt-1/C02): C02: replace string-scan JSON boundary with strict RFC 8259 parser & 9-lane validation (fixes P0-01) |
| `6b7a0817` | origin174(attempt-1/C05): cross-generation zero-leakage split and game-legal symmetry canonicalizer |
| `5e614e0c` | origin174(attempt-1/C03): unify --server and --coevol166 shared search dispatch across all 9 lanes with QuartzVoiLc174 |
| `378f6747` | origin174(attempt-1/C03): seal VirtualClock174 est_t12 determinism and CPU-only margin guard on canonical binary |
| `caf33383` | origin174(attempt-1/C04): verify 117/117 virtual-clock path parity, serial GPU 8ms server latency, and G_PROD_01..05 |
| `b0e47ae4` | origin174(attempt-1/C06): clone-normalized MathHarness update, exploratory evaluation, and immutable deployment candidate freeze |
| `09d8f55d` | origin174(attempt-1/C07): 36-fit matched-budget causal GPU training and leak-free teacher-free multi-gen all7 co-evolution |
| `dbfc2a77` | origin174(attempt-1/C08): preserve attempt-1 2,560-game server arena evidence (G_PROD_06 othello8 lane floor failure under load -> remediate C03 in attempt-2) |
| `b31b5877` | origin174(attempt-2/C03): fix contended medium-frontier Stage-0 & CPU-ceiling-slack Tier-12 GPU dispatch and rebuild canonical attempt-2 binary |
| `cff4fcd4` | origin174(attempt-2/C04): revalidate 117/117 virtual-clock parity, serial GPU 8ms server latency, and G_PROD_01..05 on attempt-2 binary |
| `806f8c2a` | origin174(attempt-2/C06): revalidate clone-normalized MathHarness, exploratory arena, and candidate freeze on attempt-2 binary |
| `7f897aca` | origin174(attempt-2/C07): revalidate 36-fit matched-budget causal GPU training and leak-free teacher-free multi-gen all7 on attempt-2 binary |
| `0ba54f41` | origin174(attempt-2/C08): preserve attempt-2 suite1 early failure (othello8 fixed to 0.6250, othello6 regressed to 0.3125 via L<=11 mid-search PV GPU pollution -> remediate C03 in attempt-3) |
| `cd16a342` | origin174(attempt-3/C03): enforce Full-Frontier Saturation (leg_len > 11) on mid-search PV Tier-12 GPU dispatch and rebuild canonical attempt-3 binary |
| `d8059874` | origin174(attempt-3/C04): revalidate 117/117 virtual-clock parity, serial GPU 8ms server latency, and G_PROD_01..05 on attempt-3 binary |
| `44864bc7` | origin174(attempt-3/C06): revalidate MathHarness, exploratory arena + CKPT_WIDE othello6/8 check, and candidate freeze on attempt-3 binary |
| `f3828acf` | origin174(attempt-3/C07): revalidate 36-fit matched-budget causal GPU training and leak-free teacher-free multi-gen all7 on attempt-3 binary |
| `11f6fc67` | origin174(attempt-3/C08): verify attempt-3 2,560-game full-termination server arena (k=3, alpha_3=0.05/12, 0 lane failures) and G_PROD_07 oracles |
| `73ea1faa` | origin174(attempt-3/C09): verify 2x clean-archive bit-identical rebuild (G_PROD_03), full Rust/Foundry/pytest/222-input regression (G_PROD_08), and 51/51 frozen clauses on attempt-3 binary |

*(Note: The immutable `C10` Release Candidate commit itself is recorded externally via `git tag v1.0.1-quartz-origin174` and `evidence/quartz-origin174-production` receipts so no commit embeds its own hash.)*
