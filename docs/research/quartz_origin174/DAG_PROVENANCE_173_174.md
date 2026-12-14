# QUARTZ Origin173 & Origin174 — Reconciled DAG Provenance & Attempt History (`[P1-04]`)

## 1. Origin173 Provenance Reconciliation (`R01–C10`, Preserving Immutable Origin173 Records)

Origin173 (`b66c03887ea3c16d7f7034089a3f86016999ec5b`, tag `v1.0.0-quartz-origin173`) contained a label misalignment between `docs/research/quartz_origin173_prod_release_20261214/DAG.md` and actual `R02–R08` commits / `theory173.py` functions (`[P1-04]`). The original Origin173 files remain completely untouched; below is the exact git-verified mapping reproduced from `docs/research/quartz_origin174/claims.md`:

| Stage | Commit SHA | Actual Git Commit Subject | Actual `theory173.py` Symbol | Origin173 `DAG.md` Label | Status |
| :---: | :---: | :--- | :--- | :--- | :---: |
| `R01` | `f474053ecafe` | origin173 R01 confirm original QUARTZ motivation and freeze PRODUCTION_GATES_SPEC.json (G_PROD_01..08) | `main['R01'] origin_motivation + PRODUCTION_GATES_SPEC.json` | Frozen `PRODUCTION_GATES_SPEC.json` (`88612c87...`, 8 gates / 51 clauses) & `common173.py` | ALIGNED |
| `R02` | `30b84c3bd738` | origin173 R02 prove Tier-1 vs Tier-12 EMA separation theorem eliminating 4.0x GPU cost misestimation | `r02_tier1_vs_tier12_ema_separation_theorem` | Joseph-RLS PSD stability & PlasticCTM Frobenius clamp invariant | **MISMATCH (reconciled)** |
| `R03` | `1b9cf7858bf3` | origin173 R03 prove Stage-0 Tier-1-only opportunity-cost dominance on expensive-GPU wide lanes | `r03_stage0_opportunity_cost_dominance_theorem` | Tier-(1,12,48) calibration & HardBudget(8ms) anytime stopping contract | **MISMATCH (reconciled)** |
| `R04` | `7655ae9fcfe9` | origin173 R04 prove game-agnostic tactical root shield soundness and HardBudget(8ms) invariance | `r04_game_agnostic_tactical_root_shield_soundness` | 9-lane perspective / odd-ply invariance & 6-component `key169` collision bound | **MISMATCH (reconciled)** |
| `R05` | `299f408da2f8` | origin173 R05 prove 1,392-rule clone-invariant lineage quotient and 4-component recovery attribution | `r05_lineage_1392_quotient_and_recovery` | Server TT pool atomic peak cap & instant rollback equivalence | **MISMATCH (reconciled)** |
| `R06` | `ddb0eaae6949` | origin173 R06 prove teacher-free (I9=0) multi-generation all7 leakage-free union deduplication | `r06_multigen_all7_teacher_free_leakage_theorem` | Same-evaluator powered arena design (2,560 paired games) & 4-ctrl BT-MLE gauge | **MISMATCH (reconciled)** |
| `R07` | `4bd97ef8c225` | origin173 R07 verify 2,560-game same-evaluator arena power and 4-controller anchor-free BT-MLE invariance | `r07_powered_2560_game_same_evaluator_and_bt_mle` | Teacher-free (`I9=0`) multi-generation `all7` co-evolution & causal intervention spec | **MISMATCH (reconciled)** |
| `R08` | `a26421393bed` | origin173 R08 prove Berger IUT composite production gate validity across all 8 gates (G_PROD_01..08) | `r08_berger_iut_composite_production_gate` | External oracle parity matrix (OpenSpiel, 8 engines, Rapfi 305-board Renju) | **MISMATCH (reconciled)** |
| `R09` | `44fa388bf86c` | origin173 R09 prove bounded convergence of max-5 independent adversarial release audit loop | `r09_convergent_adversarial_audit_termination` | 12-vector adversarial release audit & <=5-iteration convergent loop protocol | ALIGNED |
| `R10` | `75fafb5e899d` | origin173 R10 freeze pre-registered Origin173 production acceptance and 222-input offline replay protocol | `r10_pre_registered_production_acceptance_protocol` | Deterministic `theory173.py` -> `proofs173.json` (`R01..R10` all PASS) | ALIGNED |
| `C01` | `7ac6a617b9bd` | origin173 C01 replay 220 historical evidence inputs and register frozen PRODUCTION_GATES_SPEC baseline | `N/A (coding/release stage)` | Historical 220-input byte-identical baseline (`baseline.json`) | ALIGNED |
| `C02` | `86988d5a385b` | origin173 C02 implement ControllerMode166::QuartzProd, Killer-Refutation tactical shield, and mcts_server/tie162 production wiring | `N/A (coding/release stage)` | `ControllerMode166::QuartzProd`, `QUARTZ173_PROD=1`, server `controller_mode` | ALIGNED |
| `C03` | `b8c38d7e854f` | origin173 C03 verify 1,392-rule lineage quotient, HardBudget(4ms) exact regret, and G_PROD_01 / G_PROD_02 gates | `N/A (coding/release stage)` | 1,392 -> 509 lineage quotient, PlasticCTM AVX2/FMA, exact regret (`G_PROD_01/02`) | ALIGNED |
| `C04` | `63c3ec56fb62` | origin173 C04 verify G_PROD_03 bit-identical clean-archive rebuild, G_PROD_04 full 9-lane parity, and HardBudget(8ms) gate | `N/A (coding/release stage)` | Clean-archive build, 9-lane parity, HardBudget(8ms) (`G_PROD_03/04`, `latency173.json`) | ALIGNED |
| `C05` | `6b06369f87ec` | origin173 C05 fix server baseline panic & TT peak_bytes telemetry, verify G_PROD_05 lifecycle/rollback/legacy-V5eb and G_PROD_07 oracles | `N/A (coding/release stage)` | Server lifecycle/TT peak/rollback + OpenSpiel/8 engines (`G_PROD_05/07`) | ALIGNED |
| `C06` | `707b6ee97d1b` | origin173 C06 run teacher-free (I9=0) Gen0->Gen1->Gen2 multi-generation all7 GPU training and 5 causal interventions | `N/A (coding/release stage)` | Teacher-free `all7` Gen0->Gen1->Gen2 (18 ckpts, 36 panels, `multigen_training173.json`) | ALIGNED |
| `C07` | `2e0ba019e161` | origin173 C07 run 2,560-game 6-suite same-evaluator HardBudget(8ms) arenas and 4-controller BT-MLE ELO | `N/A (coding/release stage)` | 2,560-game same-evaluator arenas & 4-ctrl BT-MLE (`arena_pairs.jsonl`, `arena_summary.json`) | ALIGNED |
| `C08` | `d38bbcefa118` | origin173 C08 full regression suite and automated 8-gate production verifier | `N/A (coding/release stage)` | Full Rust/Foundry/Pytest regression (`c08_regression.json`) & `verify_production_gates173.py` | ALIGNED |
| `C09` | `df9e1bc70cbd` | origin173 C09 3-iter convergent adversarial audit remediation (P0=0 P1=0 P2=0) and PRODUCTION_RELEASE_APPROVED verdict | `N/A (coding/release stage)` | 3-iter convergent adversarial audit (`P0=0, P1=0, P2=0`, `8/8 PASS`), `replication.json`, `decision.md` | ALIGNED |
| `C10` | `b66c03887ea3` | origin173 C10 Seal PANEL173 (222-input replay), release docs, result.json and v1.0.0-quartz-origin173 closeout | `N/A (coding/release stage)` | `PANEL173.tar.gz` (222-input replay), release docs, `result.json`, tag `v1.0.0-quartz-origin173`, `RAW173` & `RESTORE173` | ALIGNED |

## 2. Origin174 Multi-Attempt Execution & Honest Remediation Lineage (`attempt-1 -> attempt-2 -> attempt-3 -> attempt-4 -> attempt-5`)

Every attempt, failed gate/audit, invalidation closure (`check_plan.py`), and binary SHA transition is preserved verbatim on branch `research/quartz-origin174-production` and orphan branch `evidence/quartz-origin174-production`:

- **Attempt 1 (`k = 1`, $\alpha_1 = 0.05/(1\cdot 2) = 0.025$)**: Executed `N00`, `R01–R10`, `C01–C08` on binary `72dd2ba9...`. Fixed `[P0-01]`–`[P1-04]`, achieved `2,559/2,560` genuine terminations, `BT-MLE = +103.8 Elo`, `G_PROD_07 PASS`, but **failed `G_PROD_06A` per-lane floor** on `suite1_wide169:othello8` (`11/0/21`, `0.34375 < 0.40`) under contended Tier-12 latency (`est_t12*6 <= rem_ns` starved midgame GPU evals). Preserved honestly as `FAILED_GATE_REMEDIATING` (`dbfc2a77`), demoted panel to `DIAGNOSTIC_ONLY`, computed downstream invalidation closure (`check_plan.py C03`), advanced to `attempt-2`.
- **Attempt 2 (`k = 2`, $\alpha_2 = 0.05/(2\cdot 3) = 0.008333$)**: Added `should_allow_stage0_tier12_174` & `has_cpu_ceiling_gpu_slack174` in `src/mcts/coevol166.rs` (`b31b5877`, binary `631c964a...`). Re-executed `C03, C04, C06, C07, C08`. Cured `suite1:othello8` (`0.3438 -> 0.6250`, `20/0/12`), **but regressed `suite1:othello6` to `9/2/21` (`0.3125 < 0.40`)** because Block-2+ mid-search PV Tier-12 fired on already Stage-0-saturated small frontiers (`L <= 11`), displacing exact 10-ply `ShortRollout` with untrained `CKPT_WIDE` depth-2/3 estimates. Preserved honestly as `FAILED_GATE_REMEDIATING` (`0ba54f41`), demoted panel to `DIAGNOSTIC_ONLY`, advanced to `attempt-3`.
- **Attempt 3 (`k = 3`, $\alpha_3 = 0.05/(3\cdot 4) = 0.004167$)**: Enforced **Full-Frontier Saturation Principle (`leg_len > 11`)** on mid-search PV Tier-12 GPU dispatch (`cd16a342`, canonical binary `d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b`), matching existing `prefetch_frontier(root, ply, 11)`. Re-executed `C03, C04, C06, C07, C08, C09, C10, A01`:
  - `C04`: `117/117` bit-identical `VirtualClock174` parity, `max_lane_search_p95_ms = 7.807 ms` (`197` server queries), `G_PROD_01/02/04/05` PASS.
  - `C07`: 36 causal GPU fits + 9 leak-free teacher-free (`I9=0`) multi-gen `all7` Gen2 fits (`G_PROD_06B` PASS, `mean` head `MSE 0.6097` best).
  - `C08`: 2,560 paired full-termination `--server` games (`2,557/2,560` genuine terminations, **`0` per-lane failures across all 6 suites**; `suite1_wide169: othello6 = 0.5625 (16/4/12), othello8 = 0.4531 (14/1/17)`; `suite2: othello8 = 0.5469`; `suite3: othello8 = 0.5625`; `suite4: othello8 = 0.4219`; `BT-MLE = +109.12 Elo [+85.73, +132.50]`, direct `attempt-3`-only `+102.20 Elo`) + `G_PROD_07` PASS.
  - `C09`: **51/51 frozen clauses PASS**, 2× bit-identical clean `git archive` rebuilds (`d9879607b1cd4478e65045f028b3510fa3ac44e132d6129f8eb19a7ccb28043b`), Rust `933/933`, Foundry `974/974`, `probe_server` `40/40`, `pytest tests/` `992/992`, `verify173` `222/222`.
  - `A01`: Independent read-only adversarial audit (`956e9537-bc6f-420d-ba63-1dd1885409c1`) verified `P0 = 0` and zero code/binary/arena/training/spec/license `P1` defects, while catching 3 genuine `P1` documentation defects strictly inside `C10` docs (`[P1-A01-01..03]`, verdict `REJECTED`, preserved honestly on `EV` as `FAILED_AUDIT_REMEDIATING`).
- **Attempt 4 (`C10`-only Doc Respin; RC4 `961f688428fb`)**: Remediated all 3 `P1` documentation defects (`[P1-A01-01..03]`) with red-to-green doc & live post-extraction command regression (`22 passed` portable pytest + `40/40` probe). Independent re-audit (`attempt-4/A01`) confirmed all 3 prior `P1`s resolved while catching 1 newly introduced spec misquote (`[P1-A01-04]`: `KNOWN_LIMITATIONS_AND_ROLLBACK.md:L9` quoted `>= 45 / >= 20` instead of `>= 0.0 / >= -15.0`, preserved as `FAILED_AUDIT_REMEDIATING`).
- **Attempt 5 (`C10`-only Doc Respin; `check_plan.py C10 -> C10, A01, A02, P01, P02`; Hoeffding $k=3$ and binary `d9879607b1cd...` unchanged)**: Programmatically rendered frozen `G_PROD_06` BT-MLE thresholds (`>= 0.0 Elo`, `CI95 lo >= -15.0 Elo`) directly from `PRODUCTION_GATES_SPEC.json` (fixing `[P1-A01-04]`, audit convergence `3 -> 1 -> 0` P1s), verified red-to-green, resealed immutable RC, and executed `C10 -> A01 -> A02 -> P01 -> P02`.

### Pre-`attempt-5/C10` Verified Commit Ledger (`b66c03887ea3..HEAD` before `attempt-5/C10` commit)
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
| `e8aad204` | origin174(attempt-3/C10): seal immutable v1.0.1-quartz-origin174 release candidate docs and manifest |
| `961f6884` | origin174(attempt-4/C10): remediate A01 P1 documentation findings and reseal immutable v1.0.1-quartz-origin174 release candidate |

*(Note: The immutable `attempt-5/C10` Release Candidate commit itself is recorded externally via `git tag v1.0.1-quartz-origin174` and `evidence/quartz-origin174-production` receipts so no commit embeds its own hash.)*
