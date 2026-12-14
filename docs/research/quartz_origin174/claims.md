# R01 — Research Motivation, Epistemic Claim Lattice & Origin173 Provenance Reconciliation

## 1. Definitions, Mission Anchor & Drift Watchdog

- **Original Root Commit**: `15f3a1986a00d548d3da56dab8233b336e931aee` (`README.md`: *QUARTZ = Q-value Uncertainty-Adaptive Root-risk Tree search, Zero-tunable*).
- **Core Invariants**:
  1. Game-agnostic shared MCTS controller across all 7 game families / 9 lanes (`src/mcts/controller166.rs`, `src/mcts/coevol166.rs`).
  2. Q-value uncertainty and root decision risk drive adaptive compute allocation (`ControllerState166`, `Tie162::Eb`, `sieve_root_1ply_losses173`).
  3. CPU small neural models (`PlasticCTM`, `LSTM`, `CMM` in `src/mcts/observer166.rs`) are strictly observers/feedback providers — never action arbiters.
  4. GPU backbone uses shared **QCN (Quick-CapsNet)** (`QcnRtNet`, `K=16` capsules) + **Router Transformer** (`n_layers=2`) + **`local_mod` SE**, with value head ablation (`mean`, `spread`, `matched_mean`) separated cleanly.
  5. Zero teacher-student distillation (`I9 = 0`) and zero per-game Optuna hyperparameter tuning.
  6. Frozen 51-clause gate specification SHA-256 unchanged: `88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c`.

## 2. Deductive Proposition (4-Sort Non-Transferable Epistemic Claim Lattice)

Define four disjoint claim sorts $\mathcal{S} = \{\text{Product}, \text{Training}, \text{Strength}, \text{Theorem}\}$.
A verification predicate $V_s(\text{artifact}) \in \{\text{PASS}, \text{FAIL}, \text{INCONCLUSIVE}\}$.

- **Proposition R01.1 (Non-Transferability)**: No entailment holds between distinct sorts:
  $V_{\text{Product}} = \text{PASS} \not\Rightarrow V_{\text{Training}} = \text{PASS}$ and $V_{\text{Theorem}} = \text{PASS} \not\Rightarrow V_{\text{Strength}} = \text{PASS}$.
- **Counterexample (Origin173 Empirical Witness)**: Origin173 satisfied `G_PROD_01..08` (`51/51`) on `--coevol166` while failing `[P0-01]` (`"board" : [...]` whitespace), `[P0-02]` (`--server` `ShortRollout` bypass), `[P1-01]` (`Go9 224/224` censored), and `[P1-02]` (`Gen2 spread` trailing `mean`/`matched_mean` on Gen0-deduped eval).
- **Salvaged Component**: Origin165–173 separation of immutable specs vs mutable logs (`PRODUCTION_GATES_SPEC.json`).
- **Novel Theoretical Construction (absent from 1,392-rule corpus)**: 4-sort epistemic claim lattice with explicit falsifier-to-owner-node bijection enforcing that release notes cannot conflate product correctness, causal training gain, and playing-strength superiority.

## 3. Claim Registry, Falsifiers & Owning Nodes

| Claim Sort | Exact Statement | Falsification Observable | Owner Nodes |
| :--- | :--- | :--- | :--- |
| **Product Contract** | `--server` parses RFC 8259 JSON without silent empty-board fallback, runs shared production search across all 9 lanes, enforces legal moves & rollback | `probe_server.py` nonzero, illegal/occupied move, silent `ShortRollout` bypass, TT leak, rollback mismatch | `C02`, `C03`, `C04`, `C09`, `A01`, `P02` |
| **Playing-Strength Dominance** | Same-evaluator Quartz controller beats Fixed baseline on 7-family uniform terminal metric | Weighted Hoeffding `lower <= 0.50`, `C/N` censoring hides losses, evaluator digest mismatch, `G_PROD_06A` fail | `R06`, `R08`, `C08`, `A01` |
| **Training Causality** | Quartz-generated self-play data or capsule head yields lower terminal MSE / policy CE under matched compute | $\Delta_{\text{train}}(B) \le 0$, train/eval overlap `> 0`, unequal optimizer steps/terminals, `spread > mean` MSE | `R07`, `C05`, `C07`, `A01` |
| **Mathematical Theorems** | Finite-budget VOI monotonicity, parser quotient, search induction parity, clone-mass invariance, Hoeffding spending sum | Any numerical/algebraic counterexample in `theory174.py` | `R02`–`R10`, `C01` |

## 4. Reconciled Origin173 Provenance Table (`[P1-04]` Resolution — Original Files Preserved)

The original `docs/research/quartz_origin173_prod_release_20261214/DAG.md` is preserved untouched. Below is the exact commit-to-`theory173.py` correspondence verified from `git log db948944..b66c0388`:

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
