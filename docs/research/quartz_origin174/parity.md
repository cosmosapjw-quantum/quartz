# R04 — Search Path Equivalence Proof (`--server` vs `--coevol166` Arena)

## 1. Drift Watchdog
Checked against `15f3a1986a00d548d3da56dab8233b336e931aee` (`QUARTZ = Q-value Uncertainty-Adaptive Root-risk Tree search, Zero-tunable`); unifies `--server` and `--coevol166` onto one shared mathematical controller.

## 2. Exact Component Parity Mapping (`[P0-02]` Remediation Contract)

| Component | Origin173 `--coevol166` Arena | Origin173 `--server` `cmd="move"` (BUGGY) | Origin174 Shared `execute_shared_search174` (UNIFIED) |
| :--- | :--- | :--- | :--- |
| Lanes Supported | All 9 lanes | Only 4 (`tictactoe`, `chess`, `gomoku15`, `go`) | **All 9 lanes** via shared lane dispatch |
| Search Kernel | `run_coevol_search_ex` / `run_rapfi_search170` | `MctsEngine` + `QuartzController`/`FixedIterations` | **Exact same** `run_coevol_search_ex` / `run_rapfi_search170` |
| Evaluator | `BatchedGpuEval` (`StaticGpuCache166`) or `SharedRapfiEval170` | Hardcoded `ShortRollout::new(12)` | Attached GPU socket / Rapfi bridge (explicit error if `require_evaluator=true` & missing; honest telemetry when rollout-only) |
| FPU Reduction | `fpu_for_cardinality173(K)` (`K<=12: 0.0`, `K>=48: 0.25`) | Flat `0.25` for all $K$ | Shared `fpu_for_cardinality173(K)` (`K=12 -> 0.0`, `K=30 -> 0.125`, `K=48 -> 0.25`) |
| Root Tactical Shield | `find_immediate_win173` + `sieve_root_1ply_losses173` + `tactical_safe_veto173` | `meta_root_certificate` only | Shared 1-ply win + Killer-Witness sieve + safe-move veto |
| Observer | `ObserverModel166` / `ObserverState166` (`PlasticCTM`) | Unused | Shared `ObserverModel166` / `ObserverState166` with digest in response |
| Final Selection | `Tie162::Eb` + `select_best_safe_edge173` | `engine.best_move()` (visit count) | Shared `Tie162::Eb` + `select_best_safe_edge173` |
| TT Pool | `QUARTZ173_PROD=1` symmetric TT reuse + `QUARTZ164_TT_POOL_CAP_MIB` | Partial | Shared `tt.rs` pool with `QUARTZ163_TT_REUSE=0` rollback (`0 B`) |

## 3. Theorem R04.1 (Deterministic Trace Equivalence by Block Induction)

Let $\mathcal{K}(s, \theta, E, O, \omega, \tau, \text{TT})$ denote the unified search kernel `execute_shared_search174` parameterized by canonical state $s$, controller mode $\theta$, evaluator handle $E$ (with immutable `weights_digest`), observer model $O$ (with immutable `observer_digest`), PRNG seed $\omega$, deterministic virtual-clock / fixed-block schedule $\tau = (\tau_0, \tau_1, \dots)$, and initial TT state $\text{TT}_0$.

- **Base Case ($b = 0$)**: Both `--server` and `--coevol166` invoke $\mathcal{P}$ to produce the identical canonical state $s$, initialize the identical `MctsConfig` (`exact_terminal_value`, `fpu_for_cardinality173(K)`), run identical Stage-0 check (`find_immediate_win173` + Stage-0 prefetch), and execute identical Block-0 simulations under seed $\omega$ and initial $\text{TT}_0$, yielding identical tree state $T_0$, `safe_subset`, and observer state $O_0$.
- **Inductive Step ($b \to b+1$)**: Given identical $(T_b, O_b, \text{TT}_b)$ and identical virtual clock $\tau_b$, `ControllerState166::choose_action_with_context` is a pure function of $(T_b, O_b, \tau_b)$, selecting the identical `ComputeAction166`, executing identical simulations against $E$, and updating $(T_{b+1}, O_{b+1}, \text{TT}_{b+1})$ identically.
- **Conclusion**: Termination block $B^*$ and final selection `select_best_safe_edge173` / `Tie162::Eb` agree identically across `--server` and `--coevol166` (float diffs $\le 10^{-6}$ from JSON serialization precision).

## 4. Live Wall-Clock vs Virtual-Clock Distinction & Counterexample
- **Counterexample**: Under live `Instant::now()`, OS scheduler preemption of 1.5 ms on one call changes block count $B^*$ and visit counts, even when code paths are identical. Therefore **structural equivalence** MUST be proved under deterministic fixed-block / virtual-clock trace (`C04` parity harness), while **real-time latency SLA** (`HardBudget(8000 us)`) is measured separately on serial live GPU runs.
- **Time-Exhaustion Fallback**: If budget is exhausted during Block 0, `run_block_guarded_min(..., min_sims=2)` completes a minimal legal root evaluation and returns the best certified legal incumbent (never an unvalidated `0` or `leg[0]`).
- **Salvaged Element**: `run_coevol_search_ex` + `run_rapfi_search170` + `StaticGpuCache166` two-tier cache.
- **Novel Construction**: Virtual-clock trace injection (`VirtualClock174`) decoupling algorithmic path equivalence from OS wall-clock jitter.
- **Code Consumer & Observable**: `src/mcts/coevol166.rs`, `src/mcts_server.rs` -> `C03` (`dispatch.json`), `C04` (`parity.json`).
