# Contract for Quartz Origin165 (NEXT165.md)

Date: 2026-12-08 (Asia/Seoul). Produced at Origin164 C10 closeout.

## 1. Fixed Facts from Origin164 (Do Not Re-Derive)

1. **`reuse164` (`D3`, default-on-ready server lifecycle)**: Capped `32 MiB/thread` cross-`TypeId` `TtPool164` + tri-state `QUARTZ163_TT_REUSE=0` override passed every applicable gate (`G1`, `G2`, `G4`, `G5`, `G5d`, `G7`): `2.428x` (`N=32`) and `1.766x` (`N=128`) complete-CPU ratios (`LARGE12 N=128 = 1.110x`, all `23/23` lanes `>= 1.034x`), `0/8,832` `> 1.5x` budget overshoots, `31.968 MiB <= 32 MiB` pool cap over `4,600` interleaved 6-`TypeId` queries (`+1.02 MiB` RSS drift, `0 B` on rollback, `I4 = 0/1,472`).
2. **`V2eb_rep16` (`D3`, full 23-lane zero-parameter decision rule)**: Universal Empirical-Bayes striatal precision tie-break rule `S_i^EB = Q_i + c_prior * P_i / (n_i + 1)` (`kappa0 = 1.0, c_prior = 0.02`, zero lane-specific parameters) passed ALL applicable gates (`G1`, `G2`, `G3`, `G6`, `G7`): `-0.00648` macro typed regret at `N = 32` (`u95 < 0`, outperforming `hybrid -0.00634`), and **`0.5050` low-load 23-lane macro with `0 / 23` per-lane `G6` failures** (whereas `V2hybrid_rep16` failed `hex5 = 0.396`).
3. **Symmetry-masked GPU repair cured Origin163's blockers (`gomoku15_omok`, `go9_jp`) and `REPAIR8_164` saturation**:
   * `gomoku15_omok` jumped from `0.3542` to **`0.6563`** (`+0.302` swing; `100%` Black saturation cured `m0 = -1.000 -> +0.006`).
   * `gomoku7` surged to **`0.9167`** native and flipped matched-opening play against specialist CNN `NN7_X1` from `1-11` (`0.083`) to **`7-5` (`0.583`, `+0.500` swing)**.
   * `go9_jp` recovered from `0.3780` to `0.5000` (`0` `G6` failure); `go19_{cn,jp,kr}` won `73/73` (`1.000`).
   * `max_fanout_repair16_N32 = 0.1602 < 0.25`; `max |E[v]| = 0.0599 < 0.20` across all `8` `REPAIR8_164` lanes.
4. **CLS small-NN training impact (`P5a` HELD)**: Fresh compact `w8` and `w16` models trained on `repaired_evb` cut held-out parity bias `13.7x–18.4x` and `N = 32` fan-out `8.9x–9.2x`, and beat identical-seed `frozen_teacher` compact models **`0.6710` (`w8`)** and **`0.5920` (`w16`)** in low-load equal-CPU terminal games.
5. **Exact remaining `G6` blocker isolating `V4_rep16` / `V5_rep16` (`0.5983` macro, `21/23` lanes pass) to `D1`**: ONLY two lanes failed `G6`, both Chinese-rules Go (`go9_cn = 0.366`, `go13_cn = 0.375`), where naive zero-mean parity balancing on `komi = 7.5` area scoring doubled candidate pass share (`0.08` vs `0.04–0.05`). The identical `go9_cn` failure mode appeared in both `SmallNN` panels (`w8 = 0.333`, `w16 = 0.233`).
6. **Converged / stable lines (do not reopen)**: `cost`, `budget`, `students`, `entry` (`converged`), `selection` (`converging`, `23/23` exact at `B=20,000`, `E4 = 0/1,165,824`).
7. **`P2` remains separate and unpromoted**: Gomoku7 `>= 30%` full-NN evaluation reduction plus the original preregistered noninferiority stays outside the round gate until explicitly solved.

## 2. Origin165 Work Items (In Priority Order)

1. **Komi-aware, pass-regularized GPU repair for Chinese-rules Go (`go9_cn`, `go13_cn`)** *(exploring line: `flat_prior`)*.
   * Diagnose why `go9_cn` and `go13_cn` doubled pass-move share (`0.08` vs `0.04–0.05`) under `lambda_par * (v0^2 + v1^2)` + `z_flip = -z` on `komi = 7.5` area scoring (measure exact komi-shifted equilibrium value `mu_komi` and pass-logit calibration on midgame non-terminal roots where GNU Go pass rate = `0.0%`).
   * Replace naive zero-mean parity centering on Chinese-rules Go with komi-offset parity centering `(v0 - mu_k)^2 + (v1 + mu_k)^2` and non-endgame pass-logit penalty calibrated on `cal 0..127` (zero test access), regenerating 512-visit targets on `go9_cn` and `go13_cn`.
   * Pre-register before training: in low-load equal-CPU games, `go9_cn` and `go13_cn` both exceed `0.50` with candidate pass share within `+-0.02` of baseline (`0.04–0.05`).
2. **Promote combined `V5_eb` (`QUARTZ165_V5_EB = V2 + capped reuse164 + eb`) with repaired `go9_cn`/`go13_cn` to full 23-lane `D3`** *(exploring line: `deployment`)*.
   * Wire `QUARTZ165_V5_EB=1` combining the two Origin164 **`D3`** components (`reuse164` + `V2eb_rep16`, with tri-state `QUARTZ163_TT_REUSE=0` rollback intact).
   * Re-gate all 23 lanes under unchanged R08 `G1–G7 + G5d` (zero threshold loosening), verifying `0 / 23` per-lane `G6` failures and macro `>= 0.58`.
3. **Verify CLS small-NN repair propagation on fixed `go9_cn`** *(small GPU follow-up, `<= 120 GPU-s`)*.
   * Confirm that fixing `go9_cn` flips `SmallNN_evb_vs_frozen_w8/w16` on `go9_cn` from `0.333/0.233` to `> 0.50` so all `8/8` lanes win simultaneously.
4. **External-engine heterogeneous panel expansion (strictly `diagnostic_only = true`)**.
   * Retain all 8 external runtimes (`Stockfish`, `Pons`, `GNU Go`, `MoHex`, `Rapfi`, `Rapfi_NNUE`, `NN7_X1`, `OpenSpiel`) and specifically track `GNU Go` on `go9_cn` and `go13_cn` (testing whether pass-regularized Chinese Go repair improves GNU Go match score and cuts premature midgame passing).
5. **Independent `P2` feasibility study (optional, strictly segregated)**:
   * Only if budget remains after items 1–4; never substitute a proxy or micro-optimization for `P2`.

## 3. Prohibitions (Carried Forward)

* Never loosen `G1–G7` or `G5d` thresholds; never move a frozen R10 prediction threshold after measurement.
* Never mix external-engine, own-evaluator, or unmatched-compute numbers into native `G1–G7` verdicts or `MathHarness` empirical scores.
* Never modify completed worktrees (Origin164 and earlier), main repository `/home/cosmosapjw/Dropbox/personal_projects/quartz`, provenance files, or co-tenant processes.
* Keep Science GPU, Science CPU, Engineering CPU, and Backup/Verification CPU strictly separated in all summaries and reports.

## 4. Compute Estimate for Origin165

* GPU (RTX 3070): `~120–180 GPU-s` (focused Chinese-rules Go `go9_cn`/`go13_cn` Stage-1/Stage-2 + `go9_cn` small-NN check; well below `600 GPU-s`).
* Science CPU: `~3,500–4,500 CPU-s` (paired timing/G4/G5d check, 23-lane evaluation, full 23-lane low-load `V5_eb` games + 8-engine matches).
* Engineering CPU: `~900–1,100 CPU-s` (C02 + C08 clean `git archive HEAD` build + 863+ Rust tests).
