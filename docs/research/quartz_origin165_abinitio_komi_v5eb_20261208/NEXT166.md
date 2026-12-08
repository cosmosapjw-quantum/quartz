# Contract for Quartz Origin166 (NEXT166.md)

Date: 2026-12-08 (Asia/Seoul). Produced at Origin165 C10 closeout.

## 1. Fixed Facts from Origin165 (Do Not Re-Derive)

1. **100% Teacher-Free (`I9 = 0`) Ab-Initio Small NNs beat width-32 `V2_frozen32` across 6 game families (`P7`, `P8`, `P9` ALL HELD)**:
   * Cryptographic non-interference invariant `I9` passed with `0` forbidden AST/path reads, `0` teacher SHA collisions, and `0` cross-width leaks across all `64` `w8`/`w16` `Gen 0..3` checkpoints (`654.07` RTX 3070 GPU-s final pass).
   * Held-out `test 0..255` `N = 32` macro regret dropped significantly for both widths (`w8: -0.01096, u95 = -0.00387 < 0`, fan-out cut `2.86x`; `w16: -0.01845, u95 = -0.01175 < 0`, fan-out cut `2.56x`, closing `91%` of the gap to `frozen_w32` at half width).
   * Equal-CPU Amdahl-Roofline iteration velocity (`P8`): action-bound lanes (`chess`, `gomoku15_omok`) achieved `1.491x` (`w8`) and `1.200x` (`w16`) MCTS iterations vs `w32` (`gomoku15_omok = 1.994x` at `w8`), macro `1.152x` (`w8`) / `1.066x` (`w16`).
   * Equal-CPU terminal games (`P9`, `384` games/panel): `AbInitio_w8_G3` scored **`0.6889`** vs `Gen 0` and **`0.6347`** vs `V2_frozen32`; `AbInitio_w16_G3` scored **`0.6799`** vs `Gen 0` and **`0.6722`** `[0.634, 0.708]` vs width-32 `V2_frozen32`, winning **`6 / 8` lanes** (`gomoku7 = 1.000`, `gomoku15_omok = 0.979`, `gravity_connect4 = 0.917`, `hex5 = 0.771`, `tictactoe > 0.55`, `chess = 0.609`).
   * Segregated 8-engine external matches (`diagnostic_only=True`): `AbInitio_w16_G3` averaged **`0.344`** across 5 families (vs `V2_frozen = 0.179`, `V5eb_rep165 = 0.242`), scoring `7/8` (`0.875`) vs `MoHex 2.0`, `4/8` (`0.500`) vs `GNU Go 3.8` (`go9_cn`), `6/12` (`0.500`) vs `NN7_X1`, `3W/6D/3L` (`0.500`) vs `OpenSpiel`, and `2/8` (`0.250`) vs exact `Pons` Connect-4 solver.
   * **Exact failure isolated in Ab-Initio**: ONLY the `2` Go lanes (`go9_cn = 0.089`, `go9_jp = 0.133`) lost vs `w32` because `abinitio165.py` did not apply the STN midgame pass-stopping barrier during Go self-play (`pass share = 0.144/0.108` vs `0.026/0.028`).
2. **`QUARTZ165_V5_EB` engine & `reuse165` server lifecycle (`P1`, `P5`, `P6`, `P12` ALL HELD; `reuse165 = D3`)**:
   * `mcts_demo165` clean `git archive HEAD` release binary is SHA-256 bit-identical to `C02` (`864/864` Rust tests passing, `0` failures, `I1–I9 = 0` mismatches).
   * `V5_eb` achieves `2.397x` (`N=32`), `1.707x` (`N=128`), `LARGE12 N=128 = 1.098x`, `min_lane N=128 = 1.009x` (`0` lanes `< 1.00x`), `G4 = 0 / 8,832` `> 1.5x` overshoots, `G5d` 4,600-query pool cap `31.968 MiB <= 32 MiB`, RSS drift `+1.57 MiB <= 16 MiB`, rollback `0 B`.
   * `G3` universal `Tie162::Eb` on `REPAIR16_165`: `eb_vs_last N=32 = -0.00646` `[-0.00980, -0.00336]`, `N=128 = -0.00056` `[-0.00094, -0.00018]`.
3. **Chinese-Go `D4`-komi repair cured `go9_cn` (`P3` HELD) and isolated the final `13x13` Go blockers**:
   * `go9_cn` flipped from Origin164 `0.366` (`G6` fail) to **`0.5488`** (`PASS`, `+0.183` swing); `go9_cn` CLS `w8` flipped `0.333 -> 0.8485`; GNU Go midgame pass dropped `0.071 -> 0.000` (`go9_cn`) and `14x` from `0.260 -> 0.0188` (`go13_cn`).
   * **Exact remaining `G6` blockers on `V5eb_rep16_165` (`0.5941` macro, `0.6489` lane mean, `21/23` pass -> `D1`)**: ONLY `go13_cn` (`0.333`, `54/96` completed, `pass 0.040 vs 0.023`) and unmodified inherited Origin164 `go13_jp` (`0.326`, `pass 0.447 vs 0.319`, lacking the STN pass barrier and measured during a `load=17.1->27.7` co-tenant surge). `V2eb_rep16_165` had `0/23` per-lane failures (`0.5171` lane mean) with macro `0.4888` (`< 0.50` -> `D1`).
4. **Converged lines (do not reopen)**: `cost`, `budget`, `students`, `entry` (`converged`), `selection` (`converged`, `23/23` exact at `B=20,000`, `E4 = 0/1,165,824`).
5. **`P2` remains separate and unpromoted**: Gomoku7 `>= 30%` full-NN evaluation reduction plus original preregistered noninferiority stays outside the round gate.

## 2. Origin166 Work Items (In Priority Order)

1. **Inject STN midgame pass-stopping barrier + `D4` spatial gauge into 100% teacher-free (`I9 = 0`) Ab-Initio self-play and scale `Gen 3 -> Gen 6` across Go and wider lanes** *(exploring line: `abinitio_small_nn`)*.
   * Add the verified `C03` Basal-Ganglia STN pass-stopping margin barrier and `D4` spatial augmentation directly into `abinitio166.py` for Go lanes (`go9_cn`, `go9_jp`, `go5_cn`, `go13_cn`) while preserving `I9 = 0` zero-teacher non-interference.
   * Scale RTX 3070 + 24T CPU ab-initio training to `Gen 4 -> Gen 6` with curriculum MCTS visits (`128 -> 256 -> 384`) and replay buffer mixing across generations, testing whether `AbInitio_w16` and `AbInitio_w8` flip `go9_cn`/`go9_jp` to `> 0.50` vs `V2_frozen32` (`8/8` winning lanes!) and expand ab-initio coverage toward all `23` lanes.
2. **Repair `13x13` Go (`go13_cn` and `go13_jp`) with STN pass barrier + deeper tactical targets (`1,024`-visit regen) to close 23/23 `D3` for `V5_eb`** *(exploring lines: `flat_prior`, `deployment`)*.
   * Apply the `C03` STN midgame pass-stopping barrier to `go13_jp` (curing its `44.7%` pass share) and increase `go13_cn`/`go13_jp` regeneration depth (`512 -> 1,024` visits) + self-play tactical endgame rollouts so `13x13` area/territory tactical accuracy exceeds `V2_frozen32` (`> 0.50`) without inflating pass rate.
   * Re-gate `V5eb_rep16_166` and `V2eb_rep16_166` across all `23` lanes under quiet low-load `G6` (`max_entry < 0.50`, monitoring `load < 10` before launching `go13_*` lanes), targeting `0 / 23` `G6` failures and `D3` certification.
3. **Ab-Initio `w16` vs External-Engine Benchmark Expansion (`diagnostic_only = true`)**.
   * Retain all `8` external runtimes (`Stockfish`, `Pons`, `GNU Go`, `MoHex`, `Rapfi`, `Rapfi_NNUE`, `NN7_X1`, `OpenSpiel`) and track `AbInitio_w16_G6` progression against `Stockfish` (`chess`), `GNU Go` (`go9_cn`/`go9_jp`/`go13_cn`), `Rapfi` (`gomoku15_omok`), `NN7_X1` (`gomoku7`), and exact `Pons` (`gravity_connect4`).
4. **Independent `P2` feasibility study (optional, strictly segregated)**:
   * Only if compute budget remains after items 1–3; never substitute a proxy or micro-optimization for `P2`.

## 3. Prohibitions (Carried Forward)

* Never loosen `G1–G7` or `G5d` thresholds; never move a frozen `R10` prediction threshold after measurement.
* Never mix external-engine, own-evaluator, or unmatched-compute numbers into native `G1–G7` verdicts or `MathHarness` empirical scores.
* Preserve `I9 = 0` cryptographic zero-teacher non-interference on the entire ab-initio small-NN track.
* Never modify completed worktrees (`Origin165` and earlier), main repository `/home/cosmosapjw/Dropbox/personal_projects/quartz`, provenance files, or co-tenant processes.
* Keep Science GPU, Science CPU, Engineering CPU, and Backup/Verification CPU strictly separated in all summaries and reports.
