# P2 CLIPR-Net Value Calibration, GPU Retraining & Convergence Analysis (`A9 N1–N3` -> `A10 SF19 G1–G16`)

## 1. Separation of Learned Value vs Search-Certified Mathematical Facts

Data sources:
- [VALUE_SEPARATION_V13.json](file:///home/cosmosapjw/quantum/research/quartz_v13_a7_20270101/docs/research/quartz-v13-release-20270102/VALUE_SEPARATION_V13.json) (`quiet.gz`: `n = 307`, `quiet_zero_mse = 0.058632`).
- [P2_GPU_PROFILING.json](file:///home/cosmosapjw/quantum/research/quartz_v13_a7_20270101/docs/research/quartz-v13-release-20270102/P2_GPU_PROFILING.json) (RTX 3070 Ti `8192 MiB`, Driver `620.73.04`, PyTorch `2.11.0+cu128`, `31.2 GiB` RAM): FP32 outperformed AMP BF16 by `1.87x` (`matched_mean bs=256 FP32 = 6,987 samples/s, 512.96 MiB` vs BF16 `3,661.6 samples/s`; `bs=128 FP32 = 5,657.4 samples/s, 308.96 MiB`).
- Search-certified mathematical tactical facts remain strictly separated from the raw value head: the **`384/384` position certificate (`192` pairs, `certified_mse = 0.0`, `mate_top1 = 192/192`, `loss2_certified = 192/192`) is carried over from A9** (`docs/research/quartz-alpha9-20270102/VALUE_SEPARATION.json`, binary `1c52805e...`, tagged `carried_over_from_a9: true`), supplemented by a live 2-position v1.3 spot check (`v13_live_spot_check`: losing 50-move claimable draw `4k3/8/8/8/8/8/3QQ3/4K3 b - - 100 60` + back-rank mate-in-1 `6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1`).

| Model | `vb` / Games | `quiet_mse` | `quiet_mean_v` | `quiet_std_v` | `quiet_corr` | `quiet_ce` | `proof3_raw_mse` | `proof3_raw_ok` / `top1` | `sf19_dev_probe` |
|---|---|---|---|---|---|---|---|---|---|
| `G1` (base) | — | `0.15508` | `-0.1306` | `0.2362` | `-0.2518` | `1.6695` | `1.065` | `69 / 3` | — |
| `E2_A8` | — | `0.09821` | `-0.1862` | `0.1363` | `+0.0970` | `1.5926` | `1.018` | `67 / 2` | — |
| `N1_A9` | — | `0.05677` | `-0.0197` | `0.0560` | `+0.1709` | `1.6097` | `0.988` | `68 / 2` | — |
| `N2_A9` | — | `0.06175` | `-0.0145` | `0.0787` | `+0.0717` | `1.5994` | `0.925` | `89 / 2` | — |
| `N3_A9` | — | `0.07345` | `-0.0374` | `0.1269` | `+0.0201` | `1.5964` | `0.973` | `73 / 3` | — |
| `A10_G1` | `16 / 128` (`ep=2`) | `0.07540` | `-0.1093` | `0.1485` | `+0.1808` | `1.5932` | `0.834` | `100 / 2` | `1/0/31` (`0.0312`) |
| `A10_G2` | `16 / 128` (`ep=1`) | `0.07839` | `-0.0979` | `0.1906` | `+0.2425` | `1.5982` | `0.734` | `105 / 2` | `0/0/32` (`0.0000`) |
| **`A10_G3`** (`BEST_BY_PREREG`) | `16 / 128` (`ep=1`) | `0.07554` | `-0.0755` | `0.1909` | `+0.2418` | `1.5915` | `0.685` | `103 / 2` | **`1/1/30` (`0.0469`, `sf=726.6`)** |
| `A10_G4` | `16 / 128` (`ep=1`) | `0.08080` | `-0.1047` | `0.1820` | `+0.2029` | `1.5820` | `0.637` | `105 / 2` | `0/0/32` (`0.0000`) |
| `A10_G5` | `16 / 128` (`ep=1`) | `0.06951` | `-0.0484` | `0.1942` | `+0.2911` | `1.5883` | `0.606` | `105 / 3` | `1/0/31` (`0.0312`) |
| `A10_G6` | `16 / 128` (`ep=1`) | `0.06129` | `-0.0475` | `0.1522` | `+0.2846` | `1.5841` | `0.596` | `105 / 2` | `0/0/32` (`0.0000`) |
| `A10_G7` | `16 / 128` (`ep=1`) | `0.05842` | `-0.0799` | `0.1276` | `+0.3209` | `1.5855` | `0.595` | `108 / 3` | `0/0/32` (`0.0000`) |
| `A10_G8` | `16 / 128` (`ep=1`) | `0.05413` | `-0.0619` | `0.1302` | `+0.3638` | `1.5832` | `0.601` | `112 / 2` | `1/0/31` (`0.0312`) |
| `A10_G9` | `4 / 256` (`ep=2`) | `0.05243` | `-0.0789` | `0.1239` | `+0.4130` | **`1.5813`** | `0.538` | `115 / 2` | `0/1/31` (`0.0156`) |
| `A10_G10` | `4 / 256` (`ep=2`) | `0.05259` | `-0.0571` | `0.1319` | `+0.3845` | `1.5889` | `0.477` | `116 / 2` | `0/0/32` (`0.0000`) |
| `A10_G11` | `4 / 256` (`ep=2`) | `0.05016` | `-0.0406` | `0.0904` | `+0.3829` | `1.5950` | `0.478` | **`119`** / `2` | `0/1/31` (`0.0156`) |
| `A10_G12` | `4 / 256` (`ep=2`) | `0.04523` | `-0.0259` | `0.0723` | `+0.5240` | `1.6107` | `0.508` | **`119`** / `3` | `0/0/32` (`0.0000`) |
| `A10_G13` | `4 / 256` (`ep=2`) | `0.04883` | `-0.0643` | `0.0852` | `+0.4542` | `1.6134` | `0.486` | `118 / 2` | `0/0/32` (`0.0000`) |
| **`A10_G14`** (`BEST_VAL_CAL`) | `4 / 256` (`ep=2`) | **`0.04443`** | `-0.0314` | `0.0765` | **`+0.5366`** | `1.6319` | `0.454` | `116 / 4` | `0/1/31` (`0.0156`) |
| `A10_G15` | `4 / 256` (`ep=2`) | `0.04730` | `-0.0120` | `0.0721` | `+0.4657` | `1.6490` | **`0.404`** | `118 / 3` | `0/0/32` (`0.0000`) |
| `A10_G16` | `4 / 256` (`ep=2`) | `0.04610` | `-0.0259` | `0.0729` | `+0.4974` | `1.6854` | `0.417` | `118 / 3` | `0/0/32` (`0.0000`) |

All 16 generations (`3,072` total `I9_teacher_free` games; `G1..G8` `1,024` games at `vb=16`, `G9..G16` `2,048` games at `vb=4`) recorded `heldout_orbit_overlap = 0`, `heldout_filtered_rows = 0`, `rollback_triggered = false`, and `teacher_free_I9 = true`.

## 2. Matched-Budget Ablation (`A10_full` vs `A9_base`)

Data source: [P2_A10_ABLATION.json](file:///home/cosmosapjw/quantum/research/quartz_v13_a7_20270101/docs/research/quartz-v13-release-20270102/P2_A10_ABLATION.json) (2 generations, 64 shared games/gen, identical openings/seed/LR/parent `N3`, `vblocks=4`, `amp_bf16=false`, `bs=128`, `epochs=2`).

| Metric (Gen 2) | `A9_base` (self-only) | `A10_full` (`I9_teacher_free`) | Delta (`A10 - A9`) |
|---|---|---|---|
| `quiet_mse` | `0.115720` | **`0.081978`** | **`-0.033742` (-29.2%)** |
| `quiet_corr` | `+0.180327` | **`+0.262992`** | **`+0.082665` (+45.8%)** |
| `proof3_raw_mse` | `0.937445` | **`0.861318`** | **`-0.076127`** |
| `quiet_ce` | `1.585918` | `1.587966` | `+0.002048` |

Teacher-free value-only `sf_afterstate_v` (`policy_weight=0.0` asserted at runtime), external-loss policy down-weighting (`0.25`), and `TD_MC_BLEND=0.7` substantially improved value calibration and tactical raw MSE without introducing Stockfish move or eval distillation.

## 3. Equal-Compute Head-to-Head, Multi-Party SF19 Ladder & Value/Policy Findings

Data sources:
- [EQUAL_COMPUTE_AB.json](file:///home/cosmosapjw/quantum/research/quartz_v13_a7_20270101/docs/research/quartz-v13-release-20270102/EQUAL_COMPUTE_AB.json)
- [SF_LADDER_V13.json](file:///home/cosmosapjw/quantum/research/quartz_v13_a7_20270101/docs/research/quartz-v13-release-20270102/SF_LADDER_V13.json)
- [SF1000_AUDIT.json](file:///home/cosmosapjw/quantum/research/quartz_v13_a7_20270101/docs/research/quartz-v13-release-20270102/SF1000_AUDIT.json)

### 3.1 Equal-Compute H2H (`A10_G3` and diagnostic `A10_G14` vs `N3`, `E2`, `G1`)

| Mode | Opponent | Games | W / D / L | Score | `mean_sims` |
|---|---|---|---|---|---|
| `v4blk` | `N3` | 32 | `11 / 16 / 5` | **`0.5938`** | `62.0` |
| `v4blk` | `E2` | 32 | `7 / 22 / 3` | **`0.5625`** | `61.8` |
| `v4blk` | `G1` | 32 | `10 / 20 / 2` | **`0.6250`** | `60.9` |
| `v4blk` (diag) | **`G14` vs `N3`** | 32 | `10 / 20 / 2` | **`0.6250`** | `62.3` |
| `v16blk` | `N3` | 32 | `8 / 15 / 9` | `0.4844` | `250.1` |
| `v16blk` | `E2` | 32 | `6 / 21 / 5` | `0.5156` | `251.0` |
| `v16blk` | `G1` | 32 | `10 / 17 / 5` | `0.5781` | `249.4` |
| `wall_8ms_p8` | `N3` | 32 | `13 / 13 / 6` | **`0.6094`** | `198.3` |
| `wall_8ms_p8` | `E2` | 32 | `4 / 21 / 7` | `0.4531` | `210.4` |
| `wall_8ms_p8` | `G1` | 32 | `11 / 15 / 6` | `0.5781` | `246.5` |

### 3.2 Zero-Hyperparameter Multi-Party Ladder (`SF_LADDER_V13.json`, `v4blk`, 96 pairs / 192 games)

- `effective_anchor_elo = 1249.92`, `effective_anchor_se = 49.36` (applied via `anchor_cov` **only to singleton `scc_id = 2` (`sf19_1320`)**), `requested_scale_type = "external_calibrated"`, **`scale_type = "partially_anchored"`** (`scales.external_calibrated_elo = false`, `scales.partially_anchored = true`), `all_sccs_converged = true`, `human_elo = null`.
- Exact Ford (1957) Tarjan SCC decomposition isolated **two complete-separation cuts** (`scc_count = 3`, `separated_edge_count = 4`) rather than injecting ridge penalties:
  - `scc_id = 1`: `random` (`separated_singleton`, `scale_type = "internal_panel"`, `0–16` vs both `A10_best` and `G0`; `e_process_lower_elo = -51.96`).
  - `scc_id = 2`: `sf19_1320` (`anchored: true, scale_type = "external_calibrated", elo = 1249.92, se = 49.36`, `16–0` vs both `A10_best` and `N3`; `e_process_upper_elo = +51.96`).
  - `scc_id = 0` (**unanchored** internal unpenalized BT-MLE, `scale_type = "internal_panel"`, `se == se_fisher_internal`, `deviance_g2 = 0.787, df = 3, hodge_cycle_energy_fraction = 0.0261`): `sf19_eps25 = +400.17 ± 114.27`, **`A10_best (G3) = +62.13 ± 39.52` (`sandwich SE = 29.20`)**, `N3 = -79.72 ± 50.52` (`+141.85` Elo gap), `sf19_eps45 = -101.20 ± 62.26`, `G1 = -127.90 ± 51.46`, `G0 = -153.48 ± 64.14`.

### 3.3 Sealed `SF1000` Evaluation (`SF1000_AUDIT.json`, Pre-Registered `G3`, Single Run)

- **Candidate**: `A10_G3` (`7079d13c2bc52037f284b9158179004ef2fc28358309aa5bf64a0f3c270defc4`), `--n-actors 1 --vblocks 16` vs `Stockfish-19` (`UCI_Elo = 1320`, `effective_anchor_elo = 1249.92`, `8 ms`).
- **Result**: `96` pairs (`192` games): `2W / 0D / 190L` (`score = 0.010417`), `lower = 7.19e-05`, `upper = 0.064559`, `target_score = 0.191754`, **`sf_elo = 458.83` (`CI = [-407.45, +785.49]`)**, **`sf_1000 = false`**, `below_target = true`, `claim_draw_fires = 0`, **`human_elo = null`**. (Note: `SF1000_AUDIT.json` shifts by point estimate `1249.92` without propagating `effective_anchor_se = 49.36`; even at `+2*SE = 1348.64`, `target_score = 0.118 > upper = 0.0646`, so `sf_1000 = false` is invariant.)
- **G14 diagnostic integrity rule**: `G14` (`round-00014/model.pt`) achieved the best value calibration (`quiet_mse = 0.04443`, `quiet_corr = +0.5366`) and beat `N3` `10W/20D/2L` (`0.625`) at `v4blk`, but is **NOT** re-tested on the sealed `SF1000` pool (`SF1000_AUDIT.json` stays strictly pinned to pre-registered `G3`).

### 3.4 Architectural Bottleneck & `v1.3` vs `v1.2` P8 Compute Telemetry

1. **`ShortRollout(draw_value=0.0)` dilution at `vb=16`**: `QuartzProd` caps GPU evaluations (`prefetch_stage0_prod`: 2 calls = 13 states; `wall_p8` `mean_gpu_blks = 1.18`), so raising `vb` from `4` to `16` injects ~192 extra `ShortRollout(draw_value=0.0)` leaves, washing out `root_value` (`-0.0379` at `vb=1/2` -> `-0.0253` at `vb=4` -> `-0.0069` at `vb=16`) and flattening `visit_probs`. Even pure-NN depth-2 (zero `ShortRollout`) on `G8` scored `0W/0D/16L` vs `SF19_1320` (~10k+ nodes in 8 ms).
2. **Policy head overfitting under `epochs=2`**: Between `G9` and `G16` (`256` games/gen, `ep=2`), value calibration improved sharply (`quiet_mse 0.0524 -> 0.0444`, `proof3_raw_mse 0.538 -> 0.404`), but policy cross-entropy drifted upward (`quiet_ce 1.5813 -> 1.6854`), explaining why `G3` (`q_ce=1.5915`) and `G14` (`q_mse=0.0444`) traded off strength vs calibration.
3. **Why `v1.3` P8 median RTT increased on 4 fast lanes (`V13_VS_V12_BENCHMARK.json`, `macro = 0.5382`, `g7 = 0.9297`, `rc_gt12 = 0`, `rc_gt100 = 0`)**: Per-lane telemetry confirms `v1.3` (`ce98d694`) executed **2.0x–3.8x more MCTS simulations and blocks** inside the identical 6.75 ms P8 deadline (`gravity_connect4`: `2123` sims / `132.7` blk vs `876` / `54.7`, `p50 6.30ms vs 3.75ms`; `othello6`: `2408` / `150.5` vs `865` / `54.1`, `6.36ms vs 3.26ms`; `othello8`: `1825` / `114.1` vs `919` / `57.5`, `6.39ms vs 4.36ms`; `tictactoe`: `1813` / `113.3` vs `474` / `29.6`, `0.82ms vs 0.89ms`). This reflects full budget utilization rather than IPC stall overhead. One `go9_cn` query hit `8.91ms` (`gt8=1/0`, `gt12=0/0`, `gt100=0/0`; `v1.2.0` had `gt8=2`: `gomoku15_omok 8.05ms`, `othello8 9.09ms`).
4. **Implication for `v1.3.0` release**: **`sf_1000 == false`** remains an unmet release gate; reaching `SF1000` (`lower > 0.191754`) requires removing the low-evaluation-count `ShortRollout` bottleneck (wider GPU batch/budget path under `request` scope) and separating policy/value learning rates or epochs in a future `A11` campaign.
