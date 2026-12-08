# Quartz Origin167 Contract (`NEXT167.md`) — Hybrid Sparse-Stem QCN + EventDriven Plastic-CTM & Asynchronous GPU Co-Evolution

## 1. Fixed Facts Inherited From Origin166 (Do Not Re-Derive)
- **Verified Parent Head**: Origin166 final attestation commit on `research/quartz-origin166-coevol-arch-20261208` (`MathHarness166` `1,271` contexts, `20/20` stages, `876/876` Rust tests, `0/500` Othello8 vs OpenSpiel mismatches, `0/60` legacy `V5_eb` mismatches).
- **Verified CPU Dynamic Observer Substrate (`D2`)**: L1-resident Rust AVX2/FMA `Plastic-CTM` executes in `0.801 us/tick` with `9.54e-7` PyTorch parity, adds statistically significant predictive accuracy beyond LSTM (`u95 = -8.61e-5 < 0`), transfers zero-shot across all 7 unseen game families (`LOFGO`), and beats `MLP` by `+7.44 pp` (`+51.8 Elo`) in live online play (`0.5298` vs `0.4554`).
- **Verified Control Law Discovery**: `EventDriven-BlockGate` beats eager `NonMyopic-2Step-PD` at `0.6190` across all 7 families (`min_fam = 0.500`) using less wall-clock time; selective root-transition observer transfer beats hard reset at `0.5417`.
- **Diagnosed Origin166 Bottlenecks (Why `P7–P10, P13–P14` Were Refuted)**:
  1. Dense $O(N^2)$ `RelationalStem` erased `QCN-RT`'s attention speedup on $N \ge 225$ (`3.40 ms` vs `3.34 ms`) and saturated `8 ms` move clocks on `chess`, `go9_cn`, `gomoku15_omok`, and `gomoku7` during block 0.
  2. Stacking 3 Transformer layers over squashed capsules collapsed effective capsule rank (`1.08–1.58`), whereas `qcn_only` (`360K`, `2.58 ms`, `46.3%` top-1, `0.1077` Val MSE) and `local_mod` SE (`rank = 4.11`) avoided collapse.
  3. Offline Gaussian-NLL selection picked `MLP` over `Plastic-CTM`, hurting online closed-loop control (`0.4554` vs `0.5298`).
  4. In low-data (`~1,400–1,800` positions) teacher-free self-play, `ResNet-SE`'s 2D spatial convolution bias and faster `2.30 ms` inference decisively beat dense-stem `QCN-RT` (`0.7667` vs `0.2333`).
  5. Go midgame pass probability reached `9.79%` under shared-5 training (`go9_cn`), indicating stronger STN pass-barrier weighting is required for multi-family Go co-evolution.

## 2. Ordered Origin167 Work Items
1. **Sparse Local-Conv / Sparse-Graph Hybrid Stem (`O(N * deg)` instead of `O(N^2)`)**: Replace the dense `N x N` bmm loop in `RelationalStem` with a sparse neighbor-indexed or depthwise-separable spatial/graph stem preserving exact equivariance while cutting `N=225` `bs=32` latency below `1.8 ms` (`> 1.8x` faster than `token_transformer` and matching `ResNet-SE`).
2. **Anti-Collapse `Hybrid-QCN-LocalMod` Backbone**: Combine fast local spatial/graph residual features with `QCN-Only` dynamic routing (or 1-layer residual capsule attention with spectral-rank / VICReg covariance regularization) + `local_mod` SE, keeping effective capsule rank `>= 6.0` and testing head-to-head against `ResNet-SE` across all 7 families.
3. **Event-Driven + Selective-Transfer + Asynchronous Pipelined GPU Controller**: Promote `EventDriven-BlockGate + selective_transfer + Plastic-CTM` (selected by closed-loop flip BCE + realized gain MSE rather than raw Gaussian NLL!) and decouple block-0 GPU batch prefetch asynchronously so large boards (`chess`, `go9_cn`, `gomoku15_omok`) never starve mid-search controller decisions at `8–12 ms/move`.
4. **Scaled Teacher-Free (`I9 = 0`) Co-Evolution (`5+` Generations) + Stronger Go STN Pass Barrier**: Run multi-generation (`Gen0 -> Gen5`) teacher-free self-play with online `Plastic-CTM` co-retraining on live search trajectories, elevated Go STN pass-barrier weight (`lambda_stn = 2.0`), and evaluate at both equal position count and equal total wall-clock time against `ResNet-SE + Fixed-V5eb`.
5. **Preserve All Invariants**: Keep `P2` explicitly separate and unpromoted, maintain `I9 = 0`, `0/500` Othello8 parity, `0/60` legacy `V5_eb` non-interference, `<= 4.0 GiB` VRAM, bit-identical clean `git archive HEAD` rebuild, 4-bucket compute accounting, and `MathHarness167` (`1,271 -> 1,291` contexts, `KL <= 0.025`).

## 3. Prohibitions
- Never modify `/home/cosmosapjw/Dropbox/personal_projects/quartz` or `quartz_idea_foundry_skeleton.{zip,patch}`.
- Never loosen frozen `R10` prediction thresholds post-hoc or mix `diagnostic_only=True` external engine scores into MathHarness empirical credits.
- Never delete retained parent backups (`Origin157–166`).
