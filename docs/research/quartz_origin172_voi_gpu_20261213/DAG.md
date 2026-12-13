# QUARTZ Post-DAG Execution Graph (`Origin172` & Next `Origin173`)

> Base Origin169 DAG **`N00–N12`** was completed in Origin171. Origin172 executed Post-DAG priorities **`P1`** and **`P2`** atop audited engine/ELO commit `aa2e1332ad672907ab765244f3516be2a561b5a1`.

| Node | Scope | Status | Verdict / Key Evidence |
|---|---|---|---|
| `N00–N12` | Origin169–171 Full DAG (Latency, Lineage, Self-Play, 108-ckpt Factorial, 2,144-game Arena, Production HOLD) | **DONE** (Origin171) | Re-verified byte-identically in Origin172 `C01` (218 inputs) |
| `Audit-20261213` | Adversarial Rust Game Engine Audit (Omok/Renju/Chess/Go), $D_4$ Fair Opening Generator, Anchor-Free BT-MLE ELO, Fair Ablation Pipeline | **DONE** (`aa2e1332`) | Re-verified in Origin172 `C05` (`14/14` pytest passed, 0 skips, Rapfi 305-board Renju 0 mismatch) |
| **`Origin172-P1a`** | Tier-`(1, 12, 48)` Static CUDA Graph Stack (`worker172.py`) | **DONE / ADOPTED (Research)** | Tier-1 `[root]` `0.39–0.55 ms`, wire `0.00e+00`, graph `9.54e-7`, 2,560-game `p95 <= 8.0 ms` |
| **`Origin172-P1b`** | Recovered Origin169 `top2_majority` Gate (`x[1]+x[2] >= 0.50`) | **DONE / ADOPTED (Research)** | Rapfi NNUE recovered from `0.4531` to `0.4922` on BOTH `freestyle` and $D_4$-unique `freestyle_fair` (`focusA=0`) |
| **`Origin172-P1c`** | Unconditional 3-Call Live-GPU VOI Re-Prefetch (`BudgetAllocGpu`) | **DONE / FALSIFIED on Expensive-GPU Lanes** | Cheap-GPU 6-lane neutral/positive (`gomoku7 0.516–0.578`, `othello8 0.625` vs `alloc`), but expensive-GPU lanes (`B12=1.74–2.20ms`) lost 2.0–2.6x sims -> BT-MLE `-35.25 +- 11.86 Elo` vs `fixed_v5eb` |
| **`Origin172-P2`** | NN-Guided 9-Lane Self-Play + 2x2 Go9 Proof + 81-Ckpt `all7` Factorial | **DONE / ADOPTED (`all7` Unlocked)** | 1,458 NN-guided games (`1,248` finished), 2x2 Go9 proof (`0/12, 0/12, 0/12 -> 3/12`), `alloc_spread` replicated #1 (`all7=0.79476`, `go=0.7962`, `chess=0.4421`); `alloc_gpu` 3ms source rejected (`+0.110`) |
| `Production-Gate` | Production Promotion (`G_PROD_01–08`) | **`HOLD`** | `G_PROD_02/04(full)/05/06` remain `NOT_VERIFIED`; real-time `HardBudget(8ms)` superiority not yet achieved |
| **`Origin173-P1`** *(NEXT)* | **Opportunity-Cost-Gated `BudgetAllocV2`** (`T_gpu / B_move <= 0.125` + `top2_majority` + Cross-Move Tree-Reuse Prior Prefetch) | **NEXT RECOMMENDED** | Retain `gomoku7`/`othello8` live-GPU gains & Rapfi parity while eliminating 2.0–2.6x sim starvation on `gomoku15_omok`/`chess` without per-game tuning |
| **`Origin173-P2`** *(NEXT)* | **Multi-Generation `alloc_spread` Iterative Self-Play** (3 gens, `go9_cn max_plies=162`, `chess max_plies=160`) | **NEXT RECOMMENDED** | Strengthen NN value accuracy on Go9/Chess/Gomoku15 so GPU eval accuracy overcomes MCTS sim opportunity cost |
