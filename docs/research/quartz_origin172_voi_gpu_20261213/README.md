# QUARTZ Origin172 — Post-DAG Live-GPU VOI Frontier & NN-Guided 7-Family (`all7`) Self-Play

- **Branch**: `research/quartz-origin172-voi-gpu-20261213`
- **Audited Base Commit**: `aa2e1332ad672907ab765244f3516be2a561b5a1` (engine/fair-opening/BT-MLE ELO/fair-ablation audit)
- **Origin169 Reference Commit**: `4f2432294b7d32d5e6fd49d37c9f84a053f6da8e`
- **Production Promotion Status**: **`HOLD`** (`G_PROD_02/04(full)/05/06` remain `NOT_VERIFIED`; real-time `HardBudget(8ms)` superiority over `FixedV5Eb` is not yet achieved across expensive-GPU lanes).

## Summary of Origin172 Findings (Post-DAG `P1` & `P2`)

1. **Tier-`(1, 12, 48)` Static CUDA Graph Stack (`worker172.py`) — ADOPTED (Research Branch)**:
   - Added unpadded Tier-1 (`B=1`) CUDA graph alongside `B=12, 48`, dropping `[root]` forward median latency to **`0.39–0.55 ms`** across all 9 lanes (`gomoku15_omok 0.55 ms` vs `2.20 ms`, `4.0x` speedup; `chess 0.51 ms` vs `1.74 ms`, `3.4x` speedup; `go9_cn 0.45 ms` vs `1.22 ms`, `2.7x` speedup).
   - Wire parity `0.00e+00`, graph-vs-eager max diff `9.54e-7`, `HardBudget(8000 us)` p95 `<= 8.0 ms` across all 7 families in `C04` (`max 7.81 ms`, `block0_overruns=0`) and all 6 suites in `C08` (`2,560` games, `80,649` moves, `110` >8ms = `0.136%`).
2. **Origin169 Recovered `top2_majority` Gate (`x[1]+x[2] >= 0.50`) — ADOPTED (Research Branch)**:
   - Completely eliminated Origin171's wide-board Rapfi NNUE regression (`0.4531`) on BOTH `gomoku15_free` (`suite5: 0.4922`, `61W/4D/63L`, 95% CI `[0.4727, 0.5078]`, `-5.3 +- 8.6 Elo`) and $D_4$-unique balanced `gomoku15_free_fair` (`suite6: 0.4922`, `58W/10D/60L`, 95% CI `[0.4688, 0.5156]`, `-5.3 +- 10.2 Elo`, `focusA=0`).
3. **`Origin172-P2` NN-Guided 9-Lane Self-Play + 2x2 Go9 Joint Necessity Proof — ADOPTED (`all7` Unlocked)**:
   - Without touching `src/games/go.rs`, NN-guided self-play (`CKPT_COMBO171`, `go9_cn max_plies=162`, `chess=140`) produced `1,458` games (`1,248` naturally finished = `85.6%`; `chess 90/162`, `go9_cn 24/162` with matched train terminal labels `141/143/146` across all 3 panels vs `0/48` in Origin169–171).
   - Controlled 2x2 Go9 diagnostic proved BOTH NN guidance AND Tromp-Taylor horizon (`162`) are jointly required: `cpu_mp72=0/12`, `cpu_mp162=0/12`, `nn_mp72=0/12`, **`nn_mp162=3/12 (25%)`**.
4. **81-Checkpoint `all7` 3x3 GPU Factorial — `alloc_spread` Replicated #1; `alloc_gpu` 3ms Source Rejected**:
   - Exact 3x3 orthogonal decomposition on `all7_macro`: `spread` is #1 head main effect (`-0.03112`), `alloc` is #1 source main effect (`-0.03328`), and **`alloc_spread`** replicated as #1 overall (`all7=0.79476`, `common6_go=0.85353`, `go=0.7962`, `chess=0.4421`, beating equal-parameter `alloc_matched_mean` in `3/3` panels).
   - `alloc_gpu` as a `3000 us` self-play data source degraded value MSE (`alloc_gpu_spread all7=0.90473`, `+0.10997` vs `alloc_spread`, `0/3` panels).
5. **Unconditional 3-Call `BudgetAllocGpu` (`Origin172-P1`) — FALSIFIED on Expensive-GPU Lanes**:
   - Whole-History anchor-free BT-MLE triad on `CKPT_COMBO171` (`1,728` games, `max_triad_curl=12.15 Elo`, `rms_edge_prob_residual=0.0058`): `fixed_v5eb=0.0`, `budget_alloc=+0.20 +- 11.83 Elo`, **`budget_alloc_gpu=-35.25 +- 11.86 Elo`**.
   - Mechanistic cause: on expensive-GPU lanes (`B12=1.74–2.20 ms`, `gomoku15_omok` & `chess`), 3 GPU calls consume 50–55% of `HardBudget(8ms)`, cutting MCTS sims `2.0–2.6x` (`46` vs `121` sims on `gomoku15_omok`), whereas cheap-GPU lanes (`B12<=0.90 ms`, e.g., `gomoku7` `0.516–0.578` across all 4 suites, `othello8` `0.625` vs `alloc`) are neutral-to-positive.

## Verification & Offline Replay

```bash
# 220-input byte-identical offline CPU replay (OBSERVATIONS 98 + PANEL169 91 + PANEL170 27 + PANEL171 2 + PANEL172 2)
OPENBLAS_NUM_THREADS=1 ./venv/bin/python -B docs/research/quartz_origin172_voi_gpu_20261213/verify172.py
```

## Non-Negotiable Invariants Preserved
- CPU `PlasticCTM` strictly observer-only; explicit mathematical controller owns compute and move decisions.
- Zero teacher-student distillation; shared multi-game architecture/algorithm; zero per-game Optuna tuning.
- Strict same-evaluator SHA-256 pairing on all 2,560 real-time arena games.
- Zero modifications to game rules (`src/games/`) or provenance archives (`quartz_idea_foundry_skeleton.*`).
- Production `HOLD` strictly preserved.
