# QUARTZ `v1.0.1-quartz-origin174` — Known Limitations, Negative Results & Rollback Guide

## 1. Honest Negative Results & Statistical Boundaries

1. **Sequential Hoeffding Bounds (`k = 3`, $\alpha_3 = 0.05/(k(k+1)) = 0.05/12 = 0.004167$)**:
   - Because `attempt-1` and `attempt-2` `C08` arenas revealed real per-lane defects (`suite1:othello8` in `attempt-1`, `suite1:othello6` in `attempt-2`), the confirmatory alpha budget advanced honestly to $k=3$ without resetting $k$. (`attempt-4` and `attempt-5` modified only `C10` documentation, leaving binary and confirmatory data untouched at $k=3$.)
   - Under this conservative worst-case sequential Hoeffding lower bound ($\alpha_3 = 0.004167$), **Suites 1, 2, and 3** (`Wide169`, `Combo171 vs Fixed`, `Combo171 vs BudgetAlloc`) achieve `SUPERIORITY_ESTABLISHED` (`lo_L > 0.50`).
   - **Suite 4** (`Gen2 174`, `macro_L = 0.5971`, `boot95 = [0.5647, 0.6295]`, `hoeff_lo_L = 0.4947`), **Suite 5** (`Rapfi Free`, `0.5680`, `hoeff_lo_L = 0.4261`), and **Suite 6** (`Rapfi Fair`, `0.5974`, `hoeff_lo_L = 0.4555`) pass all frozen `G_PROD_06A` thresholds in `PRODUCTION_GATES_SPEC.json` (`macro >= 0.50`, `lower95 >= 0.45`, `Rapfi >= 0.50`, `0 lane failures`), **but remain `INCONCLUSIVE` under worst-case Hoeffding at $k=3$**. We explicitly do not claim Hoeffding-certified superiority for Suites 4–6.
   - **BT-MLE Cohort Composition (`P2-A01-03` Transparency)**: The 4-controller `CKPT_COMBO171` BT-MLE estimate (`+109.12 Elo [+85.73, +132.50]`, `2,880` games) pools `1,152` `attempt-3` paired server games with `1,728` historical Origin171/172 `budget_alloc` / `budget_alloc_gpu` edges evaluated on the exact same `CKPT_COMBO171` SHA-256 (`724cf08dcf13...`). The pure `attempt-3`-only direct 3-controller BT-MLE (zero historical edges) is **`+102.20 Elo [+72.62, +131.79]`**, which independently exceeds the frozen `G_PROD_06` threshold (`>= 0.0 Elo`, `CI95 lo >= -15.0 Elo`).
2. **Causal 36-Fit Pilot (`C07`) Does Not Prove High-Power Training Causality**:
   - Across 2 independent self-play generation panels $\times$ 2 generators (`fixed`, `quartz_prod`) $\times$ 3 heads $\times$ 3 seeds (36 real GPU fits on RTX 3070), matched-budget $\Delta_{\text{train}}(B)$ is mixed across panels: `mean` head `MSE +0.0335` (`panel1 +0.0803`, `panel2 -0.0132`), `spread` head `MSE +0.0509` (`panel1 +0.0182`, `panel2 +0.0836`), `matched_mean` `MSE -0.0095`. Panel-to-panel variance at $M=2$ panels prevents claiming statistically powered causal self-play improvement.
3. **`spread` Head Inferiority Preserved Honestly (`P1-02`)**:
   - Both on the Origin173 Gen0-deduplicated diagnostic set (`3,773 -> 3,766`: `mean MSE 0.657953 < matched_mean 0.661242 < spread 0.671891`) and on the fresh leak-free `attempt-3` `C07` multi-gen `all7` split (`Gen2 mean MSE 0.6097 < matched_mean 0.6175 < spread 0.6346`), the `spread` head underperforms `mean` on value MSE. Accordingly, `mean` (`fit174_gen2_s1941_mean.pt`) is frozen as the primary shipping checkpoint rather than perpetuating legacy `spread` preference.
4. **Exploratory `QuartzVoiLc174` Candidate Retained as Option, Not Promoted to Default**:
   - On the `C06` exploratory panel, `quartz_voi_lc174` matched `quartz_prod` vs `fixed` (`L = 0.6161`) and did not exceed the 2-sigma replacement threshold in head-to-head play. `quartz_prod` remains the frozen production default; `quartz_voi_lc174` is preserved as an explicit opt-in controller mode.
5. **Residual Censoring (`3 / 2,560` Games, `0.117%`)**:
   - All 9 lanes achieve real terminal games (`2,557 / 2,560` genuine terminations, `0` zero-terminal lanes, fixing Origin173's `392` censored games and Go9 `224/224` total censoring). `3 / 32` games in `suite1_wide169:go9_cn` hit the **600-ply** post-continuation move cap (`PRIMARY_MAX_PLIES = 400` + `CONTINUATION_EXTRA_PLIES = 200` plies) and are recorded strictly as `outcome_category="cap"` (never `draw`) with Manski worst-case intervals `[bound_L, bound_U]` explicitly reported.
6. **End-to-End vs In-Engine 8ms Latency Budget**:
   - In serial GPU server measurement (`C04`, `197` server queries across all 9 lanes; plus `1,150` `arena170` moves), in-engine search latency satisfies `G_PROD_04` strictly (`max_lane_search_p95_ms = 7.807 ms <= 8.00 ms`, `gt12 = 0`, `block0 = 0`). Including stdio JSON framing and IPC overhead, end-to-end client round-trip `max_lane_e2e_p95_ms = 8.388 ms`. Under heavy concurrent multi-process arena contention (`C08`), transient OS scheduling jitter can exceed 8 ms on individual moves; wall-clock determinism is guaranteed under `VirtualClock174` (`117/117` bit-identical), not arbitrary host load.
7. **Server Framing & Input Scope (`P2-A01-01/05` Notes)**:
   - `--server` expects newline-delimited JSON lines beginning directly with `{` (leading whitespace before `{` emits prefix error tokens prior to parsing the object). All `gomoku15*` lane variants share the configured `"gomoku15_omok"` GPU runtime slot.
8. **Hardware Specification Scope**:
   - All Origin174 GPU measurements were performed on an `NVIDIA GeForce RTX 3070 (8192 MiB VRAM)` with `PyTorch 2.11.0+cu128` on `AMD Ryzen 9 5900X` / `64 GiB RAM` (`peak VRAM = 1152.0 MiB` in serving, `2226.0 MiB` in training). Earlier repository notes referencing an RTX 5070 Ti do not reflect the measured workstation hardware.
9. **License & Distribution Scope**:
   - External oracle engines used during `G_PROD_07` verification (`stockfish`, `gnugo`, `rapfi`, `mohex`, `pons`, `open_spiel`, `nn7`) are **NOT** bundled in `quartz-release.tar.gz` due to GPL/third-party licensing. Only QUARTZ-authored code, binary, QCN checkpoints, LOFGO `PlasticCTM` observers, and documentation are distributed.

## 2. Instant Runtime & Version Rollback Procedures

### 2.1 Disable Transposition Table Reuse (`G_PROD_05` Verified: `peak_bytes == 0`)
```bash
QUARTZ163_TT_REUSE=0 QUARTZ173_PROD=1 ./bin/mcts_demo --server
```
Verified in `C04` (`G_PROD_05`): `rollback_tt_reuse_0_peak_bytes = 0` bytes, zero drops, zero panics.

### 2.2 Fallback to Isolated `baseline` Controller Mode (Per-Request, Zero Restart)
Send `"controller_mode":"baseline"` in any JSON `move` request:
```json
{"cmd":"move","game":"othello8","moves":[19,18],"controller_mode":"baseline","iters":64}
```

### 2.3 Full Git / Binary Rollback to Immutable Origin173 (`v1.0.0-quartz-origin173`)
```bash
git fetch origin --tags
git checkout v1.0.0-quartz-origin173
# Immutable commit: b66c03887ea3c16d7f7034089a3f86016999ec5b
# Immutable tree:   9f487713f3537008798e5f7fa674fdd0ddff4b24
```
(Note: Origin173 retains known audit findings `[P0-01]`–`[P1-04]` documented in `docs/production/origin174/HANDOFF_KO.md`.)

### 2.4 Full Backup Restoration from External Git Bundle & Content-Addressed Blobs
```bash
git clone /mnt/extdrive/QuartzResearch/quartz_origin174_prod_backups/QUARTZ174.bundle quartz_restored
cd quartz_restored && git fsck --full --no-dangling
git checkout v1.0.1-quartz-origin174
```
