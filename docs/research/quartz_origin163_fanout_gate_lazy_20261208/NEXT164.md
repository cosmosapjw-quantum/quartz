# NEXT164 — Contract for Quartz Origin164

This contract is frozen at the close of Origin163 (`C10`). Do not re-derive §1 fixed facts unless a new experiment directly contradicts them (in which case stop and report the contradiction).

## 1. Fixed Facts Established in Origin163 (Do Not Re-Derive)
1. **Value-identical `QUARTZ163_TT_REUSE=1` (`reuse`) achieved unconditional `D3`**:
   - Prefetch-kept lazy transposition table (`AtomicPtr` Release/Acquire slot prefetch) plus thread-local `O(occupied)` bucket reuse (`256`-bucket pool per `TypeId`, `512 KiB` arena cap) produces `0` decision mismatches across `I1–I7` (`1,472 x 6 + 368`), C05 timing (`35,328` queries), C06 (`17,664`), and C07 `E4` (`1,165,824`), with bit-identical clean `git archive` rebuild (`c6e00bb8531e...`) and `860/860` release tests passing (`0` failed, `89` ignored).
   - On `LARGE12` at `N = 128`, `lazy162` regresses (`0.9296`, 9 lanes `< 0.95`), `lazypref` recovers to `0.9986` (`+6.9%`, 0 lanes `< 0.95`), and `reuse` achieves `1.0886` (`min_lane = go19_cn 1.0183 >= 0.95`, `0` lanes below `1.00` at either `N = 32` or `N = 128`). Six-family macro complete-CPU speedup is `2.740x [2.647, 2.851]` (`N = 32`) and `1.924x [1.851, 2.004]` (`N = 128`), and `G4` overshoots above `1.5x` drop from `27` (`V2`) to `0 / 8,832` (`V4`).
2. **Side-balanced GPU repair eliminated fan-out and cured `REPAIR8` play (`251.34 GPU-s` total)**:
   - Exact colour-flip augmentation, per-side zero-mean value penalty, and 512-visit target regeneration cut held-out test fan-out (`N = 32`) from `0.398–0.902` down to `0.012–0.160` (`max = 0.1602 < 0.25`, `P1a` held), and eliminated Go13 pass collapse (`go13_cn` `0.140 vs 0.115`, `go13_kr` `0.212 vs 0.171`, `P1c` held).
   - Frozen Origin159 reference regret refuted `P1b` (`+0.00097`, `go = +0.00725` from `go19_cn`/`go19_kr`), while segregated own-evaluator diagnostics (`6/8` lanes better) and low-load equal-CPU terminal games (`V4_rep vs V2_frozen` on `REPAIR8`: `0.7333 [0.7016, 0.7636]`, `60/60` completed Go19 wins, `0.740` `gomoku15_free`, `0.646` `go13_kr`, `0/8` failures) proved that frozen-reference regret on Go19 reflected evaluator bias rather than playing weakness.
3. **Low-load revised `G6` caught unrepaired `gomoku15_omok` and borderline `go9_jp`**:
   - Across `8,160` low-load games (`max_baseline_entry_ratio = 0.335 < 0.50`, `P2a` held), `V3_vs_V2_frozen32` dropped from Origin162's load-inflated `0.582` to `0.4954` (`go13_cn`/`go13_kr` failed, `P2b` held).
   - `V4_rep_vs_V2_frozen32_23` achieved `0.5481 [0.5224, 0.5727]` overall with `0/8` repaired-lane failures, but unrepaired `gomoku15_omok` (`0.3542`, `ci95 [0.271, 0.448]`, `wilson_u95 = 0.454 < 0.50`) failed `G6` in both `V4` and `V2hybrid` (`0.3958`), holding `V4_repaired` at `D1 (G6)`. Unrepaired `go9_jp` (which showed two-sided positive `KV` in Origin163 R01) scored `0.3780` (`wilson_u95 = 0.486`, failing in `V4_frozen`).
4. **Selection stability closed under `hybrid` (`B = 20,000`, `delta = 0.010`)**:
   - `B = 20,000` Holm step-down achieved `0.0000` width flip rate (`23/23` lanes `100%` exact canonical arm+width across 32 seeds, `E4 0 / 1,165,824`), reducing `last` flips `9x` (`0.0245 -> 0.0027`).
5. **Post-repair conditional sign split at `n* <= 1`**:
   - `hybrid` passes `G3` on `repaired23` (`-0.00790` at `N = 32`, all 6 families negative). Conditioned on remaining `n* <= 1` roots, Go (`-0.0288`, `q` better) and Gomoku (`+0.0181`, `prior` better) retain opposite signs (`P4b` refuted), while unconditional impact is `-0.00037` (`< r / 13`).
6. **Convergence state entering Origin164 (`CONVERGENCE163.json`)**:
   - `converged`: `cost`, `budget`, `students`.
   - `narrowing`: `entry`, `selection`.
   - `exploring`: `flat_prior`, `decision_rule`, `deployment`.
   - `outside`: `P2` (unresolved; not promoted).

## 2. Work Items for Origin164 (In Order)
1. **Diagnose and repair `gomoku15_omok`, `go9_jp`, and audit the remaining 13 unrepaired lanes (GPU, first)**:
   - Run the Origin163 R01/R02 prior, value-side, and colour-flip probes across `gomoku15_omok`, `go9_jp`, and all remaining 13 unrepaired lanes before training.
   - Apply the exact Origin163 C03/C04 two-stage side-balanced GPU repair + 512-visit target regeneration to `gomoku15_omok`, `go9_jp`, and any other lane meeting a pre-registered frozen trigger (e.g., two-sided value bias or frozen `V4` low-load game loss `< 0.45`).
   - Do not use frozen Origin159 references as the sole repair pass criterion on value-biased lanes; freeze pre-registered low-load terminal game and fan-out criteria instead.
2. **Low-load 23-lane `G6` re-gate of `V4_repaired` (and `V2hybrid_repaired`)**:
   - Keep the R07/R08 low-load protocol (`1` worker on the 8 short-budget lanes, `<= 2` workers on the remaining 15 lanes, baseline median entry `< 0.50 * budget` in every lane, per-lane loss bound `< 0.40` with `u95_safe < 0.50`).
   - Gate `V4_repaired` across all 23 lanes with the expanded repaired network set to determine whether `V4_repaired` reaches `D3` with zero per-lane failures.
3. **Default-on readiness audit for value-identical `QUARTZ163_TT_REUSE=1` (`reuse`)**:
   - `reuse` already holds unconditional `D3` under R08. Verify memory ceiling, thread-pool lifecycle under long server runs, and clean rollback (`QUARTZ163_TT_REUSE=0`) if considering default-on promotion.
4. **Stop**:
   - Do not train new student width/loss arms (`students` is `converged`).
   - Do not pursue further value-identical micro-optimizations (`cost` is `converged`; `entry` is `narrowing` with `reuse` at `D3`).
   - Do not introduce lane-specific final-move rules.

## 3. Standing Prohibitions
- Never treat `memory.origin162.decision.last` as the engine's move (`native` is the engine move; `override_correction` must be applied natively).
- Never run a V2-vs-candidate game comparison without the low-load replicate discipline (`baseline median entry < 0.50 * budget` in every lane).
- Never promote `P2` (Gomoku7 `>= 30%` full-NN evaluation reduction plus original preregistered noninferiority), proxy gains, or own-evaluator diagnostics as substitutes for pre-registered gates.
- Never delete backups without an explicit duplicate audit and independent restore check.
- Never touch `/home/cosmosapjw/Dropbox/personal_projects/quartz`, completed Origin162 and earlier worktrees, or co-tenant processes.

## 4. Compute Estimate
- GPU repair for `gomoku15_omok` + `go9_jp` (+ any triggered lanes, ~2–4 lanes): `~65–130 GPU-s` (well inside `<= 600 GPU-s`), `~1,000–2,000` regeneration CPU-s.
- Low-load C09 game verification across 23 lanes (focused panels): `~3,000–4,500` CPU-s (`~25–35` min wall at 1–2 workers).
