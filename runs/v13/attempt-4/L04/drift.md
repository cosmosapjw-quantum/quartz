# L04 Drift Audit (attempt-4, FAILED)

- Generated all 5 self-play panels (`p600..p603`) and `gen1_mean_s2026492001.pt` on frozen RC `45772e11e316217e88510d2f7fa01adbb1e25fe2`.
- Primary `Origin174`-aligned `1:1` `ev_pool_mg` leak-free split passed (`tictactoe` `kept=4`, `zero_leakage_verified=True`).
- Crashed in secondary single-source diagnostic `eval_sources` loop on `g1_qtz_only` (`tools/v13/l03_l04_confirm.py:388`) with `ValueError: empty_rows: lane=tictactoe` because all `96` `g1q` `tictactoe` rows overlapped with `cum = g1 + g2` (`250` rows) in `tictactoe`'s finite symmetry-orbit space.
- Raw data preserved intact at `/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/L04_a4_attempt4_failed_diag_ttt_empty`.
- `G01` `k=7` unexposed; `confirmation_k` remains `7`, rotating `learning_confirmation_k` to `5`.
- Verdict: FAILED (secondary diagnostic exception handling bug).
