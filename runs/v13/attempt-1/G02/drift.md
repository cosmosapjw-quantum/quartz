# G02 Drift Audit (attempt-1, FAILED)

- Preserved raw outputs at extdrive `raw/G02_attempt1_failed/suite_{0..6}/result.json`.
- Suite summary (`2,560` games, `negative` weight-swap rejected, `gt12=0`, `b0=0/0`):
  - `suite_1` (`wide169_prod_vs_fixed`): `macro=0.6150`, `lo95=0.5699`, `fail=0`
  - `suite_2` (`combo171_prod_vs_fixed`): `macro=0.6362`, `lo95=0.6001`, `fail=0`
  - `suite_3` (`combo171_prod_vs_alloc`): `macro=0.6401`, `lo95=0.6079`, `fail=0`
  - `suite_4` (`gen2_174_prod_vs_fixed`): `macro=0.6010`, `lo95=0.5720`, `fail=1` (`tictactoe`: `W/D/L=0/61/3`, `score=0.4765625`, `upper95=0.4935897 < 0.50`)
  - `suite_5` (`rapfi_free`): `macro=0.5680`, `lo95=0.5310`, `fail=0`
  - `suite_6` (`rapfi_fair`): `macro=0.6103`, `lo95=0.5717`, `fail=0`
- Root causes identified:
  1. `g02_league.py` invoked legacy `sample_openings` instead of a sealed 3-ply/4-ply opening bank, collapsing `tictactoe` to 8 distinct 1-ply clusters where `W=0, L=3` yields `(5/8)^8 = 0.0233 < 0.025`, causing the 97.5% bootstrap upper bound to fall below `0.50` mechanically.
  2. Legacy `arena.py` XORed `int(swap) * 7919` into move seeds, violating `ARENA.md` §1 Common Random Numbers across color swaps.
- Action: Close `(G02, 1, FAILED)`, invalidate `C08..G02`, add sealed 3-ply/4-ply `g02_league` role in `opening_bank.py`, enforce CRN swap seeds in `g02_league.py`, bump confirmation counter to `k=5` (`1/alpha_5=600`), and re-run cleanly.
