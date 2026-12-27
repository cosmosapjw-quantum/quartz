# G01 Drift Audit (attempt-8, k=9, FAILED)

- `Combo171_low` completed 1800/1800 rounds (`pass=True`, `L_e_score=0.5067`, `rc_gt100ms=0`).
- `Combo171_shared` aborted at round 978/1800 (`tot_rc=497515`, `gt8=342 [0.0687%]`, `gt100_rc=5`, `chess step=22 unix read deadline exceeded`) during concurrent external `vivado` and `metroflow-q16-causal` (`4x metroflow-qim-run` + `2x cc1plus`) swap pressure.
- Root cause: `shared_load.py` locked 2342 MiB of `.so` VMAs first (consuming 58.6% of the 3999 MiB per-UID `RLIMIT_MEMLOCK` and starving `rc_w`), and `mcts_demo --server` had 0 bytes of anonymous heap locked.
- Preserved all raw files under `/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/G01_k9*`; advancing permanently to `k=10` per `ARENA.md §4`.
