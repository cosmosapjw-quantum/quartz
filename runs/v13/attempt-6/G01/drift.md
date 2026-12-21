# G01 Drift Audit (attempt-6, k=6, FAILED)

- Sealed RC commit `ce12bb0b9ce749a5a5277afb2c782d4a7bc441b5`, binary `09b2386a8388a69db069e0b10e6330c91f0c245d798044881b6e0794c8640400`, freeze `038e1109b72eb52b33887b13d7632d4dea3612db39a67173521b1db0cea041a1`.
- Preserved staged raw files at `/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw/G01_k6_attempt6_failed/Combo171_low/` (`887` completed games, `0` cap hits, `444` schedule rows, `50,905` moves; `25,466` RC moves: `p50=6.485ms`, `p95=6.599ms`, `p99=6.770ms`, `>8ms=30 (0.118%)`, `>100ms=0`, max observed before hang `48.395ms`).
- Failure point: `Combo171_low` round `49`, `othello8/49/1`, `step=23`, `side=rc`: `gpu QZ173 recv failed: unix gpu ipc poll timeout` (> `85.0ms` mandatory-root deadline).
- Root causes (two regressions introduced in `b4cedebf`):
  1. `tools/v13/worker_v13.py` replaced `mux.select(0.250)` + `gc.collect(0)` (`0.004ms`) with `mux.select(0.005)` + full Gen-2 `gc.collect()`, walking `~160k+` PyTorch/NumPy startup objects (`25.97ms` in RAM, `>85ms` when startup pages sit in NVMe swap under `swappiness=60`, `35.1 GiB` swap). Adding `gc.freeze()` after worker init reduces `gc.collect()` to `0.0005ms`.
  2. `tools/v13/g01_joint_p8.py` added a 300s mid-stratum idle sleep every 20 rounds matching long-running external jobs (`rec_microphysics`), causing `kswapd` to page out worker/server memory at `r=20` and `r=40`, and mixed `WORKER_CORES` with `ARENA_CORES`.
- Action: record `(G01, 6, FAILED)`, invalidate `C06`, patch `worker_v13.py` (`gc.freeze()` + Gen-0 idle GC), remove the 300s mid-stratum sleep, partition `WORKER_CORES=[0,1,2,12,13,14]` disjoint from `ARENA_CORES=[3..8,15..20]`, and advance exposed `k=6` permanently to `k=7` (`1/alpha_7=1120.0`).
- Verdict: FAILED (preserved; remediating at `k=7`).
