# V01 Drift Audit (attempt-13, FAILED)

- `D03` fault matrix recheck passed (`21/21, fd_drift=0`).
- `G_PROD_04` standard `search` 8ms latency check passed on all 9 lanes (`p95=5482.8..7682.1us <= 8000us`).
- Search-scope direct arena failed with `gpu QZ173 recv failed: unix read deadline exceeded` (`go9_cn` pair 14 on run 1, `othello8` step 24 on run 2) during an external `8.6 GB /dev/shm + rustc` `kswapd0` swap storm (`MemFree=457 MiB, so=30 MB/s, wa=68%`).
- Root cause: `mlock_resident_pages(1350)` had a `64 MiB` VMA ceiling that left `libtorch_cpu.so` (`289 MiB`), `libcublasLt.so.12` (`601 MiB`), and `mcts_demo` (`30.3 MiB`) unlocked (`0 MiB` locked), causing page re-faults behind `kswapd0` NVMe flush; `v01_compat.py` also did not call `mlock_resident_pages`.
- Raw artifacts preserved under external `raw/V01_a13_failed_swap_eviction`.
- Remediation: harden `mlock_resident_pages(2350)` to lock `.so` VMAs up to `700 MiB` (capped at `3,800 MiB < RLIMIT_MEMLOCK 4 GiB`), pin `mcts_demo` via `mmap`/`mlock` in `PersistentServerV13`, and rotate `F01(15)/V01(14)` without modifying `src/`.
- Verdict: FAILED.
