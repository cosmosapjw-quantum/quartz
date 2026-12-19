## QUARTZ 1.2.0 for Linux x86-64

API 1.1 remains compatible. The transposition table now groups operations by bucket while preserving their order and recycles cleared storage. Use `clear_tt_pool` with `clear_cache` to release the recycled buckets. Rules, mathematical controller and neural observer roles remain unchanged. The two serving checkpoints and seven family observers are unchanged.

### Measured on Ryzen 5900X and RTX 3070 8 GB

- The 144-request fixed-work comparison used 10.43% fewer CPU instructions in the default configuration. The 3,422 matched GPU pairs had no missing or different visit distributions.
- The default search gate measured a worst-lane search p95 of 7.815 ms, zero queries over 12 ms and zero first-block overruns. Peak reserved GPU memory was 1,034 MiB.
- For the optional request profile set `budget_scope=request`, `budget_us=8000`, `budget_reserve_us=1250` and `hard_budget=true`. The two low-load worst-lane client RTT p95 values were 7.746 and 7.528 ms. Their 95% interval upper endpoints were 7.915 and 7.582 ms. Shared-load diagnostic p95 reached 8.620 and 9.409 ms. This profile trades away search effort. Diagnostic overruns occurred even at low load. No per-request guarantee or strength gain is claimed.
- Across nine lanes, 3,456 default-scope games against 1.1.0 with matched Gen2 weights produced 1,437 wins, 605 draws and 1,414 losses. The seven-family score was 50.36%, with a one-sided 95% lower bound of 49.35% against a 48% margin. No superiority claim.
- All 1,512 training games finished. The three Gen2 heads met the Gen0 non-degradation test. Exploratory generator comparisons across four panels do not establish a general training advantage. New research weights are excluded.

### Install and roll back

Download the five assets together. Verify `sha256sum -c release-assets.sha256`, extract `quartz-release.tar.gz` into an empty directory, then run `sha256sum -c CHECKSUMS.txt` and `./bin/mcts_demo --version`. See ROLLBACK.md and docs/production/v1.2.0/README.md for the CUDA smoke test and side-by-side rollback. The older 1.1.0 client latency target remains unresolved.

The archive SHA-256 is `c78d3bc97fa0d3d388f15c37014c62583925879aae5b139bfd542adc6f141e31`. The [source](https://github.com/cosmosapjw-quantum/quartz/commit/2cf67f9b14be72e47a03e8064bb44ad38b49ecad) and [experiment reports](https://github.com/cosmosapjw-quantum/quartz/tree/evidence/quartz-v1.2-convergence-20261215/runs/v12conv/attempt-7) identify the runs. Raw traces stay in the research archive. The attached approval includes the clause-level evidence digests.
