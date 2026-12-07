# Origin160 design — complete-cost search, size–quality frontier, low-budget regime

Date: 2026-12-07 (Asia/Seoul). Parent: Origin159 final attestation `f7d048d3`
(tree `fc7c09dd`), MathHarness159 SHA-256 `4804849c…`, 1,131 retained contexts.
Contract inherited from `NEXT160.md` (directions E–I), corrected by the R01 measurement.

## Directions

* **E′ — complete per-iteration cost at unchanged decisions.** R01 measured that the evaluator is
  6.7% (macro) of a search iteration; the process-CPU clock syscalls of the stopping poll and the
  receipt wrapper, the transposition table, allocation and the history-identity registry dominate.
  Value-identical package V: deadline-scheduled CPU polling, receipt clocks out of the fresh-search
  hot path, root identity by path id instead of history reconstruction, deterministic fast hashing
  of the identity registry, a precomputed feature-hash table with scratch buffers. Acceptance:
  identical root decisions and root action scores on a fixed panel; paired interleaved CPU timing.
* **F — size–quality frontier with held-out selection.** Rows × width students (data-size sweep,
  calibration early stopping); per-lane smallest width chosen on calibration roots and validated
  on test roots (selection-adjusted).
* **G — teacher mixture without local derivatives.** Paid truncated-path selector over the α grid
  compared with the full calibration grid (C06 of Origin159) and with α = 0.
* **H — low-budget regime.** Width-specific prior temperature (selection prior only; interior PUCT
  unchanged) calibrated at N = 8 on calibration roots; tested at N = 8, 32, 128 on test roots.
* **I — regime budgets on the deployment machine.** Jitter-aware root-minimum budget rule
  validated prospectively with zero initialization-only queries.

## Stage map

R01 cost decomposition (measured) · R02 exactness conditions for the package V · R03 deadline
polling and receipt accounting · R04 frontier selection with held-out validation · R05 data size
and early stopping · R06 truncated-path teacher selection · R07 low-budget prior temperature ·
R08 jitter-aware regime budget · R09 MathHarness160 accounting · R10 frozen contract.
C01 baseline and contract · C02 package V in Rust and identity panel · C03 data · C04 GPU training ·
C05 paired timing · C06 prior temperature · C07 frontier evaluation · C08 regime panel · C09 games and
independent recomputation · C10 MathHarness160, report, package, attestation.

P2 (Gomoku7 ≥ 30% full-NN evaluation reduction with the original noninferiority) stays separate
and unpromoted.
