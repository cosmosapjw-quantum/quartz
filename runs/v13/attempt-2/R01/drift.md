# R01 Drift Audit (attempt-2)

- Separated all 6 estimand families bound to `B01` `next_k=15`, `learning_k=10`.
- New hypothesis `H-R01-FILTRATION-STOP`: outcome-blind pre-run gate vs opened-round alpha burn; remaining P8 sum = `1/300` (`0.003333`).
- Telescoping check over `k=1..1000` verified `< 0.05` via exact `Fraction`.
- Verdict: VERIFIED.
