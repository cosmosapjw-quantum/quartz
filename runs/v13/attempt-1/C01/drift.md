# C01 Drift Audit

- Captured authentic RED failing logs against unmodified v1.2 binary (`rc-v12`), `coevol166.rs`, `worker174.py`, `train.py`, and raw `0.8508` AutoSim failure.
- Negative control (behaviors v1.2 already rejects: `missing_game`, `invalid_budget_scope` on virtual clock) PASSED.
- Verdict: PASS (red baseline locked prior to D02/C05 fixes).
