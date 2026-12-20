# M01 Drift Audit

- Fixed `F-R02-1` (`us/400.0` cost key) and `F-R02-2` (excluded 309 `teacher_transfer` rows under `I9`).
- Verified alias-dedup + withdrawal replay idempotence (`max_drift=0.00e+00`).
- Paired-sign mass `m=(w+1)/(w+l+2)` keeps negative evidence and reserves >=1 seat per unused operator via largest-remainder.
- Zero confirmation data read.
- Verdict: PASS.
