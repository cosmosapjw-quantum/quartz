# R02 Drift Audit (attempt-3)

- Reconciled 1517 historical lineage rows + 9 v1.2/2026-12-28 (`role-access`, `reply-risk`, `clipr-graph`)/v1.3 entries.
- Quarantined 309 `teacher_transfer` rows under `I9_teacher_free`.
- Separated `C14` vs `C14R`, `M03 29e139cb` vs `a704a52a`, `S` vs `F` vs `A1`.
- New hypothesis `H-R02-SIG-CONSERVE`: exact conservation sum=`479` across `479` distinct physical signatures (vs naive `648`, `116` multi-operator signatures).
- Verdict: VERIFIED.
