# M01 Drift Audit (attempt-3)

- Fixed `F-R02-1` (`us/400.0` cost key) and `F-R02-2` (excluded 309 `teacher_transfer` rows under `I9`).
- Verified 1-credit-per-signature conservation across 479 signatures (116 multi-operator), alias/dup/reverse/shuffle invariance (`max_drift=0.00e+00`).
- Honest disclosure: 32-seat discrete allocation matches uniform (`differs=False`); no 32-seat superiority claimed. 80/20 holdout delta=`+0.000131`.
- Zero confirmation data read.
- Verdict: VERIFIED.
