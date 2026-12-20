# L02 Drift Audit

- Benchmarked CPU observers (`stat`, `lstm`, `plastic_ctm`, `cmm_koopman`) on Rust AVX2/FMA and counterfactual dev trajectories.
- Verified all H1 `covdir` mathematical invariants (opposite-covariance discrimination, explicit matrix parity, `||h||<=||mu||`, permutation/dup/collapse/mu=0, small-denom grad, exact param parity with `matched_mean`).
- Generated **1440 real server P8 self-play games** (`budget_scope=request, 8000us, reserve=1250us`) across 5 arms x 9 lanes x 16 x 2 panels, verified whole-game leak-free against frozen 1:1 eval set, and trained **40 CUDA fits** + 6 structural ablations.
- Delta MSE (H0-H1) = `-0.00112`, Delta CE (H0-H1) = `0.01148`.
- Shipping `Combo171` & `Gen2-174` remain frozen.
- Verdict: PASS.
