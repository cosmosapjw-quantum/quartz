# R07 Drift Audit

- Verified exact-Fraction tie boundaries (`L=0.48`, `U=0.05`), underpowered `B=192` rejection, slow-predictor net-loss, correlated bursts, bad denominator/count rejections, zero-norm covariance, oracle leak rule, and the v1.2 `1,620.660 ms` spike anchor.
- New diagnostic `FALS-CORRELATED-BURST`: shows identical total exceedances yield different `U` under clustering.
- Verdict: PASS.
