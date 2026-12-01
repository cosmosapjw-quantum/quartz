# R06 constructive corrections

1. Swap covariance: the prior wording omitted the sign from the target contrast. With observation permutation Q and Dprime=-D, cprime=-Q c; Vprime=Q V Q^T. Corrected THEORY102.md. The invariant is algebraic relabelling; physical reverse query-order equivalence is not assumed.
2. Observation extraction: production first-return pair starts with zero-visit root edges and records the actual root-backed return. Diagnostic k4 revisits record the return directly, not W_after-W_before. The latter can differ due to rounding and is not the bounded variable in the theorem.
3. External tie: existing full readout is values[1]>values[0], so midpoint Lb>=Ur certifies b and Lr>Ub certifies r. Initial guard margin1e-10 is a separate decision. Implement exact naked full tie or a conservative midpoint margin, never silently change the full comparator.

The original constructor draft and R05 commit remain unchanged. This is a scoped mathematical/implementation-contract correction; no game data, covariance fit, acceptance tolerance or outcome selection has changed.
