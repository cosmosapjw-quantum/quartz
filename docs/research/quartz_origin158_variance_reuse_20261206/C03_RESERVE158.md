# N158-C03 — Integer precision allocation for compressed innovations

Date: 2026-12-06, Asia/Seoul. Status: derived finite design; exact DP prototype
checked. Reserve consumer; no production precision change or campaign result.

## From per-entry quantization to an allocation objective

For C02's fixed-head probability cache, suppose row i has A_i legal entries and
a declared quantizer with entrywise absolute error at most `2^(-b_i)`. Then

`||e_i|| <= nu_i*||h_i||*sqrt(A_i)*2^(-b_i)`.

Consequently its centered compression-noise variance is at most

`E(b)=sum_i a_i*4^(-b_i)`,
`a_i=(w_i^2/q_i)*nu_i^2*||h_i||^2*A_i`.

This is a bound on the compression component, not on the entire innovation.
C02's centered triangle inequality composes it with exact-CV variance. A
quantizer with a sharper half-step bound can incorporate that constant into
a_i. The assumed entrywise error must be checked for the actual format; it is
not an outward certificate for arbitrary floating conversion.

For finite allowed precisions `b in {0,...,bmax}` and integer storage cost c_i
per precision level, minimize E subject to `sum_i c_i*b_i<=B`. The exact finite
dynamic program is

`D_j(s)=min_b [D_(j-1)(s-c_j*b)+a_j*4^(-b)]`,

with `D_0(0)=0` and unavailable states infinity. Induction on rows proves that
each state contains the minimum over every admissible precision prefix.
Taking the minimum over `s<=B` gives the finite design optimum. This is an
integer memory/error allocation, distinct from R04's probability allocation.

## Executed witness

For `a=(1,4,16)`, `c=(1,1,1)` and budget B=6, the optimum is precision tuple
`(1,2,3)` with envelope `3/4`. Uniform tuple `(2,2,2)` has envelope `21/16` at
the same declared budget. The executable DP is compared with exhaustive
enumeration of all343 finite tuples for each of ten budgets. All comparisons
are exact rational arithmetic in `C03_CHECK.json`.

The cost unit here is one declared precision level per coordinate group.
An actual cache layout must substitute its row lengths, headers, alignment and
decoder work; those costs can remove a nominal storage or time gain. This
prototype is optimal for its finite envelope model, not for native training
loss, runtime or all possible quantizers.

Direct157 parents: N157-R07, N157-C08. Earlier trace-window resource allocation
is a useful component; the new consumer allocates quantization precision using
the actual importance law and fixed-head gradient sensitivity. No historical
failure is relabeled as an empirical success.
