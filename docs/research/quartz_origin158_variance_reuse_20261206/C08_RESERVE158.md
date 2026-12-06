# N158-C08 — Rejective unique-row innovation sampling

Date: 2026-12-06, Asia/Seoul. Derived finite design; exact prototype checked.
Reserve alternative to the frozen with-replacement production sampler.

For positive design weights omega_i and `1<=m<=n`, assign an m-element subset S
probability `prod_(i in S)omega_i/e_m(omega)`, where e_m is the elementary
symmetric polynomial. Its recurrence
`E_j(k)=E_(j-1)(k)+omega_j*E_(j-1)(k-1)` computes the normalization in O(nm)
arithmetic. Exact inclusion probabilities are

`pi_i=omega_i*e_(m-1)(omega_without_i)/e_m(omega)`,
`pi_ij=omega_i*omega_j*e_(m-2)(omega_without_i,j)/e_m(omega)` for i!=j,
and `pi_ii=pi_i`.

For predictable snapshot innovations delta_i, use
`g_hat=mu_snapshot+sum_(i in S) w_i*delta_i/pi_i`.
Each row occurs at most once. Taking expectation of its indicator proves
unbiasedness. The exact one-subset trace variance is

`sum_ij (pi_ij-pi_i*pi_j) * <w_i*delta_i,w_j*delta_j>/(pi_i*pi_j)`.

There is no extra1/m factor in this Horvitz–Thompson sum. In the uniform case
pi_i=m/n and w_i=1/n, it becomes the usual selected-row average. At m=n its
variance vanishes. Uniform without-replacement variance is `(n-m)/(n-1)` times
the variance of an iid size-m average, but this does not establish a universal
ordering between arbitrary unequal-probability designs.

The prototype checks20 finite population/design pairs by exact subset
enumeration independently of the polynomial recurrence. For omega=(1,2,3,4),
m=2, inclusions are `(9/35,16/35,3/5,24/35)`. A separate uniform n=5,m=2 witness
has variance3/4 versus iid variance1. Normalization, means, inclusion sums,
variance formulas and the full-population limit all agree exactly.

The DP, storage, sampling and inclusion-probability calculation are paid costs.
A finite-grid implementation must match its actual subset law; simply rounding
the recurrence's conditional probabilities and retaining the ideal pi_i is not
an exact implementation. No production sampler or speed result is claimed.

Direct157 parents: N157-C08, N157-R02. New consumer: remove repeated selected
row work with a precise subset law and joint-inclusion variance ledger.
