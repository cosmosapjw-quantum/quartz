# N158-C06 — Poisson boundary correction for a known replay kernel

Date: 2026-12-06, Asia/Seoul. Derived and independently reviewed; exact finite
prototype checked. Known-kernel reference consumer, not an adaptive MCTS claim.

Let P be a finite irreducible Markov transition matrix, pi its stationary law,
and f a finite scalar/vector observation. Put `mu=pi*f`. The centered Poisson
solution satisfies `(I-P)h=f-mu` and `pi*h=0`. Aperiodicity is not required for
this finite algebraic equation. For a chain following P from any initial law,

`sum_(t=0)^(T-1)[f(X_t)-mu] = h(X_0)-h(X_T)`
`  + sum_(t=0)^(T-1)[h(X_(t+1))-(P*h)(X_t)]`.

This follows by substituting the Poisson equation and telescoping. Each term
in the last sum has conditional mean zero. For a **fixed deterministic integer
T>=1**, the boundary-corrected average

`mean_t f(X_t) + [h(X_T)-h(X_0)]/T`

is therefore unbiased for mu, even without a stationary initial law. The raw
offstationary average need not be unbiased. A random stopping time followed by
division by that random T requires a new argument; it is not justified here.

The exact two-state prototype uses
`P=((3/4,1/4),(1/2,1/2))`, `pi=(2/3,1/3)`, `f=(0,3)` and
`h=(-4/3,8/3)`. From X0=0 at T=3, all8 paths are enumerated: the raw expected
average is9/16, the expected boundary correction is7/16, and the corrected
expectation is1. Its variance17/16 is recorded without claiming improvement.

This reserve turns the attachment's missing conditional-law premise into a
concrete small-kernel test. Knowing f, pi and P in this finite reference can
already determine mu; solving this toy problem is not a computational saving.
An approximate learned kernel or approximate Poisson solution leaves a residual
that must be propagated explicitly. Current adaptive Quartz MCTS has not been
shown to obey this known fixed kernel. The construction must not be relabeled
an iid correction for arbitrary correlated replay.

Direct157 parents: N157-R06, N157-C06. Novelty is the fixed-horizon correlated
replay boundary ledger and executable Poisson witness. Generic successor
representations and predictive memory already exist in the historical record.
