# N158-C10 — Exact fixed-head CE teacher-moment closure

Date: 2026-12-06, Asia/Seoul. Derived; finite implementation checked on100 heads.
Reserve cache representation; no full-network or runtime improvement claim.

Fix feature rows h_i, legal masks M_i, nonnegative target rows y_i with legal
support, weights w_i, and actual masses nu_i. Define the target moment

`T=sum_i w_i*y_i*h_i^T`.

Expanding the cross entropy gives, for every head Theta,

`F(Theta)=sum_i w_i*nu_i*log Z_(M_i)(Theta*h_i)-<Theta,T>`,
`grad F(Theta)=sum_i w_i*nu_i*p_i(Theta)*h_i^T-T`.

Thus the target-dependent term of **every** snapshot mean is represented by
the same T. R03's selected innovations also need only nu_i, features and
snapshot/current probabilities. A CV-only consumer can retain T and the
per-row masses instead of reading individual target rows during every refresh.
Raw per-row gradients and R05 damping below beta one still require individual
targets unless another valid representation is supplied.

Two target datasets with the same nu_i and T induce the identical fixed-head
CE objective and gradient at every Theta, even if their individual target rows
differ. The prototype constructs such a pair by perturbing two target columns
along a nonzero vector in the kernel of the weighted feature transpose. Across
100 heads, their maximum loss/gradient discrepancy is2.2205e-16. Direct row
evaluation versus the moment form gives maximum loss residual4.4409e-16 and
gradient residual1.5203e-16. These are binary64 checks of the exact algebra.

Changing one feature while retaining old T yields gradient error0.0942809 in
the explicit negative control. Hidden-feature updates therefore invalidate
this cache. The construction is a sufficient statistic for a named objective,
not an inference from low dimension to predictive MCTS sufficiency.

Constructing T costs a paid target/feature reduction and storing it costs A*d
numbers. This may exceed the n*A target storage when n<d. Refresh still needs
the population probability/feature reduction and a dense subtraction; an
implementation already fusing target subtraction into each outer product may
gain little or lose time. Record those actual costs rather than treating
algebraic closure as automatic acceleration.

Direct157 parents: N157-C02, N157-R05. The new consumer is the exact
teacher-dependent CE moment retained across all fixed-feature snapshots.
Generic sufficient statistics and prior coreset work are historical concepts;
the new scoped identity is the displayed loss and its cache obligation.
