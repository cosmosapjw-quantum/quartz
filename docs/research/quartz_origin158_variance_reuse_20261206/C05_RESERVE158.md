# N158-C05 — Antithetic categorical innovations with an ordering check

Date: 2026-12-06, Asia/Seoul. Derived; exact finite prototype checked. Reserve
consumer, excluded from the frozen primary arms.

Let C01's integer grid have S cells, let I(J) be its categorical decoder, and
let `Z(J)=w_I*delta_I/q_I` use the actual grid probabilities. If J is uniform,
`J'=S-1-J` is also uniform. Therefore
`mu_snapshot+[Z(J)+Z(J')]/2` is an unbiased current-gradient estimator. The
integer complement avoids the endpoint error of mapping a floating zero to
one. It preserves marginal laws without asserting independent draws.

Writing V for the trace variance of Z and
`C=E<Z(J)-EZ,Z(S-1-J)-EZ>`, its variance is `(V+C)/2`. Two independent draws
instead give V/2. Thus improvement is equivalent to negative cross covariance;
it does not follow from the word antithetic. For a scalar sorted grid function,
one term is nondecreasing and the reflected term nonincreasing. Expanding the
expectation of the product of differences for two independent grid cells proves
their covariance is nonpositive. A general vector innovation has no such scalar
ordering guarantee. Sorting current gradients would itself require paid work.

Exact witness: a uniform four-cell scalar sequence `(1,-1,-1,1)` yields paired
variance1 versus iid-pair variance1/2, so a bad ordering doubles variance.
The sorted sequence `(-1,-1,1,1)` yields zero paired variance with the same
marginal law. Both have exact mean zero. C05_CHECK retains both outcomes.

A future implementation can choose an order from predictable snapshot data and
measure the resulting innovation covariance. It must retain both actual
probabilities and current gradients, charge ordering, and avoid claiming that
the snapshot order certifies monotonicity after parameters change.

Direct157 parents: N157-C08, N157-R02. New scoped construction: finite-grid
antithetic coupling of actual-q corrected snapshot innovations, including an
ordering-dependent failure witness. No production variance or runtime credit.
