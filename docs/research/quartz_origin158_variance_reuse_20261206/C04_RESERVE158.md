# N158-C04 — Taylor control variate and its paid Hessian graph

Date: 2026-12-06, Asia/Seoul. Status: derived; 120 finite binary-logit controls
checked. Reserve consumer, not an additional primary training arm.

## Second-order innovation construction

Let each row gradient g_i be differentiable on the segment from theta_s to
theta, and suppose its Jacobian J_i is M_i-Lipschitz there in operator norm.
Write Delta=theta-theta_s and store

`s_i(theta)=g_i(theta_s)+J_i(theta_s)*Delta`,
`mu_s(theta)=sum_i w_i*g_i(theta_s)+(sum_i w_i*J_i(theta_s))*Delta`.

For an actual positive proposal q and fresh iid draws, the estimator

`g_hat=mu_s(theta)+(1/m)sum_b (w_I/q_I)*(g_I(theta)-s_I(theta))`

is conditionally unbiased. Integrating the Jacobian difference gives

`||g_i(theta)-s_i(theta)|| <= (M_i/2)*||Delta||^2`.

R03's finite-sum second-moment calculation therefore yields

`Var(g_hat|history) <= ||Delta||^4/(4m) * sum_i w_i^2*M_i^2/q_i`.

The quartic displacement envelope is distinct from the ordinary CV's quadratic
envelope. It is not a claim that this estimator always has smaller actual
variance or lower complete cost at an arbitrary displacement.

For the prototype's scalar binary-logit row,
`g_i(theta)=(nu_i*sigmoid(theta*x_i)-y_i1)*x_i`,
`J_i=nu_i*p_i*(1-p_i)*x_i^2`. The maximum of
`|p(1-p)(1-2p)|` on `[0,1]` is `1/(6*sqrt(3))`, so a global valid constant is
`M_i=nu_i*|x_i|^3/(6*sqrt(3))`. This supplies an explicit theorem instance,
including actual nonunit target mass. A full ReLU network is not covered by
this globally smooth scalar construction.

## Resource graph and discriminating control

Refresh computes the population gradient and the declared Jacobian aggregate;
reuse computes that aggregate's product with Delta plus selected current
gradients and selected stored Jacobian products. The aggregate operator,
per-row representation and all matrix-vector work are paid. A dense full-head
Hessian can be more expensive than the work removed. A structured Hessian or
low-rank approximation would be a different consumer with its own residual.

In120 finite populations, explicit conditional means and the quartic envelope
were checked; maximum mean residual was `2.220446049250313e-16` and no positive
envelope excess occurred at the declared binary64 tolerance. In one fixed
three-row witness, reducing displacement `.2 -> .1 -> .05` gave Taylor-CV
variances `3.91635e-5 -> 2.17558e-6 -> 1.26668e-7`, while ordinary CV gave
`6.33709e-3 -> 1.71726e-3 -> 4.45104e-4`. These are finite gradient-control
observations, not measured training quality or runtime.

Direct157 parents: N157-R02, N157-R03. The new composition is a paid
Jacobian-predicted fixed-head control with an explicit quartic residual
envelope. Earlier curvature and snapshot principles remain acknowledged.
