# N158-C09 — Within-minibatch leave-one-out control coefficients

Date: 2026-12-06, Asia/Seoul. Derived and independently reviewed; exact finite
prototype checked. Reserve adaptation, excluded from the frozen eight arms.

At one common pre-batch parameter and proposal, draw iid pairs `(G_t,b,G_s,b)`
as in R05 and let mu_s be the exact snapshot population mean. For each b,
choose a bounded coefficient beta_-b using only the other batch draws and
pre-batch information. Then

`g_hat=(1/m)sum_b [G_t,b-beta_-b*(G_s,b-mu_s)]`

remains unbiased. Condition on the other draws: beta_-b is fixed while the
excluded snapshot variable retains mean mu_s. Integrating gives zero expected
correction for each term. Bounded coefficients and finite gradient moments
supply integrability. Parameters and proposal must stay fixed throughout the
batch; sequential updates inside it change this argument.

An executable coefficient is a ridge-regularized regression using other draws,
clipped to[0,1]. Its centering anchor can be a pre-batch scalar/vector estimate;
no correctness of that anchor is needed for the leave-one-out expectation
identity. This allows current-batch adaptation without using a sample to fit
its own coefficient. Historical generic cross-fitting is acknowledged; this
specific within-batch sampling construction is the mutation.

The terms share coefficient data and become dependent. The R03/R05 variance
divided by m formula does **not** transfer automatically. Exact enumeration of
one27-path three-draw prototype gives mean2/3, variance365/729, versus raw
variance41/27. A separate bounded-coefficient counterexample has raw current
gradient zero and snapshot draws Z1,Z2=±1. Set
`beta_-1=(1+Z2)/2`, `beta_-2=(1+Z1)/2`. The estimator has exact mean zero but
variance3/8, greater than the raw variance zero. Both outcomes are preserved.

Ridge fitting, all pair exclusions and covariance evaluation are paid. These
small witnesses prove neither practical savings nor a better production arm.

Direct157 parents: N157-C08, N157-R09. New consumer: an explicitly centered
within-minibatch coefficient with its dependence/failure ledger.
