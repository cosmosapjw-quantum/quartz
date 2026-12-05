# Independent analytic review of R06 and R10

Date: 2026-12-06 Asia/Seoul. Reviewer: literature158. Scope: independent algebraic derivation and premise inspection. Author finite checks were not used as proof. This review executes no new model training, game, or optimizer experiment.

Reviewed source identities:

- R06.md: 5f49ae37e8153845875c47233e41899790d54c3231165ab019a14d36e9663e45
- R10.md: dea9bee1e69c5d42dfcf31f226138cfb17acd8b0f4738597d3149e352a261823

## R06 — accepted for initial calibration-gradient discrepancy

For a fixed parameter and fixed legal mask, the policy gradient is the network's fixed logit Jacobian transposed times (nu*p-P). Both nu=sum(P) and P depend linearly on the stored target, while p and that Jacobian are common between teachers at this parameter. The value term is the common value Jacobian times2(v-z); its derivative is affine in z. Averaging identical calibration rows and including a common parameter-only regularizer therefore preserve g_alpha=(1-alpha)g_F+alpha*g_M. Nonunit masses cause no failure of this identity; a further nonlinear target normalization generally would.

For each seed, substitute g_alpha-g_ref=e+alpha*d and expand its squared Euclidean norm. The difference from the F endpoint is alpha*(A*alpha+2b), where A=||d||^2. For A>0, alpha>=0, the feasible set is [0,min(1,-2b/A)] when b<0 and {0} when b>=0. For A=0, d=0 and b=0, so the entire[0,1] interval is feasible. Their intersection contains zero and is a closed interval. Summing the three quadratic objectives gives derivative2*(sum(A)*alpha+sum(b)); projecting its unconstrained root onto that interval yields the stated minimizer. No probabilistic independence among seeds is required for this finite geometric statement.

This proves a common initial-gradient discrepancy property against the named reference, not improved later optimization, generalization, or playing strength. The stored float32 J target can violate exact affinity through rounding; the recomputed-gradient guard and byte-identical F fallback are finite implementation safeguards, not an exact-real theorem. The calibration-only selector must retain every attempted coefficient and charge actual work.

One wording refinement is required for accounting: nine common coefficient attempts imply up to27 seedwise J-gradient evaluations across three seeds, unless the implementation explicitly counts one batched call as an attempt. The source should not report nine individual gradients when all three seeds are evaluated.

## R10 — accepted with deterministic bound coefficients

Let A_t=T_t(theta_t)-T_t(phi_t)-eta_t*b_t. It is measurable before the current fresh draw. Because E[xi_t|F_t]=0, E<A_t,xi_t>=0 by conditional expectation. Thus E||A_t-eta_t*xi_t||^2=E||A_t||^2+eta_t^2*E||xi_t||^2. The L2 triangle inequality and the deterministic rho_t,B_t bounds give ||A_t||_L2<=rho_t*R_t+eta_t*B_t. A second L2 triangle inequality adds the potentially sample-correlated numerical error outside the square root. This is exactly the stated recurrence.

The added deterministic nonnegative-coefficient premise is essential for this unconditional scalar recurrence; predictable random coefficients cannot be pulled out of expectation without a bound. The result requires square integrability, the stated conditional centering and the same update sequence. It does not require teacher error and numerical error to be independent of past draws. The finite-time statement alone does not supply a theorem for an arbitrarily chosen random stopping time or a confidence bound from one observed trajectory.

For b=g_alt-g_ref, direct subtraction gives b=mean_i[(DeltaNu_i)*p_i-DeltaP_i]h_i^T. The displayed norm bound follows by matrix triangle inequality and ||p_i||_2<=1. With equal masses, b=-(DeltaP^T*H)/B, agreeing with the stated sign convention. No target renormalization is needed. In the ridge example, the endpoint spectral formula is valid when lambda>=0 and the reference unregularized Hessian is positive semidefinite with operator norm at most L_t; make lambda's nonnegativity explicit.

## Review disposition

The two substantive derivations are accepted within their stated scopes. The remaining requests concern selector cost units and explicit ridge typing. Retain original source versions and attach a narrow amendment check after these wording changes; no broad rerun is needed.

Amendment check: R06 now says nine joint coefficient attempts and at most27 seedwise J-gradient evaluations; SHA-256 is `023c436048d38a978e0e1bab588292192c05ebf120fb9fc2f1aa19530f6928c1`. R10 now states ridge `lambda>=0`; SHA-256 is `bb93b36bd55057372ee442d698f4c2b1538baa8931ede067da3b39733a58c7db`. The requested refinements are resolved. The algebraic acceptance remains scoped exactly as above.
