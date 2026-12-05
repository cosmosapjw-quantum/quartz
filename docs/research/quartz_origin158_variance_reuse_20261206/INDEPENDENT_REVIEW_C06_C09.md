# Independent review of C06/C09 finite reserve contracts

Date: 2026-12-06 Asia/Seoul. Reviewer: literature158. Reviewed implementation source: check_C02_C10.py, SHA-25680d8beee55483330384883cc498658239977baa665f157e03418645bdad4a633. This review independently checks the algebra and reads the actual finite controls; it does not relabel them as native performance experiments.

## C06: Poisson boundary correction — accepted for fixed horizon

For the declared finite irreducible kernel P, stationary pi, and centered Poisson solution (I-P)h=f-mu, mu=pi*f, summing the Poisson equation along a path gives

sum_t(f(X_t)-mu)=h(X_0)-h(X_T)+sum_t[h(X_{t+1})-(Ph)(X_t)].

Each summand in the final term has zero conditional mean given the current state and all prior history. Consequently adding (h(X_T)-h(X_0))/T to the raw average is unbiased for mu for any initial distribution when T is a fixed positive integer. Finite irreducibility gives the centered solution uniquely; aperiodicity is not needed for this algebra. Dividing by a data-dependent stopping time does not inherit the same result without further argument.

The concrete two-state witness uses P=((3/4,1/4),(1/2,1/2)), pi=(2/3,1/3), f=(0,3), h=(-4/3,8/3), and T3 from state0. Direct substitution verifies both Poisson equations and pi*h=0. The raw expectation is (0+3/4+15/16)/3=9/16, whereas the boundary term adds7/16 and gives mu1. The implementation enumerates all eight paths using exact rational arithmetic. This is a useful known-kernel reference control, not evidence of useful runtime savings when mu and the complete finite model are already available. Arbitrary MCTS replay does not satisfy those premises merely by being correlated.

## C09: leave-one-out adaptive control — accepted with dependence caveat

For each iid draw b at one common pre-batch parameter and proposal, beta_minus_b depends only on the other draws. Conditioning on those other draws makes beta_minus_b fixed and leaves E[G_s,b-mu_s]=0. Hence E[beta_minus_b*(G_s,b-mu_s)]=0 and the full average retains its target expectation. Bounded coefficients ensure integrability in the finite population. Updating parameters within the batch or fitting each coefficient using its own held-out outcome would change this premise.

The returned terms share other draws through their coefficients; they are not independent. The code correctly evaluates the complete joint distribution rather than dividing a one-term variance by the batch size. Its positive-part, ridge-regularized coefficient is a concrete heuristic, not the universally optimal CV coefficient.

The bounded counterexample is stronger than an unrestricted-sign example: let raw current gradients be zero, let independent controls Z1,Z2 be Rademacher, and choose beta_minus_1=(1+Z2)/2, beta_minus_2=(1+Z1)/2. Coefficients lie in[0,1], but the estimator has values(-1,1/2,1/2,0) with equal probability: mean0 and variance3/8, versus raw variance0. Thus centering survives while variance can worsen. The implementation retains this witness.

## Historical novelty scope

The bounded source search covered final157 research Markdown, Python and Rust files and the earlier full1091-context/3625-text screen. Generic cross-fitting appeared in137/138/151/153; leave-family-out appeared in138; sufficient-statistic union appeared in152/153; Caratheodory reserve appeared in156. No exact within-minibatch LOO-CV or Poisson-equation construction was found by those textual terms. This supports only the stated operational composition relative to inspected sources, not global mathematical novelty or exhaustive semantic review.

The source paths and exact search scope are retained in CANDIDATE_NOVELTY_ADDENDUM158.md. Neither finite reserve earns native cost, learning, strength, or inherited-history performance credit.
