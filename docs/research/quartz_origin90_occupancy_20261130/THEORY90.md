# Origin90: occupation, continuation and value of selective computation

## Domain and cost
The finite Markov state includes game history, acting seat and every retained evaluator/search state. Freeze evaluator, opponent B32, tie rules, physical call definition and per-root reset. Terminal signed payoff Y is -1,0,1; reported score is (Y+1)/2. Lambda=1/100 has units signed payoff per own physical NN evaluation. A macro-action includes search expenditure and a board move. Opponent costs are measured as runtime work but excluded from this actor utility. Terminal state is absorbing with zero further cost.

## Proposition1: two exact performance-difference identities
Write V_t^pi(x)=E_pi[Y-lambda*sum_{s>=t}N_s|X_t=x] and Q_t^pi(x,a)=-lambda*n(x,a)+E[V_{t+1}^pi(X')|x,a]. For finite expectations and a common initial distribution,

J(rho)-J(pi)=sum_t E_{d_t^rho}[Q_t^pi(X_t,rho(X_t))-V_t^pi(X_t)].

Interchange pi and rho and negate to obtain the equally exact dual form

J(rho)-J(pi)=sum_t E_{d_t^pi}[V_t^rho(X_t)-Q_t^rho(X_t,pi(X_t))].

Proof: each conditional Q-V term has expectation E[-lambda*N_t+V_{t+1}-V_t] along the relevant policy trajectory. Sum telescopes. The terminal value is Y and the initial value is the reference J. Finite horizon removes a limiting interchange. For stochastic policies replace selected-action Q by its policy expectation. This is the finite-horizon cost-augmented specialization of the established performance-difference principle, not a novelty claim for the lemma.

For deterministic fixed opening, checkpoint and seat, define W^rho=100*V^rho and let h_t be every own decision on the pi game path. Evaluating both first choices followed by rho gives integer contributions D_t=100*deltaY_t-deltaN_t. Then exactly

sum_t D_t = 100*(Y_rho-Y_pi)-(N_rho-N_pi).

Root extra cost remains even if the played action is unchanged. Proof-bypass contribution is zero only when action, cost and future state agree. Omitting any unequal-cost decision invalidates this equality. If the opponent or evaluator is stochastic, the expectation theorem remains but a single paired-path exact integer equality needs an appropriate expectation calculation.

Computational form: store forced-first-action terminal continuations for GEOM, frozen FULL_G and C0. For complete GEOM occupancy use FULL_G continuation and frozen FULL_G first decision for the dual identity. For a single rescue return to GEOM afterward, its paired label is DeltaY-lambda*(DeltaN_root+DeltaN_future). That one-rescue label is not automatically the repeated learned policy value.

## Proposition2: continuation and occupancy substitutions can reverse signs
An extra root call costs0.01. If baseline-continuation values of two actions are0 and1, true rescue gain is0.99. If C0-continuation values are both0, its surrogate gain is-0.01. Separately, advantages +1 and-1 averaged under state masses(0.9,0.1) give0.8, but masses(0.1,0.9) give-0.8. These finite counterexamples identify a repairable target/sampling mismatch, not a no-go for rescue.

## Proposition3: posterior mean, downside and information value
For a finite joint payoff/cost support z_j=deltaY_j-lambda*deltaN_j and Dirichlet(alpha) posterior with A=sum alpha, p_j=alpha_j/A,

m=sum p_j*z_j, v=(sum p_j*(z_j-m)^2)/(A+1).

The posterior random mean M=sum theta_j*z_j has E[M]=m and Var[M]=v by Dirichlet second moments. Cantelli gives P(M<=0)<=v/(v+m^2) when m>0. Thus m>sqrt((1-alpha_tail)/alpha_tail*v) is a sufficient model-conditional downside gate. A generalized posterior using fractional family mass is explicitly a power-likelihood model; this probability is not a frequentist population noninferiority certificate.

For one hypothetical unit-mass categorical observation from the stated Dirichlet model, updated mean m_j=(A*m+z_j)/(A+1). The expected value of choosing stop versus rescue after observing it is EVSI=sum p_j*max(0,m_j)-max(0,m)>=0, since sum p_j*m_j=m and positive-part is convex. Actual retained opening families contain correlated fractional-mass root labels; the formula is not their exact joint acquisition value. The implemented TRAIN replay uses it only as a ranking surrogate under a fixed measured collection-call cap, alongside FIRST and ENTROPY. It is not identified with the value of one live search visit, and ADD/SHRINK mixtures expose no exact EVSI. Deploy a rule from TRAIN/CAL, then measure the complete resulting policy independently.

## Proposition4: information geometry and statistical mechanics
For prior rescue probability p0 in(0,1), expected net advantage g, temperature eta>0 in utility units, maximize q*g-eta*KL(Ber(q)||Ber(p0)). Strict concavity gives q*=sigmoid(logit(p0)+g/eta), second derivative -eta/[q(1-q)]. The Bernoulli Fisher metric is1/[p0(1-p0)]. Exact boundary priors restrict support. This supplies a controlled soft policy construction; temperature is an explicit research control.

For posterior-predictive support p_j and utility z_j, a KL-robust alternative solves min_q sum q_j*z_j subject to KL(q||p)<=epsilon. Interior solution q_beta,j=p_j*exp(-beta*z_j)/Z(beta); d log Z/d beta=-E_q[z], d2 log Z/d beta2=Var_q(z). The code shifts z by its minimum and bisects the monotone KL constraint. Epsilon is a distributional sensitivity parameter, not a posterior confidence level. No physical thermal bath or thermodynamic constant is assumed: this is the Gibbs variational structure of a computational allocation model.

## Proposition5: compact output simulation relation
Fix the exact native readout, stopping signs/guards, tree/cache inputs and fallback callback decisions. If omitted JSON/trace objects are output-only, the full and compact states map to the same scientific/search state after every transition; induction preserves root choice, physical/logical calls and future game history. The changed source must establish this premise and actual matches test its implementation. Serialization and allocation cost can differ. Full audit mode remains available for unabridged evidence.

## Sources and implementation status
Kakade and Langford2002, Approximately Optimal Approximate Reinforcement Learning, https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf supplies the policy-difference tradition; finite-horizon signed-compute form above is derived here. Hay, Russell, Tolpin and Shimony2012, Selecting Computations, https://proceedings.mlr.press/r10/hay12a.html motivates Bayesian selection and metalevel decision quality; our deterministic cached neural tree does not inherit their sample assumptions automatically. Detailed primary-source checks are retained separately.

Derived: propositions under stated hypotheses. Numerically checked: exact rational finite fixtures and Wolfram symbolic derivatives in theory90_checks and theory90_wolfram. Experimental: actual Quartz policy benefit and compact end-to-end speed await C stages. No strong no-go is asserted.
