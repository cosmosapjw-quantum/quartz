# R05 supplement — computable retention and allocation laws

All results are conditional direct derivations and standard mathematical constructions newly applied to this dormant-cut controller. They are not global novelty claims or measured Quartz gains.

## A. First-use retention option
Assume a capsule has an independent per-request compatible first-use hazard p in[0,1], discount gamma in(0,1), fresh-reconstruction cost c>=0, rehydration cost r>=0, and holding price h>=0 per request. Values and costs have the same unit (e.g. CPU seconds under a declared byte-time price). V is the value of the specified hold-until-first-use policy, not an optimized free-abandonment value. Under the same stationary model, allowing immediate free abandonment gives max(0,V). The option ends at its first successful use; repeated-use memory needs a different continuation term.

Pay h now, then with probability p use the capsule next request for saving c-r, otherwise continue. The Bellman equation is
V=-h+gamma[p(c-r)+(1-p)V].
Since 1-gamma+gamma*p>0,
V=[gamma*p*(c-r)-h]/[1-gamma+gamma*p].
Hence V>0 iff gamma*p*(c-r)>h. If admission costs w, admit iff V>w; w must not be subtracted a second time from post-admission decisions.
At p=0 and h>0, V=-h/(1-gamma)<0. At h=0,p>0,c>r the option is positive. As gamma tends to1 with p>0, V tends to c-r-h/p: expected waiting cost matters. This is a tractable retention option, not an assertion that the actual adversarial game's hazard is stationary or known.

## B. Information-priced metacontrol
For a finite set of feasible controller actions (including skip), let q_i>0, sum q_i=1 be a reference policy, g_i a net utility and tau>0 a price with the same units as g. Maximize
F(p)=sum_i p_i*g_i-tau*sum_i p_i*log(p_i/q_i).
Set Z=sum_i q_i*exp(g_i/tau), p_i*=q_i*exp(g_i/tau)/Z. Substitution gives
F(p)=tau*log(Z)-tau*KL(p||p*).
Nonnegativity of KL proves the unique maximizer on this positive-reference simplex. tau→0 concentrates on maximal g; tau→infinity approaches q when utilities are fixed.
A resource multiplier may be included in g_i=u_i-lambda_cpu*c_i-lambda_mem*b_i, but this only solves the stated expectation-constrained/penalized subproblem. The native byte cap is enforced independently. Unknown gain/cost estimates do not inherit the optimum of the exact model.
The expression is an information-constrained decision objective. tau is not k_B*T and no physical heat claim is made.

## C. Adversarial dormant-branch coverage
There are K equally useful possible next branches, exactly k<K may be retained, each hit saves b>=0, each retained item costs h>=0. The opponent observes the retention distribution but not its realized random subset and chooses one branch. For any scheme let rho_i be inclusion probability. sum_i rho_i=k, so min_i rho_i<=k/K. Uniform random k-subsets attain rho_i=k/K for every i, hence the maximin expected net payoff is b*k/K-k*h.
If the opponent sees the realized retained subset, it can choose an omitted branch and the hit guarantee is0. The information pattern is essential.
This elementary game motivates a bounded exploration component for memory admission when future opponent choices are uncertain. It does not prove that uniform retention is best under unequal costs/benefits, or that a full MCTS wins more games.

## D. Nonequilibrium observable
For a chosen finite Markov approximation with positive paired fluxes a=p_i*w_ij,b=p_j*w_ji, (a-b)*log(a/b)>=0 because log is increasing. Thus sigma=(1/2)sum_ij(a-b)log(a/b)>=0, in inverse-time units. Irreversible eviction or non-Markov coarse state may violate the finite-rate prerequisites.
This algebra provides an interpretable diagnostic only after a model is fitted. No entropy-production values will be reported from tier transition counts alone, and no controller is selected merely for increasing this quantity.

## Computational boundaries
A–B will receive independent symbolic checks in R07. D has an elementary sign proof; a CAS returning the inequality unevaluated is not a failed proof or a verified CAS result. A meaningful native check must still establish ownership, legal state reconstruction, exact evaluator dependency and full cost.
