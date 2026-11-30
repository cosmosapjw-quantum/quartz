# Origin100 multigame family bounds

Evidence status: derived and implementation-verified by a synthetic censored-mirror check. This analysis correction is frozen before any Origin100 fresh game. Native and runner sources and their 91-query smoke are unchanged.

For candidate role c, use observed terminal signed payoff Y_c, or the censor interval [-1,1], and realized own evaluator-call cost C_c. Utility is Y_c - price*C_c through the frozen stopping horizon. Unobserved post-censor cost is not estimated.

Each family has one B32 selfmirror. Its two player payoffs obey Y_B,0 + Y_B,1 = 0 by zero-sum rules, including unresolved continuations. Therefore its paired utility is exactly -price*(C_B,0+C_B,1)/2, not an interval inferred by treating two role outcomes independently.

Candidate paired utility interval is the average of its two role utility intervals. Subtract the exact baseline paired utility to obtain net_delta_low/high, also stored as utility_delta_bounds. Rolewise intervals averaged directly remain mathematically valid but are unnecessarily loose; they remain in loose_rolemean_utility_delta_bounds for provenance.

The same tight family bounds feed Bayesian bootstrap summaries and MathHarness evidence. Chess and Go cutoff outcomes remain censored, never scored as draws. Hex5 and Hex7 external-versus-rollout evaluator variants share opening families and must not increase a pooled independent-family count.
