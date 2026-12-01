# Conditional-moment bound for a free-vs-paid metacontroller

Post-frozen-arena theoretical mutation, separate from the preregistered comparison.

For any square-integrable posterior conditional mean X=E[D|O,h] with E[X|h]=m and Var[X|h]=v, the tower property and x_+=(x+|x|)/2 give
G_info=E[X_+|h]-max(m,0)=(E[|X||h]-|m|)/2.
By Cauchy-Schwarz, 0<=G_info<=(sqrt(m²+v)-|m|)/2.
The upper bound is sharp: let X take ±sqrt(m²+v) with probabilities chosen to match mean m (degenerate limit v=0).
For fixed nonnegative purchase cost k, any certified v_upper>=v satisfying v_upper<=4k(k+|m|) implies the best free action weakly dominates purchase in expected utility. Use a strict buy preference (tie free). This is distribution-free *conditional on* the moment bound and a true calibrated mean. If only an estimate of v is available, the certificate applies to the working model, not the true game.
The criterion avoids Gaussian CDF/tail evaluation in screened cases. Cost depends on fixed declared units; if cost is random, replace k by an actual lower bound on its conditional expectation for rejection. The conservative 2*lambda used by Origin103 is a charged budget, not a lower bound on actual physical costs when terminal/cache cases reduce calls. This bound therefore screens a gate priced at 2*lambda, not necessarily the optimal actual-cost policy.
