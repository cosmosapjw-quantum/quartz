# N158-C07 — Exact equal-feature/mask row coalescing

Date: 2026-12-06, Asia/Seoul. Derived; finite implementation checked on100 heads.
Reserve fixed-head objective consumer, not a quotient of game dynamics.

Partition rows into groups G whose immutable augmented feature h and legal
mask M are identical. Let positive objective weights sum to one. Set
`W_G=sum_(i in G)w_i` and
`ybar_G=(sum_(i in G)w_i*y_i)/W_G`.

For every fixed-head parameter Theta,

`sum_(i in G)w_i*CE(y_i,softmax_M(Theta*h))`
`=W_G*CE(ybar_G,softmax_M(Theta*h))`.

This is exact target linearity, including nonunit target masses. Differentiating
the same identity preserves the population gradient. Zero-weight groups can be
omitted from the objective while retaining their provenance. A compressed
consumer must use W_G as its objective weight: sampling groups uniformly and
pretending their weights are equal generally changes the objective.

The prototype groups6 rows into3 feature/mask classes and compares loss and
gradient across100 heads. Maximum residuals are4.4409e-16 and3.3767e-16 in
binary64. An explicit mask-omission counterexample gives loss error0.063464,
so equal feature bytes alone do not justify merging rows. Floating grouped
reductions can reassociate; exact-real equality is not a byte-identity claim.

Different source game histories may still produce equal fixed features and
masks. The statement preserves only the declared training objective, not their
future legal states, references, resource laws or root decisions. Keep a group
membership/multiplicity map and all original rows. Actual savings require real
duplicates and paid grouping/storage accounting; none is assumed in the fresh
panel. This is different from an approximate coreset or learned target mixture.

Direct157 parents: N157-C05, N157-R05. The mutation recovers the useful
compression direction while replacing approximate row selection by a narrowly
proved exact objective quotient.
