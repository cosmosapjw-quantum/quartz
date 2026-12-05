# MCTS foundations and the exact-reuse boundary

Primary sources retrieved on2026-12-05:

1. Kocsis & Szepesvari, *Bandit based Monte-Carlo Planning*, ECML2006, https://aima.cs.berkeley.edu/~russell/classes/cs294/s11/readings/Kocsis%2BSzepesvari:2006.pdf. UCT is analyzed for finite-horizon or discounted planning with a generative model. The search must balance current estimates with continued exploration. This supports distinguishing sample counts and cached deterministic evaluator outputs; it does not establish that Quartz neural PUCT has the paper's sampling guarantees.
2. Coquelin & Munos, *Bandit Algorithms for Tree Search*, INRIA RR6141, version2,2007, https://chercheurs.lille.inria.fr/munos/papers/files/RR-6141.pdf. Their finite-tree model uses independent bounded leaf observations; smooth-tree cuts require actual smoothness assumptions. Their adverse UCT examples rule out treating optimism alone as a uniform finite-cost performance guarantee. Quartz does not supply a game-independent smoothness certificate, so retired nodes remain recoverable and inherited N/W/M2 are not passed off as new observations.
3. Dam et al., *Convex Regularization in Monte-Carlo Tree Search*, ICML2021, https://proceedings.mlr.press/v139/dam21a/dam21a.pdf. Convex-dual backup operators connect entropy regularization and tree-search objectives. Reported rates concern their regularized objective and specified algorithm; they are not copied to unchanged Quartz PUCT. Relative entropy/Tsallis alternatives remain distinct algorithms with their own bias, cost and validation obligations.

## Direct derivation: finite-state free-energy backup and cache perturbation

Let legal action values v_a share one payoff unit and τ>0 have the same unit. Define B_τ(v)=τ log sum_a exp(v_a/τ). The Gibbs variational form is

B_τ(v)=max_(p∈simplex)[p·v+τ H(p)], H(p)=−sum p_a log p_a.

Proof: q_a=exp(v_a/τ)/Z is positive, and the objective equals τ log Z−τ KL(p||q), maximized at p=q. Thus max v≤B_τ(v)≤max v+τ log A. τ→0+ yields max v for finite A. This is an established mathematical identity, derived here as a reserve computational bridge.

If ||v−w||∞≤δ, then each exponential ratio lies in[exp(−δ/τ),exp(δ/τ)], whence |B_τ(v)−B_τ(w)|≤δ. Under identical reward/transition and discount0≤γ<1, this gives a γ-contraction for the corresponding regularized Bellman map in sup norm; it does not change the unregularized target bias. In a finite-depth undiscounted tree, accumulated local approximation errors can instead scale with depth. No contraction atγ=1 is asserted.

Quartz application: exact deterministic evaluator-payload reuse has δ=0 only under complete state/history/rule/action/model/numerical identity. A controller may choose a different computation without changing evaluator identity, but changed stopping or routing can change the search value. A retrieved old estimate is not an independent new sample. All live root statistics start fresh and actual reuse only avoids recomputation. If approximate memory merging is later added, δ must be bounded or measured under an explicit contract before propagating this bound.

The physical interpretation is a finite-state free-energy variational analogy. τ is an algorithmic payoff-scale parameter, not a measured thermodynamic temperature; no k_B T, physical energy conservation or brain thermodynamics claim is made. Production156 retains the existing PUCT backup and tests memory/control/fit mutations separately.
