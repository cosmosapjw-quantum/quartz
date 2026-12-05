# Origin155 C07/C08 diagnostic extensions

These additions operate on the frozen implementation and its actual future receipts. They do not modify R01–R10, gate weights, routing thresholds, P correction parameters, or the experiment population. Their novelty is the scoped diagnostic application in this cycle; the underlying Euclidean decomposition and Lipschitz inequalities are classical.

## C07: which protected directions can still lower the hinge?

Let the current P post-base-SGD proposal be the point of comparison. Write its policy-head base gradient as \(g_B\), and a selected autograd gradient of the action-gap hinge as \(g_H\). Set

\[
a=\|g_B\|^2>0,\quad b=\|g_H\|^2,\quad c=g_B\cdot g_H,
\quad\beta=\max(0,\gamma-c/a),\quad d=-g_H-\beta g_B.
\]

Then \(g_B\cdot d=-c-\beta a\le-\gamma a\). If \(c\ge\gamma a\), beta is zero and the inequality follows directly; otherwise beta substitutes to give equality. A selected smooth hinge branch decreases precisely when

\[
g_H\cdot d=-b-\beta c<0\iff b+\beta c>0.
\]

For \(c<0\), beta is strictly positive and this condition becomes

\[
\underbrace{b-c^2/a}_{\|g_H-(c/a)g_B\|^2}>\gamma|c|.
\]

Thus the hinge gradient's component orthogonal to the base gradient must pay for the imposed base descent. Parallel opposing gradients have zero orthogonal energy and cannot satisfy strict simultaneous descent through this direction. This is an algebraic diagnosis of a fixed rule, not a new global convergence statement.

At a tie, the selected subgradient condition is insufficient. An exact three-class counterexample uses

\[
z=(-1,-1,0),\quad q=(1,1,0),\quad J=\{2\},\quad
g_H=(1,0,-1),\quad g_B=(0,-1/4,1/4),\quad\gamma=1/20.
\]

The upper max has three tied branches and a first-max derivative selects class0. The normalized nonnegative CE target \(p=\operatorname{softmax}(z)-g_B\) is valid. Here beta=41/20 and

\[
d=(-1,41/80,39/80),\quad g_H\cdot d=-119/80<0,
\quad h'_+(z;d)=\max_i d_i-d_2=1/40>0.
\]

The base derivative is \(-1/160=-\gamma a\), so protected base descent and selected hinge descent coexist with actual hinge increase. This is why the frozen P algorithm's independent two-envelope derivative and serialized loss checks remain decisive. The diagnostic reads the real ledger's norms, cross term, beta, true affine derivatives and accepted/rejected reason. It does not substitute its geometry for `line_guard` or update P.

The original 154 projection/finite guard and 155 R06/R07 affine guard are reused components. The C07 addition is the orthogonal-energy conflict decomposition applied to real acceptance ledgers, with an explicit nonsmooth counterexample.

## C08: how different paired predecision states can change a frozen gate

For the fixed gate \(f(x)=\sum_i v_i\tanh(w_i\cdot x+b_i)+b\), write delta=y−x. Tanh is 1-Lipschitz with range[-1,1], giving

\[
|f(y)-f(x)|
\le\sum_i|v_i|\min(2,|w_i\cdot\delta|)
\le\sum_i|v_i|\sum_j|w_{ij}\delta_j|
\le L_\infty\|\delta\|_\infty.
\]

The first bound uses cancellation in each actual paired hidden preactivation and saturation. The middle bound attributes potential change to observed coordinates. The last is the already derived C05 global input-radius bound. A strict absolute score margin exceeding any valid bound preserves the raw positive-score decision in exact arithmetic. Blind C zeros indices4–11 before all predictions and bounds; deterministic revival is an independent override.

Two acquisition sessions share logical instructions, requested root/state keys and query ordinal. They need not share hardware/cache state, CPU stopping trajectory, resident store composition under CPU stopping, or previous measured CPU/payoff traces. Accordingly, a frozen gate applied offline to these two observed vectors yields a sensitivity diagnostic; it is not an identified same-state counterfactual admission effect. Both vectors are predecision, but they need not be physically identical. Terminal controls have no admission decision or feature vector and remain counted separately.

The C08 addition applies the fixed-gate theorem to the actual paired acquisition data, adding coordinate and signed-hidden bounds and preserving all pair identities. It does not refit a model or choose a new threshold after seeing flips.

## Historical component mapping and provenance

The analyzer requires the actual 1051-context `RESURRECTION155.json` and the retained `RESURRECTION153.json` payload pool. It uses explicit inherited route IDs for 1011 contexts and a context-scoped mechanism map for the final20 candidates of153 and final20 of154. Candidate IDs may repeat across namespaces; wrapper context IDs remain distinct.

The pool contains numeric literals, structured candidate descriptions, literal source text and exact AST source segments. Each retained payload is hash-verified using its actual canonicalization. AST source-segment identities hash the canonical JSON string of the source segment, not the descriptive wrapper. A numeric prior literal is not promoted to an algorithm, and an unresolved reference stays explicitly unresolved. Full executable original algorithms are not claimed available solely from registry descriptions.

Every context gets a concrete typed component mutation proposal, its original failure/status fields, the hashed original registry pointer and a selected-consumer or reserve disposition. The causal header, exact identity, paid controls, ordinal revival and guarded P are selected155 components; unrelated proof, entropy, symmetry transport, new model, sparse index or adaptive retention ideas remain reserves. This is a component resurrection catalog, not 1051 reruns or 1051 independent observations.

## Execution contract

`mutation155.py prepare` builds only the historical catalog and leaves empirical arrays null with explicit pending status. `analyze` requires all3680 completed pair receipts, frozen G/C fit/artifact identities and all46 completed P ledgers with48 attempts each. It verifies pair/ledger hashes and key contracts, then computes diagnostics without importing or invoking research/fit/search code. Original gradient archive references are retained; this analyzer does not reread the large tensor archives or claim a new archive verification.

The only output files are `MUTATION_CLOSE155.json` and `MUTATION_CLOSE155.md`. No model, source experiment, mathharness weight, old failure receipt, or experimental count is changed. The finite math checks use exact rational enumeration for the direction identities, an exact tied-hinge counterexample, deterministic numerical gate perturbations, and synthetic provenance/terminal/rejection fixtures. Synthetic fixtures are not campaign evidence.
