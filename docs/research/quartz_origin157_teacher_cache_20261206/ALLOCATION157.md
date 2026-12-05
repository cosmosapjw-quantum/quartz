# Origin157 fixed-gradient allocation and frozen-head consumers

This implementation is a new native consumer of the exact **mean-subtracted** cost–variance objective. Origin151 already has cost-adjusted Neyman allocation; Origin153 already has gradient-norm prioritized replay with exact importance correction and a control-variate HT audit. The scoped delta here is the full fixed-current-gradient objective, its scalar-kappa solution, and use on source-bound Origin157 policy-head gradients. Broad importance sampling, replay, BAI and metareasoning are inherited ideas.

## Native contract

Build the dependency-free Rust source with `rustc -O --edition=2021 allocation157.rs -o allocation157`. Standard input is whitespace-separated: `n d epsilon`, followed by n rows of `w_i c_i g_i[0..d)`. Weights must be finite, nonnegative and sum to one within 1e-10; costs must be finite and positive; gradients must be finite. Epsilon belongs to [0,1]. The declared experiment uses epsilon=0.2.

For fixed gradients g_i and objective weights w_i, the estimator after drawing I with probability p_I is w_I g_I / p_I. Its conditional mean is mu=sum w_i g_i. The objective is

J(p) = (sum p_i c_i) [sum w_i^2 ||g_i||^2 / p_i - ||mu||^2].

With a_i=w_i^2||g_i||^2 and B=||mu||^2, the optimum satisfies

p_i*=sqrt[a_i/(kappa c_i+B)], sum p_i*=1.

The scalar equation is monotone. When B=0, p_i* is proportional to w_i||g_i||/sqrt(c_i). All-zero gradients give J=0 for every distribution; the implementation selects uniform. Zero component gradients can have p_i*=0, while the operational exploration mixture remains positive. A collinear floating-point boundary is reported explicitly.

To see global optimality, substitute a_i=(p_i*)^2(kappa c_i+B) into J. Cauchy–Schwarz yields

(sum pc)(sum (p*)^2 c/p) >= (sum p*c)^2,
sum (p*)^2/p >= 1.

Both terms have nonnegative coefficients, and both attain equality at p*. This proves the conditional finite optimum, independently of a neural-network convergence theorem. The operational output p=0.8 p*+0.2/n preserves unbiasedness when p itself appears in the importance denominator. It is explicitly **not labelled optimal**.

The Rust consumer scales costs and weighted gradients before norm/mean arithmetic. Centered variance is evaluated directly to avoid subtracting nearly equal moments. JSON includes scaled J and log J; physical J is null when its scale is not representable by a finite nonzero double. Common scales of 1e200 and 1e-200 are supported. Extremely disparate costs (ratio above 1e200), active weighted norms below 1e-150 after scaling, and underflowed nonzero weighted coordinates return an explicit numerical-range error. No NaN/Infinity JSON is emitted. The implementation is a scaled-f64 numerical solution, not an outward-rounded proof object.

## Existing gradients become a small native input

For an affine policy head, each current per-root gradient is g_i=vec(e_i h_i^T), where e_i is the actual masked softmax residual, including target mass, and h_i is the augmented frozen feature. Therefore

<g_i,g_j> = <e_i,e_j><h_i,h_j>.

The shadow driver computes K=(E E^T) elementwise-multiplied by (H H^T), takes a PSD eigen square root, and sends its n-dimensional rows to Rust. This preserves each gradient norm and the weighted mean norm in exact arithmetic. It avoids serializing actions times hidden dimension for every example, especially chess. The driver records the minimum eigenvalue, clipping allowance and actual reconstruction residual, as well as every native input and JSON output.

## Separate finite-step teacher shadow

`shadow157.run(research157)` requires all 23 lane files with 18 completed primary fits each. It then uses the seed1575101 **initial** model, evaluates its hidden/ReLU representation in float64, freezes the augmented hidden features and runs 48 policy-head-only full-batch steps for F and M. Primary full-network training and its raw stored targets remain unchanged. Shadow targets are explicitly normalized in float64; its softmax is restricted to the exact legal set.

For N training roots, matching normalized target masses and frozen H,

L=||H||_op^2/(2N), rho=max(1,|1-eta L|),
beta=||(P_M-P_F)^T H/N||_F,
D_(t+1)<=rho D_t+eta beta.

The implemented eta is 0.08 and ridge is zero. A maximum observed target-mass factor enters L, and a separate bound for residual binary64 mass mismatch is logged rather than hidden. All 48 distances and bounds are recorded. The output test checks ||Delta z||_infinity <= ||h|| D and the direct-policy argmax margin >2||h||D. These are finite floating checks of a conditional theorem, not MCTS strength guarantees or outward arithmetic certificates.

## Additional sampled-head training

For each lane, two more normalized M-target heads start from the same initial weights. Both take 48 steps with minibatch4 and shared pseudorandom uniforms. The baseline samples uniformly. The candidate recomputes its current gradients, forms the Gram square root, invokes the native allocator, samples from the mixed probabilities and applies exact 1/(N p_i) importance correction. Final48 is fixed; heldout data never selects a probability, step or checkpoint. Stored calibration/test reference targets evaluate the final heads only.

Allocation costs come from the actual M-teacher warmups and final query CPU recorded in the teacher file. Those are a **teacher-acquisition cost proxy** for allocation, already paid when the dataset was generated. They are never charged again as real replay work and do not establish variance optimality per measured replay CPU. The report separately retains original teacher generation cost, selected acquisition-cost proxy, actual process and waited-child CPU, score/factorization cost, native invocation and complete head-update cost. A slower result is retained. Source identities, actual probabilities, all step updates, final heads and fixed feature snapshots are archived.

## Separately invoked C10 coreset reserve

After the main shadow has materialized its source-bound archives, `shadow157.py coreset` or `shadow157.run_coreset(api)` executes a separately named `N157-C10-gradient-matching-drift-reserve` on all23 lanes. It does not change the four-arm main-shadow counts. Each additional M-target head takes48 steps with at most4 nonzero convex sample weights selected by greedy matching of the current full mean gradient. The method is a simplex-constrained greedy prototype; no exact subset optimum is claimed. Its full current gradients, Gram formation and selection are computed and charged.

Let g(theta) be the full normalized M-target gradient and g_hat(theta) the selected weighted gradient. At the current coreset head, record epsilon_t=||g_hat(theta_t)-g(theta_t)||. With a common initial head and the same frozen features, the full-M and coreset trajectories satisfy D_(t+1)<=rho D_t+eta epsilon_t in exact arithmetic under the same curvature condition. The consumer records all48 finite checks, cumulative drift envelopes, direct-policy output/argmax margins, selected supports/weights, heldout CE and actual costs. It reruns the full-M reference and checks it against the main shadow's saved final head. Results are written to `RUN/coreset157/CORESET157.json` and per-lane archives. Final48 is fixed before heldout evaluation. Selection overhead may outweigh arithmetic savings; measured outcomes remain separate from the original performance target.

## Executed native checks

The scratch host has no rustc; compilation and execution use the authorized workstation toolchain. Before the binary existed, the behavioral oracle failed specifically on the missing native executable. After implementation, the workstation compiled the source and the independent Python oracle passed 16 random problems against 71,440 simplex allocations, 7 invalid-input cases, B=0, all-zero, collinear, single-active, one-row and common extreme-scale cases. A discriminating mean-subtraction witness has p*=(0.4169605302,0.5830394698), J*=6.0309492632; the inherited norm/sqrt(cost) allocation (0.6,0.4) gives J=7.0.

Actual receipts are in `RUN/shadow157/ALLOCATION_TESTS157.json`; build identities are in `SAMPLER_BUILD157.json`. `shadow157.py self-test PATH_TO_BINARY` is a separately labelled synthetic interface test. Real 23-lane completion is established only by `RUN/shadow157/SHADOW157.json` with source-bound per-lane reports. Creating these source files does not imply that the real training inputs already exist or the real shadow campaign ran.

Primary methodological source: Chen et al., HeteRSGD, AISTATS2023, https://proceedings.mlr.press/v206/chen23i/chen23i.pdf . The source's stronger optimization convergence conditions are not imported into the Quartz full-network experiment.
