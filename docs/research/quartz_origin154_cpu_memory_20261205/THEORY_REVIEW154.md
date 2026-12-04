# Independent mathematical review of Origin154

## Scope and conclusion

The reviewed snapshot is the supplied `THEORY154_AGENT.md`, `R01.md`–`R04.md`, `native_design154.md`, `theory_checks154.py`, `THEORY_CHECKS154.json`, `NOVELTY154_THEORY.json`, and `SOURCES154_AGENT.json`. The declared parent is `e32108111b7ae665b57efe041fb937d45e7a0d47`. Exact input SHA256 values are retained in `THEORY_REVIEW154_EVIDENCE.json`; this review concerns those bytes, not any subsequent root edits. I also read the relevant preserved N151-16, N151-19, and N151-17 payloads in the local `RESURRECTION153.json`. Its independently computed SHA256 is `693a91eb8609d0525a7dccfabcd955accca72915a7ff9de98a6bb6bb2c36d202`, agreeing with the supplied authority record.

**Derived conclusion:** P1's CPU accounting bounds, P3's common-prefix conclusion, P4's sign-routing regret inequality, and P5's alias-aware regret/floor/teacher-error bounds are correct under their stated assumptions. R01's priced-objective comparison and R02's additive victim-exchange identity are also correct. There is one displayed-probability correction in P2: its optional-quantum union bound needs an explicit initial/zero-quantum-return failure term when that failure is allowed to consume risk. Two P5 implementation boundaries deserve explicit wording: the tie-aware loss need not be convex, and its raw-logit class-argmax guarantee does not automatically cover a multiplicity-corrected typed-action decoder.

The root has acknowledged these three points and intends to correct P2 and state both P5 boundaries. This independent report preserves the finding against the original review snapshot; it does not claim to have validated later edited bytes. No native source, driver, model-gradient, runtime-coverage, true-Q-accuracy, or playing-strength result was tested. R05–R10 are outside this review.

## 1. P1: CPU quantum, initialization, and tail

Write the actual boundary cost as

\[
c_n=C_0+\sum_{k=1}^{n}d_k,
\qquad T=c_N+F_N.
\]

All boundary and monitoring overhead must belong to exactly one of these terms; their ownership is substantive. Under the guard that starts a quantum only if its preceding boundary cost is below \(B\), either \(N=0\), giving \(T\le C_0+F\), or the last start satisfies \(c_{N-1}<B\), giving

\[
T=c_{N-1}+d_N+F_N<B+D+F.
\]

Both cases imply the stated

\[
T\le\max(B,C_0)+D+F.
\]

If the measured elapsed time can under-read the true elapsed time by at most \(\eta\), a permitted start has true cost below \(B+\eta\). The same argument therefore yields \(T\le\max(B+\eta,C_0)+D+F\). This \(\eta\) must bound the error in the elapsed-time reading actually used by the guard; it is not automatically the error of either endpoint clock sample separately.

With valid deterministic bounds \(D,F\), the strict admission condition \(c_k+D+F\le B\), together with \(C_0+F\le B\), proves \(T\le B\). The feasibility condition is necessary because the controller cannot undo mandatory work. An observed maximum quantum is valid for a description of that run, not a supplied future bound.

The native-design inequality is consistent with this theorem. If \(c_p\) is the last continue poll and \(c_s\) the stop poll after a completed simulation, then \(c_p-c_0<B\) implies

\[
\max(0,c_s-c_0-B)\le c_s-c_p.
\]

This bounds threshold overshoot at the stopping poll by the observed last quantum. It does not include cleanup, serialization, client work, or a prior initialization overrun. The design correctly keeps these costs separate and calls for complete lifecycle accounting. Equal native thresholds are consequently not an equal-complete-CPU assertion.

**Independent finite check:** 972 exact rational cases included zero-duration quanta, a finite logical cap, positive tails, infeasible initialization, and bounded clock under-reading. All satisfied the stated bound. This confirms the encoded finite assertions, not a real clock's error bound.

## 2. P2: one probability formula needs correction

For a started quantum define \(E_k=\{d_k+F_{k+1}>R_k\}\), where the tail is the cost of stopping immediately after that quantum. If a run completes at least one quantum and none of its reservations fail, the final admission condition proves \(T\le B\). Predictable admission and a valid conditional bound give

\[
\mathbb E[I_k\mathbf1_{E_k}]
=\mathbb E\!\left[I_k\Pr(E_k\mid\mathcal F_k)\right]
\le\mathbb E[I_k\alpha_k].
\]

No independence between quanta is needed.

The original P2 text additionally allows initial/zero-quantum-return failure to have its own risk budget, but its displayed P2.2 starts with an optional-quantum sum only. That first inequality is false under this allowed branch. For example, let every optional admission be zero, let the budget be one time unit and the tail be zero, and let mandatory initialization cost two with probability \(1/10\) and zero otherwise. The optional failure sum is zero, while \(\Pr(T>B)=1/10\).

**Concrete correction:** define an event \(E_0\) that covers any budget violation when no quantum starts, impose \(\Pr(E_0)\le\alpha_0\), and require the total pathwise allocation

\[
\alpha_0+\sum_k I_k\alpha_k\le\delta.
\]

Then write

\[
\Pr(T>B)
\le\Pr(E_0)+\sum_k\mathbb E[I_k\mathbf1_{E_k}]
\le\alpha_0+\mathbb E\sum_k I_k\alpha_k
\le\delta.
\]

Alternatively retain the original displayed sum and require the zero-quantum case to be deterministically safe. The intended qualitative distinction among deterministic bounds, conditional probability bounds, and forecasts is correct. A marginal quantile alone supplies none of the required adaptive conditional coverage. The supplied checker does not test P2's stochastic coverage theorem and does not claim to do so.

## 3. P3: exact retrieval preserves the common logical prefix

Under identical initialized search state, ordered actions/payloads, random tape, PUCT configuration, and deterministic evaluation, one simulation is the same search-visible transition in both arms. Exact memory substitutes the same evaluator payload at the same demand point. Induction therefore gives \(X_n^F=X_n^L\) whenever both arms have completed \(n\) simulations. Excluding timing and memory metadata from \(X_n\), and preventing elapsed time from entering selection/backup, are necessary parts of this assertion.

A CPU stop returns \(X_{N_F(B)}\) and \(X_{N_L(B)}\). Different stopping indices do not entail equal final teachers or actions. The supplied `good`/`bad` example is a valid finite countermodel to the claimed implication from prefix equivalence plus cheaper retrieval to pathwise quality improvement. It is correctly presented as a logical countermodel rather than a native game experiment.

The cumulative-cost dominance statement is also correct under the simple boundary guard with a common logical cap. Its prefix costs must include initialization and all admission-related overhead. If \(C_L(n)\le C_F(n)\), every fresh-admissible \(n\)-th start is lazy-admissible. Therefore \(N_L\ge N_F\). An independent enumeration checked 10,580 dominated finite-prefix pairs with zero-cost quanta and potentially different initialization costs.

The restriction to the simple guard matters. A conservative reserve of three can reject a one-unit lazy quantum at budget two while a reserve of two admits a two-unit fresh quantum. Thus valid but different reserve policies can reverse completed-count ordering despite cumulative work-cost dominance. The original note already states this boundary correctly.

## 4. P4: paid routing regret is a one-decision comparison

Let \(d^*=\mathbf1\{m>0\}\) and \(d=\mathbf1\{\widehat m>0\}\). If their decisions agree, the routing regret is zero. If they differ and \(m\ne0\), the two estimates lie on opposite sides of the zero threshold, so \(|m-\widehat m|\ge|m|\). If \(m=0\), the loss is zero regardless of the tie convention. Hence

\[
0\le m(d^*-d)=|m|\mathbf1\{d^*\ne d\}
\le|m-\widehat m|.
\]

Charging every call its feature/inference cost gives

\[
\Pi=\mathbb E[dm-g]
\ge\mathbb E[\max(m,0)-g]-\mathbb E|m-\widehat m|.
\]

This is a valid deployment-distribution bound conditional on the actual prediction error. Training loss on old fixed-logical examples does not supply that target-distribution error. The documents explicitly preserve that limitation. The paid-bypass example also has the correct sign: \((1/10)10-2=-1\) microsecond per query.

The additive-cost estimand must remain explicit. A simple exact counterexample confirms the difference from the log-ratio estimand: equally weighted cost pairs \((C_F,C_L)=(2,1),(100,110)\) have mean additive saving \(-9/2\), while their mean log ratio is positive because the product of ratios is \(20/11>1\). A gate trained for one objective need not select the same arm as a gate trained for the other.

This comparison concerns the declared one-decision or amortized-cell cost estimand. It is not a dynamic optimality theorem for a sequence of memory-changing admissions. For an amortized per-query label, preserve its cell/query denominator and warmup/acquisition scope, as the note requires.

## 5. P5: alias floor, excess hinge, and teacher error

With \(v_i=\min_{\phi(a)=i}\widehat q_a\), \(v^*=\max_i v_i\), and \(q^*=\max_a\widehat q_a\), the floor has an exact minimax interpretation:

\[
\min_i\max_{a:\phi(a)=i}(q^*-\widehat q_a)
=q^*-\max_i v_i=\delta_{\rm alias}.
\]

It is an irreducible floor for choosing only a class and requiring the guarantee to hold for every typed decoder within that class. It is not an impossibility bound for a decoder or MCTS using additional typed-action information.

Let \(z^*=\max_{j:v_j=v^*}z_j\). A member of this best-class set attaining \(z^*\) makes the maximum defining \(h\) at least zero. Every raw-logit maximizing class \(i_\theta\) obeys \(z_{i_\theta}\ge z^*\); therefore every typed action in it satisfies

\[
q^*-\widehat q_a
\le q^*-v_{i_\theta}
=\delta_{\rm alias}+v^*-v_{i_\theta}
\le\delta_{\rm alias}+h.
\]

Tied maximizing logits and tied best classes are all covered. The construction \(z_i=v_i-v^*\) makes every term in \(h\) zero. Consequently the unconstrained-logit infimum of \(L=\delta_{\rm alias}+h\) is exactly the floor. It does not assert that a shared finite neural network can attain every sample's unconstrained optimum simultaneously.

For \(\|q-\widehat q\|_\infty\le\varepsilon\), the inequalities \(\max q\le q^*+\varepsilon\) and \(q_a\ge\widehat q_a-\varepsilon\) prove the stated \(\delta_{\rm alias}+h+2\varepsilon\) bound. The factor two is tight: one class with \(\widehat q=(0,0)\), \(q=(1/4,-1/4)\), and the second typed action selected has \(h=\delta_{\rm alias}=0\), \(\varepsilon=1/4\), and true regret \(1/2\). Finite-search Q with root-value imputation supplies a defined proxy but no such uniform error certificate.

### Two explicit implementation boundaries

**Best-class ties can make the loss nonconvex.** Take three singleton classes with \(v=(1,1,0)\). At \(z^A=(1,0,0)\) and \(z^B=(0,1,0)\), \(h=0\). At their midpoint \((1/2,1/2,0)\), \(h=1/2\). The pointwise regret theorem remains valid; an implementation should simply not infer convexity or a convex-optimization guarantee from the term “hinge.” With a unique best class the corresponding maximum-minus-one-linear-score form is convex in logits.

**Multiplicity-corrected typed greediness is a different decoder.** The preserved N151-17 payload explicitly gives \(p(a)\propto r(\phi(a))/m_{\phi(a)}\), where \(m_i\) is class multiplicity. For softmax scores \(r_i\propto\exp z_i\), its typed greedy action maximizes \(z_i-\log m_i\), not necessarily \(z_i\). For class 0 with two score-one actions, class 1 with one score-zero action, and raw logits \((1/2,0)\), the raw hinge is \(1/2\) and the floor is zero. Yet \(e^{1/2}/2<1\), so the multiplicity-corrected typed decoder selects the score-zero action and has regret one.

The existing class-only qualification is therefore substantive and correct. The root's intended resolution—report raw class proxy regret separately and evaluate native decisions through actual games—preserves the theorem's scope. If a guarantee for the multiplicity-corrected greedy decoder is desired, use its effective scores \(z_i-\log m_i\) throughout this same mathematical construction. Neither version is a general guarantee for an MCTS action selected using visits and search statistics.

## 6. R01, R02, P6, and bounded novelty

R01's identity \(\Delta J_\eta=\Delta U-\eta\Delta C\), its price crossover for positive cost increase, and its Pareto exclusion for \(\eta>0\) are correct. R02's exchange identity \(b_e-\sum_{v\in V}b_v-c(e,V)\) and the sufficient bounded-value condition follow directly under additive remaining benefits, a fixed future-demand distribution, actual capacity feasibility, and transition costs not already charged inside the benefits. These assumptions exclude unmodeled interactions and changes in future demand; the note states them.

P6's inverse-probability weighted family gradient is unbiased when the next family is sampled with predictable positive probability and its gradient sample has the intended conditional mean. The cost-adjusted allocation \(n_f\propto\sigma_f/\sqrt{c_f}\) follows from differentiating the fixed-cost continuous-relaxation Lagrangian. The note correctly separates this from independence claims, integer/setup constraints, and separate networks with different parameter spaces.

The relevant source-relative classifications are:

| Construction | Independently inspected canonical overlap | Correct scope |
|---|---|---|
| Paid full-pipeline gate | N151-16 payload `ce4b10843762731ba2c83647be0fcc7263ab1981ef39f12ade995710ff281fb1` already prices observation, bypass, and complete pipeline cost | Reused mechanism with a new fitted/shared-controller implementation |
| Cost-adjusted variance allocation | N151-19 payload `27c0b01e1e7b5f0dc796f45674815a1eef92058d54de4c556154424877eb0a7d` already states \(n_i\propto\alpha_i\sigma_i/\sqrt{c_i}\) | Reused theory, now attached to an actually shared parameter vector |
| R01 priced-utility difference | The same N151-16 payload already gives \(D_a=U_a-U_B-\lambda(C_a-C_B)\) | The algebra is inherited; the CPU threshold/overrun/client-cost application can be new |
| Alias-aware class-min hinge | N151-17 already handles alias probability transport, but this is distinct from the new class-min cost surrogate and explicit floor | A concrete bounded-corpus application; no global mathematical novelty follows |

The original theory note already labels paid gating and stratified allocation as reuse. R01's wording “newly applied” is defensible if the registry likewise records the new CPU accounting application rather than recategorizing the linear objective identity as new canonical theory. The negative keyword results in `NOVELTY154_THEORY.json` are bounded search evidence; they do not prove absence from every historical mechanism or global literature. No broad novelty audit was performed in this review.

## 7. Checker correspondence and evidence status

I executed the submitted checker functions through `runpy.run_path` with a non-main run name, so its `main()` did not overwrite the existing result or manifest. The source checker SHA256 at the reviewed snapshot is `4bb53624a8a86e5f35a737b85fa0aa3cc4b46a3734e8b88e42015f26326aebb7`. Its four returned result dictionaries exactly matched the saved `THEORY_CHECKS154.json`:

| Check | Reproduced scope |
|---|---:|
| Simple boundary CPU bound | 52,488 integer cases |
| Feasible deterministic strict reserve | 41,310 cases |
| Alias hinge/floor and all selected ties/members | 95,742 exact integer cases across 52 maps |
| Supplied uniform teacher-error perturbations | 10,000 seeded exact rational cases |
| Sign-routing regret | 1,681 integer cases |
| Paid-gate and CPU-stop-quality counterexamples | Reproduced |

The 52 maps are all surjections of four typed actions onto one, two, and three labeled classes, plus the four-class identity; this matches the code's stated range. The checker supplies finite assertions, not a general induction proof or native verification. Its saved limits correctly say so. P2's conditional probability theorem, P6's adaptive sampling assumptions, actual model gradients, and decoder integration are not tested by that checker.

The additional independent evidence comprises the 972 rational CPU cases, 10,580 prefix-dominance cases, an exact minimax alias-floor example, the tight \(2\varepsilon\) example, the nonconvex tie example, the multiplicity-decoder illustration, the opposite-sign cost-label example, and the missing initial-risk-term counterexample. All input hashes were unchanged during this execution. Only the new independent review and evidence artifacts were written; no existing input or remote artifact was edited.

**Final classification:** core mathematical claims are **derived and confirmed within the declared scope**; finite checker assertions are **reexecuted and matched**; P2 needs the explicit initial-risk term described above; the two decoder/optimization distinctions are **scope clarifications**. Native implementation, calibrated runtime probability, true action-value accuracy, complete-cost performance, and playing advantage remain **unresolved by this review**.
