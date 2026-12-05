# Origin155 C09/C10: two diagnostic reserve propositions

Status: **derived; finite mathematical checks completed; proposed diagnostic/reserve only**. These propositions do not change the frozen R01–R10 theory, C03 design, primary scoring, eligibility rules, models, experiment population or prospective credit map. They add no performance credit. Their novelty is limited to the stated application against the inspected Quartz corpus; linear box optimization, alias equivalence and amortization are inherited mathematics.

## N155-C09 — sharp censored-contrast bounds after witnessed outcome identification

### Definition and assumptions

Let a fixed descriptive contrast be \(T=\sum_r\alpha_r y_r\), with coefficients fixed by its declared comparison and family weights. A terminal native game has observed \(y_r\in\{-1,0,1\}\); an unresolved completion has interval \([l_r,u_r]=[-1,1]\). An error remains an unresolved/error record, not an imputed draw. This is a bound on a fixed finite panel, not a population confidence interval or a claim of independent observations.

Only a **witnessed identity of the outcome variable** permits \(y_r=s_r v_{k(r)}\), where \(s_r\in\{-1,1\}\) accounts for score perspective. An example is two references to the same semantic raw trial, with matching source identity and opposite candidate perspectives. A proven complete trajectory coupling is another possible witness. Equal model bytes, a shared engine codebase, an equal root board, an equal logical seed, or two censored prefixes do not alone establish this relation for separately CPU-stopped games. Existing155 byte-identical model controls remain excluded from strength credit under the frozen rule; they are not assigned a realized game score of zero by this proposition.

For each certified class, transform its member intervals into the common perspective and intersect them:

\[
L_k=\max_{r:k(r)=k}\min(s_rl_r,s_ru_r),\qquad
U_k=\min_{r:k(r)=k}\max(s_rl_r,s_ru_r),\qquad
c_k=\sum_{r:k(r)=k}\alpha_rs_r.
\]

An empty intersection is a contradictory identity/observation and must be rejected. Without an equality witness, the corresponding variable keeps its own class.

### Proposition and derivation

On the declared box with only those witnessed equality constraints,

\[
\boxed{T_{\min}=\sum_k\big[(c_k)_+L_k-(-c_k)_+U_k\big]},\qquad
\boxed{T_{\max}=\sum_k\big[(c_k)_+U_k-(-c_k)_+L_k\big]}.
\]

Substitution gives \(T=\sum_k c_kv_k\). Each independent box coordinate minimizes its term at \(L_k\) when \(c_k\ge0\), and at \(U_k\) otherwise; maximization reverses the endpoints. Those endpoint choices are feasible in the declared information set, so the bounds are sharp **relative to that information set**. Further game-dynamic constraints could narrow it; they are not presumed. The width is

\[
T_{\max}-T_{\min}=\sum_k|c_k|(U_k-L_k).
\]

Thus any class with \(c_k=0\) contributes no completion uncertainty. With common class intervals, the triangle inequality \(|\sum\alpha_rs_r|\le\sum|\alpha_r|\) shows that witnessing an equality cannot widen the bound. Intersecting member intervals can only tighten it further.

For example, the descriptive difference \((y_A-y_F)-(y_B-y_F)=y_A-y_B\) cancels an unresolved shared F outcome **only if the two F references denote the same variable**. If \(y_A=1,y_B=0\), its bound is exactly[1,1]; treating the F references as unrelated gives[-1,3]. This cancellation adds no trial or independent information. It is not an assumption that an F player produces one common score in different games.

Computational form: validate witness and orientation → intersect intervals by semantic outcome ID → sum signed coefficients → apply the two endpoint formulas. Time is linear in the number of references once witnessed classes are supplied. The frozen155 primary W/L/U completion bounds remain unchanged. A future secondary report may apply this formula where an actual shared-trial or complete-coupling witness exists; otherwise it reduces to the ordinary uncoupled interval calculation.

**Reuse and delta.** Existing records already preserve censoring, exact aliases, interval meets and semantic evidence deduplication. In particular N151-20's retained historical material references exact proof-memory aliases and partial interval meets, while NUMERICS155 already fixes completion intervals and alias eligibility. The new scoped move is the signed coefficient quotient for a *censored linear comparison*, with exact cancellation and sharpness conditions. No newly discovered world-level theorem is claimed.

## N155-C10 — workload payback with incompletely measured gate setup

### Define the unit before calculating a horizon

Let j index complete deployment units with the same root/context/resource and startup/warmup/close protocol as the relevant cost cells. Write their full F and G CPU costs as \(F_j,G_j>0\), in one unit such as CPU seconds, and \(d_j=F_j-G_j\). A unit can contain two or eight queries; changing the number of queries or keeping a process/store alive changes the unit and its cost model. Do not extrapolate a per-query setup saving by silently changing that protocol.

For fixed unit counts \(n_j\), total realized saving before one-time gate setup is \(S_n=\sum_j n_jd_j\). For an explicitly stipulated stationary future workload with N units and mixture p, its expected counterpart is \(N\delta(p)\), where \(\delta(p)=\sum_jp_jd_j\). Finite measured cell costs can supply a plug-in scenario, not a bound on future timing. The existing equal-family target mixture and credit map are not changed to maximize this scenario.

If the full incremental setup cost K is known, net gain is exactly

\[
B_n=S_n-K,\qquad B_N(p)=N\delta(p)-K.
\]

With \(\delta(p)>0\), the first strictly profitable integer horizon is \(\lfloor K/\delta(p)\rfloor+1\). With K>0 and \(\delta(p)\le0\), no positive horizon amortizes setup in that model. For fixed N, the profitable workload region is the open halfspace

\[
\{p\in\Delta:\;p\cdot d>K/N\}.
\]

For a declared ambiguity hull \(P=\operatorname{conv}\{p^{(1)},\ldots,p^{(m)}\}\), robust gain is \(N\min_kp^{(k)}\cdot d-K\), by linearity. This reuses154's finite-mixture reasoning and does not claim that two observed timing windows cover future environments.

### What the actual155 setup meters establish

The measured setup interval for a single chosen gate is

\[
K_{\rm obs}=
C_{\rm acquisition\ coordinator}
+\sum_{\rm pairs,arms}C_{\rm native\ child}
+C_{\rm selected\ gate\ fit}.
\]

`ACQUISITIONS155.coordinator_cpu_ns` already includes pair-client CPU. Consequently, adding both that coordinator value and every pair's `allin_cpu_ns` double-counts client work. Sum the native children's `native_process.cpu_ns` instead. For the joint G/C artifact bundle, add both gate-fit CPU intervals and count shared acquisition once. The cost of the whole research campaign is a separate quantity; P/student fits are not silently included in the prerequisite cost of producing G alone, nor erased from total study expenditure.

The coordinator interval excludes driver imports and specification work before its timer. Gate-fit intervals also omit some surrounding preparation/receipt work. Current phase wrappers record wall time only, so absent startup CPU cannot be recovered from those wrappers or replaced by wall seconds. For disjoint measured CPU intervals, the available relation is therefore \(K_{\rm actual}=K_{\rm obs}+K_{\rm missing}\), with \(K_{\rm missing}\ge0\) and no supplied finite upper bound.

It follows that

\[
\boxed{B_n\le S_n-K_{\rm obs}},\qquad
\boxed{B_N(p)\le N\delta(p)-K_{\rm obs}}.
\]

This is an **upper bound on benefit**, not a positive-payback certificate. If \(S_n\le K_{\rm obs}\), the stipulated units cannot repay even the observed setup, hence cannot repay full setup. If \(S_n>K_{\rm obs}\), full repayment remains unresolved. For known \(\delta>0\), \(\lfloor K_{\rm obs}/\delta\rfloor+1\) is only a lower bound on the actual required horizon. With unbounded omitted setup, no finite guaranteed upper horizon follows. If d itself is merely an empirical forecast, even that horizon statement remains conditional on the forecast model.

### Why a positive macro log score cannot establish payback

The frozen primary score \(Q=-\sum_jw_j\log_2(G_j/F_j)\) is dimensionless. Additive saving \(\delta(p)=\sum_jp_j(F_j-G_j)\) has CPU units and a different aggregation. Neither one determines the other's sign. For example, with equal weights, \(F=(1,100)\), \(G=(1/2,110)\),

\[
Q=-\tfrac12\log_2(0.55)>0,
\qquad\delta=\tfrac12[(1-1/2)+(100-110)]=-4.75<0.
\]

Even equal baseline costs do not repair the implication: F=(1,1), G=(1/10,5) has Q=1/2>0 but delta=−31/20. Thus a favorable geometric macro score alone cannot amortize positive acquisition/training cost. Actual additive costs and an explicitly stated deployment mixture are required.

**Reuse and delta.** N154-C04 already treats startup batching with waiting/retention price; N154-C08 treats a finite environment hull;155 R03 separates observation perturbation, and R04 treats cold-payload investment. The new scoped application combines *whole gate acquisition/training* with heterogeneous complete deployment units, distinguishes the primary geometric score from additive payback, and derives the one-sided benefit/horizon consequences of the actual missing setup CPU. It is a diagnostic reserve, not a post-outcome replacement of primary metrics.

## Bounded novelty check and validation

The companion JSON records actual local source hashes, search expressions, matching-context counts, closest overlaps and finite-check results. The search covers the 1011 retained contexts and all791 retained payloads, the final20 Origin153 identities/descriptions from their retained execution registry, the final20 Origin154 records from the verified155 survey, and the current155 R01–R10/C01–C08 content. It does not claim to have reread the exact bytes of every1051 wrapper in the remote155 aggregate during this local subtask. The earlier `PREPARE_CHECK155.json` authenticates that aggregate and its population.

Zero narrow-pattern matches are bounded search evidence, not a proof of novelty. Finite checks exhaust endpoint optimization and width contraction on a small rational alias/interval domain, verify the shared-censored-baseline example, and enumerate the setup lower-bound/horizon inequalities. They are mathematical examples, not additional155 scientific runs. No actual C09/C10 outcome or performance value is populated before the corresponding completed data exist.
