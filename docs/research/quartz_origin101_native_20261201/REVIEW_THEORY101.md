# Independent R06 review of Origin101

## Claim and primary verdict

**Normalized target.** At a fixed admissible paid root, (i) projection by beta=Mv and rho=v^T S_gate v preserves the frozen real-arithmetic scalar score, (ii) fixed monotone actionwise clamps preserve nesting of the bounded-return delta intervals and therefore the fixed-state purchase guard, (iii) H50 has the D100 purchase path when the forced computation is independent of the readout delta, and (iv) a full rounded mean lexicographic upper key can prune nonwinning candidates. Any claim of *implemented Python/native decision equivalence* additionally concerns the actual Python-computed scores, features and rounding.

**Primary verdict: correct only after a stated restriction.** The independently reconstructed real-arithmetic propositions A1, A2, B1, B2, C1 and C2 are sound on their stated admissible domains. Two precise bindings need a local correction before the packet is read as certifying Python-reference behavior: the floating-point enclosure must target the implemented Python score, and the covariance interpretation of the stored nearly symmetric matrices must use their symmetric parts. These corrections do not require new research or invalidate the derived constructions. Universal native parity, forced-batch equivalence in the future implementation, and fresh payoff gain remain explicitly unproved implementation/experimental obligations.

No source, model, claim, theory or constructor file was edited by this reviewer. No native evaluator call, new game, commit, push or recursive review was performed.

## Exact audit target and independence

- Original base commit: 409efc35a4dbc7f94d221257ab9b6cf9c580d779.
- Branch: research/quartz-origin101-native-20261201.
- Initial read HEAD: 24cc4c31800bcc8bc9da9c809e5d9991d9459918. Check-completion HEAD: a8ed29e6d7f36627d9f346c0cc2c17d48597afb8. The parent published stages concurrently; the following file digests, rather than the moving branch label, identify the audited objects.
- THEORY101.md SHA256: 65b35d86beefd5ed5e0f460066ad57f68a5cbc73f9b0f291a16220ace95c919b.
- CLAIMS101.md: dbc07a1eed5eeaab110336372df1f24ff8c7e00ec5b69b2d03ac4aca7604049d.
- PORTFOLIO101.md: 47c2c15b6983faf68342264b6d8e696150ce556eaa6cc7b785153882868a04f3.
- NATIVE_DESIGN101.md: e643621cfd8fb135e47819f43290806126244517ddd310aad1939c370ae14550.
- Frozen neural100.py: 2fddaec3786caf86169387c899bd0ed0c1b1381864dc2010887d36e480ee3d22.
- Frozen NN_MODELS100.json: c78299e4b9fcfe441abd44d8824b60459cd9358695c3336409dbc518347fb4af.
- Existing src/mcts/four_axis.rs: afa1cc2ce54f72781b6284c061d5fbdd5582d16cac171b66226ea9d58c736c0c.
- options95.py normalization source: 40f41dcc0d966b943121461c9993efc9422e7d9cfed8f572c952175fe9845b40.

This is a separate subagent derivation and independently authored computation, not a rerun/import of theory_checks101.py or neural100.select. THEORY101 was absent on the first read. The interval, robust-support and lazy-key arguments were reconstructed from the definitions before reading the completed theory packet once. The reviewer subsequently inspected its actual statements and the frozen scorer source. Shared task context, models and numerical runtime remain common inputs; an agent boundary is not a proof of mathematical independence.

Read skill context: PhysMath Research Loop 1.3.0 SKILL, THEORY_LOOP R6 and POLICY_INTEGRATION; Mathbox proof-audit and its applicable general/computation obligations. One bounded pass only.

## Dependency graph and obligation matrix

| Object | Load-bearing dependencies | Disposition |
|---|---|---|
| A1 scalar projection | finite typed dimensions; fixed feature contrasts, M, P, S_gate, v; distributivity/associativity over the reals | passed; derived, plus 500 exact rational checks |
| A1 covariance interpretation | symmetric PSD working covariance and the stated Kronecker factorization | conditional wording correction F02; exact stored symmetric-part positivity checked |
| A2 PAID_PRIOR omission | actual CORE feature map; valid model/state domain; no consumed auxiliary output | passed from frozen source; malformed-input exception equivalence is not asserted |
| B1 interval nesting | n>=0, abs(w)<=n, k>0, delta>=0, fixed k and fixed actionwise clamps | passed; direct derivation and finite exact checks |
| B1 skip-set nesting | same root/pool/incumbent/rival and threshold; no delta-dependent clamp or candidate reconstruction | passed for fixed-state comparison |
| B2 H50 purchase | B1 plus explicit pooled skip returns the incumbent | passed; no global half-readout certificate follows |
| B2 physical-call equality | identical old tree/evaluator/cache/RNG state, arm order, batch sizes and updates independent of readout delta | conditional on implementation receipts; no whole-game or CPU equality |
| C1 LCB ellipsoid | C=rho sym(P)>=0 and image-form ellipsoid with common fixed baseline | passed; singular limits included |
| C2 lazy screening | nonnegative penalty, finite scores, same numerical mean, monotone Python rounding and complete fixed lexkey | passed for same arithmetic; 4,000 finite cases |
| Python/native reference certificate | certified enclosure of the Python-computed score, outward endpoints, identical tie order and safe pool | conditional; F01 binds the exact missing target |
| Pure minimax surrogate regret | common compact ellipsoid, finite action set, sup/max interchange | passed algebraically; author's historical counts not independently recounted |
| Historical/fresh payoff inference | actual identified family evidence and prospective outcomes | not addressed by this math pass; no new sample or win credit |

The graph has no circular load-bearing proof: the finite experiments check consequences of independently written identities, while the universal real conclusions follow from the algebra below. The literature cited in THEORY101 is contextual rather than a required external theorem for these elementary derivations. Literature novelty and the constructor's historical outcome counts were not independently audited in this bounded mathematical task.

## Findings: object, evidence, consequence and smallest correction

### F01 — Bind the certificate to the implemented reference score

**Object.** THEORY101, “Conditional floating-point decision certificate,” defines an enclosure of a “reference real score” and then calls the resulting winner a “reference winner.” The global contract names neural100.py and Python round as the behavioral reference.

**Evidence.** An enclosure of the exact-real formula alone need not enclose the score produced by NumPy/libm/Python evaluation. The independently retained binary-float example has base score zero, approximate candidate score 5e-13 and reference candidate score 5.000000000000001e-13. Their difference is 1.0097419586828951e-28, yet Python round(...,12) gives 0 and 1e-12 respectively; the base preference changes the winner. This is a synthetic numerical counterexample to inference from small error alone, not an observed game-root failure. Separately, a bounded synthetic d and M produce (d@M)@v=0.3147045157713885 and d@(M@v)=0.31470451577138847: the compiled mean is not automatically an upper bound on the reference mean.

**Consequence.** The real-score certificate is valid for its real target, but the step to the actual Python-reference winner is missing unless reference-evaluation error is included. A fixed empirical tolerance does not supply this missing implication.

**Smallest correction.** Define s_a^Py to be the score actually produced by the frozen Python program. Require L_a<=s_a^Py<=U_a, with certified outward endpoints, and compare (round(L_a,12),isbase,-a) against every competing (round(U_a,12),isbase,-a). If bounds are obtained through an exact-real score s_a^R, explicitly include both abs(s_hat-s_a^R) and abs(s_a^Py-s_a^R), along with feature/parameter/evaluation errors and endpoint rounding. The mathematical Lipschitz/square-root inequalities already written are correct components of this bound; they do not by themselves include all floating arithmetic. Keep the current empirical-guard status if these errors are not bounded.

**Classification.** FIX_SOON, representation with direct claim impact. It blocks a universal implemented-parity claim, not C05 implementation or a bounded empirical parity campaign. No new review cycle is required for this forced local wording repair.

### F02 — Type the stored covariance using symmetric parts

**Object.** A1's covariance phrase S_gate tensor P, when P and S are read literally as the stored binary matrices.

**Evidence.** The frozen P matrices have maximum abs(P-P^T)=4.0939474033052647e-16; S has maximum asymmetry 8.673617379884035e-19. A covariance matrix is symmetric. The exact real quadratic identities d^T P d=d^T sym(P)d and v^T S_gate v=v^T sym(S_gate)v eliminate the antisymmetric parts. Independently computed exact rational LDLT pivots are positive for all 12 P and 12 S symmetric parts (248 positive pivots total), so positivity is established for these particular stored binary-rational inputs without depending on a floating eigenvalue threshold.

**Consequence.** The scalar projection and all LCB quadratic forms remain unchanged over the reals. Literal raw nonsymmetric matrices cannot be named as an exact covariance.

**Smallest correction.** State the working covariance as sym(S_gate) tensor sym(P), or clearly declare P and S to be mathematical symmetric matrices whose stored arrays are floating representations. Do not symmetrize the production arrays merely to repair the interpretation: that is a separate numerical change and can alter reduction rounding. C1 already correctly uses sym(P).

**Classification.** FIX_SOON, nonblocking representation issue. No model refit, source change, altered inference or empirical revalidation is implied by the mathematical notation repair.

### Closed scope issues in the audited packet

The actual THEORY101 already confines the ellipsoid claim to the square-root LCB, states pure-action rather than mixed/game-tree minimax, distinguishes matched-state physical calls from full-game costs and CPU, and leaves fresh payoff gain empirical. Those are closed at the audited digest, not additional requested changes. The max(0,z) clip permits nonnegative-penalty screening even when z is negative, but it cannot turn an arbitrary indefinite quadratic form into a covariance or ellipsoid support function.

## Independent reconstruction and decisive cases

### Bounded-return intervals and the hybrid

For delta>=0 and k>0 the denominator D=delta*n+k is positive. Since -k<=s<=k, the endpoints are attained at s=-k and s=k. For 0<=delta_1<=delta_2,

L(delta_2)-L(delta_1)
 = k(w+n)(delta_2-delta_1)/[(delta_2*n+k)(delta_1*n+k)] >= 0,

U(delta_2)-U(delta_1)
 = k(w-n)(delta_2-delta_1)/[(delta_2*n+k)(delta_1*n+k)] <= 0.

A fixed nondecreasing clamp maps these endpoint inequalities to nested enclosures; continuity is unnecessary for enclosure. For the actual clamp max(lo,min(hi,q)), the image is an interval. Thus the fixed incumbent lower bound minus fixed rival upper bound is nondecreasing. A finite safe pool obeys the same result against the maximum of its fixed rival upper bounds. The proof compares a fixed state, not different roots visited by different policies.

At n=0, the stated bound forces w=0, giving [-1,1] before clamps for every delta. At delta=0 and k>0 the same interval holds. Constant proof clamps are allowed. k=0 is excluded; in particular delta=0,k=0 has an undefined denominator. Changing k or the clamp with delta can destroy nesting, and exact examples are retained in independent_theory101.json.

The smallest retained hybrid discriminator uses n_b=n_r=10, w_b=3, w_r=-3, k=2. At delta=1 the guard endpoints are b:[1/12,5/12], r:[-5/12,-1/12], so the incumbent is certified. At delta=1/2 they are b:[-1/14,1/2], r:[-1/2,1/14]. A hypothetical admissible batch s_b=-2,s_r=2 gives q_b-q_r=1/6 at delta=1 but -1/7 at delta=1/2. Hence a pooled guard is not a certificate of the global half-discounted recommendation. H50 is sound as the stated piecewise policy because it returns the pooled incumbent on the skip branch.

On the bought branch, the separately checked old statistics n_b=n_r=10, w_b=3/2, w_r=-3/2 and common actual batch k=2,s_b=-3/2,s_r=1 give gaps 1/24 and -1/7. Both guards fail, so readout can change while the purchase remains the same. These are exact Fraction calculations, not hypothetical payoff estimates.

Matched-state call equality requires the same root tree, evaluator, cache, RNG coupling, forced arm order and per-arm batch rule. The inspected resident_pair100 uses the already chosen pair and fixed two visits per arm before applying delta to the final values; this supports the proposed split but is not a validation of future resident_pair101. Same visit count by itself does not imply same physical evaluator calls when caches or paths differ.

### Projection, units and covariance

Let p be 12,17 or27; d is p-dimensional, M is p-by-2, P p-by-p and S_gate 2-by-2. Then d^T Mv=d^T(Mv) is a typed scalar identity. With symmetric factor covariance, expansion of Var(sum_i,r d_i W_ir v_r) factors into (d^T P_s d)(v^T S_gs v). This is a second-moment identity and needs no Gaussian distribution. It does require the declared covariance model; it does not show posterior calibration on adaptive games.

The source options95.fit divides the second response by16. Therefore v=(1,-0.16) represents deltaY-0.01*deltaC under the stored normalization, not deltaY-0.16*raw_calls. All quantities here are dimensionless algorithmic utility/call prices; no physical natural-unit convention is invoked.

For valid finite features the base contrast is exactly zero and the base score is zero. n=0 candidates remain in the safe set, with the observed flag zero and the existing proof-clamped neutral-value convention. PAID_PRIOR's CORE output does not contain its auxiliary predictions; removing their computation preserves the valid-domain feature map. PC_ADD/PC_JOINT still require their initial-state auxiliary features.

### Ellipsoid, degeneracy and the excluded interpretations

For C=rho P_s>=0 choose B with BB^T=C. The image set beta+Bz, ||z||<=1 is compact even if C is singular. Cauchy–Schwarz gives

min d^T(beta+Bz)=d^T beta-||B^T d||.

When B^T d is nonzero, z=-B^T d/||B^T d|| attains the value. When it is zero, every z has the same value. At rho=0 or C=0 this reduces to the mean. For singular C, a pseudoinverse inequality alone is insufficient without the range constraint: C=diag(1,0),d=(0,1) has zero support width for the image ellipsoid but unbounded width for the set defined only by theta^T C^+ theta<=1.

The variance penalty d^T C d scales quadratically with d, while a fixed-set support function is positively homogeneous of degree one. With C=[1], d=1 and d=2 give penalties1 and4, whereas a support function would scale1 to2. ENTROPIC remains covered by nonnegative-penalty lazy screening, not by C1.

Clipping an indefinite quadratic also cannot rescue the ellipsoid claim. With P=diag(1,-1), the clipped square-root penalty is zero for d1=(1,1) and d2=(1,-1), but2 for d1+d2; support-function subadditivity fails.

Pure robust choice is distinct from mixed minimax. With beta=(6/5,0), C=I and contrasts (0,0),(1,1),(1,-1), the best pure value is0, while a half-half mixture of the nonbase actions has worst-case value1/5. The audited packet correctly excludes a mixed-game minimax claim. Its separate pure minimax-regret formula follows because a finite maximum commutes with supremum over the common coefficient set; no new game-performance conclusion follows.

### Lazy lexicographic screening

For the same finite numerical mean and a nonnegative penalty, score<=mean. Python's nearest decimal rounding is monotone; the same secondary tuple (isbase,-action) therefore gives score_key<=mean_key. If mean_key<=current_best_key, the candidate cannot win. Induction holds because current_best_key only increases. Sorting is an efficiency choice, not necessary for correctness.

The complete tuple matters. With base2, score(base)=0 and nonbase actions1 and0 both scoring1, processing order [2,1,0] plus scalar-only <= pruning wrongly retains1; the exact full lexkey chooses0. The independent checker includes this case and random candidate orders.

Python round must be applied to the original binary float according to its own decimal semantics. The official Python3.12 round documentation confirms nearest rounding with ties to even and explains binary-representation effects: https://docs.python.org/3.12/library/functions.html#round . This is consistent with the executed boundary examples and is not a license to replace it with a scaled round expression.

## Actual independent computation and receipts

Command, with the script setting BLAS thread counts before importing NumPy:

    python3 /home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130/docs/research/quartz_origin101_native_20261201/independent_theory101.py

Observed exit code:0. Python3.12.3, NumPy2.4.2, seed1010601. Script time1.188017902080901s; process receipt1.323000192642212s. Evaluator calls0; new games0.

| Check | Actual finite coverage/result |
|---|---|
| Exact bounded-return enclosure | n=0..8, all integer w in[-n,n], k=1..4, all integer s in[-k,k], delta in{0,1/8,1/4,1/2,3/4,1}; 11,664 raw and46,656 clamped enclosures |
| Exact nesting identities | 1,620 lower identities,1,620 upper identities,1,620 raw and6,480 clamped nesting checks |
| Guard nesting | all6,561 pairs of81 old states, distinct fixed clamps and per-action k; no failure |
| Exact projection | 500 Fraction identities, both rational -4/25 and exact binary-float representation of -0.16 |
| Frozen matrix domain | 12 heads; finite shapes; exact LDLT of12 P and12 S symmetric parts; all248 pivots positive |
| Frozen numerical projection | 256 synthetic d vectors per head,3,072 total; maximum observed mean reassociation error1.3322676295501878e-15; zero rounded-score differences on this finite sample |
| Lazy/eager equivalence | 4,000 gate/candidate cases;46,400 candidate upper-key inequalities; zero winner mismatch |
| Lazy work counts | 7,121 risk evaluations and39,279 skips on those synthetic cases; not Rust timing |
| Ellipsoid witness | 150 independently constructed, including rank-deficient factors; worst-case attained within the stated1e-12 finite residual threshold |
| Counterexamples | global-half misuse, changing k/clamp, scalar tie pruning, tiny rounded-key perturbation, compiled mean not a reference upper bound, singular pseudoinverse, variance/indefinite support misuse and pure-vs-mixed distinction |

The finite float residual maxima are observations, not universal error bounds. Synthetic d vectors do not establish coverage of the realizable game-root feature manifold. Exact matrix LDLT concerns the identified stored binary-rational coefficients and does not certify every floating quadratic evaluation.

Owned artifacts:

- D/independent_theory101.py SHA256035ecdc99acf0f3bd770b60c128dfbfd906b693b00b3492fd72a204c25206428.
- D/independent_theory101.json SHA256c1c607a2e1fc8cef71ec83bb46b31d042bd4ce1beaf3a21fffeda1b19060b05b.
- RUN/review_theory101/independent_theory101.stdout.log.
- RUN/review_theory101/independent_theory101.stderr.log (empty).
- RUN/review_theory101/execution101.json.

Here D is docs/research/quartz_origin101_native_20261201 inside the stated repository; RUN is /home/cosmosapjw/quantum/research/quartz_origin101_native_run_20261201.

## Strongest safe statement and exact remaining obligations

The real projection, fixed-state interval nesting, piecewise H50 purchase theorem, PSD ellipsoid LCB and same-arithmetic lazy lexkey theorem are derived and independently checked. The stored frozen model's symmetric quadratic forms are positive definite by exact finite rational computation. These facts support proceeding to the already authorized implementation stage after the two local interpretation bindings above.

The remaining obligations are finite and concrete:

1. Bind any native decision certificate to s^Py with outward numerical enclosures, or retain empirical workload parity plus the existing Python fallback; do not present an unproved constant margin as a universal certificate.
2. Verify real native feature construction, initial-state use, GEOM behavior, safe/zero-visit candidate handling, Python decimal ties and fallback against actual saved API states. The independent synthetic checker is not this integration test.
3. For H50, verify identical matched-state forced batches, physical evaluator/cache receipts and proof bypasses with the opt-in guard_delta interface. Whole-game paths and cost are empirical once an action diverges.
4. Measure controller CPU and fresh-family payoff separately with the evaluator assets fixed on both sides. Historical replay and arithmetic savings add no win/sample credit.

No additional mathematical audit loop is requested. The parent can integrate the forced local restrictions, preserve this audited digest as provenance, and continue to R10/C05 under the existing authorization.

## Parent integration after the audited snapshot

The parent adopted F01 and F02 in THEORY101.md and recorded R06_RESPONSE101.md. Targeted readback confirmed that A1 now names the symmetric covariance factors and the floating-point certificate now explicitly encloses the actual finite Python score, including native-to-real, real-to-Python and outward-endpoint errors. The corrected THEORY101.md SHA256 is ae3c46d8c01da6ab9577c699392a25081ea06a642a16a827152cb805bc144cb5. The originally audited digest and independent-check input identities above are intentionally preserved.

F01 and F02 are **closed as local mathematical/semantic restrictions** in that follow-on text. No numerical formula, coefficients or check fixture changed; no optional rerun or second audit was performed. The implementation and empirical obligations listed above remain the next work. The primary verdict describes the originally audited claim together with its now-adopted restrictions and does not assert universal native equivalence.
