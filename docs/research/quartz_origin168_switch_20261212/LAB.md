
## R01 Root switch and capsule contrast under paid compute

# Quartz Origin168, 2026-12-12

Base c9fadfadb88a080381729d6c2e740eb244c4a164 (167 interim HOLD, PROD 02/04/05/06 unverified). 15f3a198 README defines zero-tunable adaptive root risk. af2f4c19 and 79ed984b document a 600-game Gomoku7 P2 lineage. Neither legacy certification nor 166's old chess/planes evidence transfers across the 1a5b0e64 corrections. Test whether preserving within-board capsule variation and retaining only beneficial search switches improves held-out outcomes per paid time. Fixed shared architecture, no per-game search. Independent research branch. Authority remains with the mathematical controller.

Mutation — Pair a decision switch ledger with within-state contrast diagnostics so board identity cannot inflate rank.

## R02 Map computation value and replay need to existing failures

Sezener & Dayan UAI 2020, abstract and static/dynamic VOC (proceedings.mlr.press/v124/sezener20a.html): evaluate the eventual action. Mattar & Daw 2018 doi:10.1038/s41593-018-0232-z EVB gain × need motivates selective replay. Here use observed probability of changing the move, distinct from future state occupancy. Shiri et al. arXiv:2510.07600 use fewer capsules. Dong et al. arXiv:2103.03404 pure attention rank collapse has different hypotheses from a residual Transformer. REPORT166 P7/8: K4 direct readout and local modulation useful, dense N² stem, pooled rank weak. P9/10: costly IPC and offline NLL selection. P13/14: training gains varied by backbone. Recover direct readout, local SE and plastic CTM.

Mutation — Pay for terminal continuation conditional on an observed switch and log unchanged cases in the denominator.

## R03 Separate action changes from score crossings

For a fixed logged search information set H, intervention q, actual selector incl. ties, define S=1[a_q≠a_0], p=Pr(S=1), D=Zq−Z0, Z in [−1,1] from root viewpoint at common fixed continuation policy and horizon. Reset branch state and match continuation laws on equality. Then E[D|S=0]=0, G=p m where m=E[D|S=1]. Unknown m at p=0, G=0. The cached zero label already exists at coevol166.rs:862. A rollout cap defines a different endpoint from natural termination.

Mutation — Use a two-part forecast and mark continuation censoring explicitly, preserving zeros for the whole root population.

## R04 Recover QCN routing with a contrast-preserving update

Let C be K×d squashed capsules, P=I−11ᵀ/K. One Transformer T yields a shared context μ=mean(T(C),slots). Compare raw T, C′=PC+1μᵀ, and a context-conditioned reflection C′=(PC)R+1μᵀ, R=I−2uuᵀ/(uᵀu), u=μ. Identity at zero. Replace dense stem by depthwise lattice convolution on canonical grid and site-wise projection. Restore local modulation and direct reads. For two rows (1,0),(0,1), a constant T collapses them. Centered carry retains distance √2.

Mutation — Orthogonal contextual reflection across feature space preserves geometry without an extra trainable matrix.

## R05 Contrast lemma and paid switch estimator

For K≥2, translation drops out under P and RRᵀ=I by idempotence of uuᵀ/(uᵀu). Thus (PC′)(PC′)ᵀ=PC CᵀP. All within-state nonzero singular values, squared-spectrum entropy and pairwise distances are preserved exactly before readout. Evaluating the rank across boards can hide within-board collapse: repeat one independent vector K times per state. This lemma cannot create rank absent at input. For Y=SD, Var(Y)=p Var(D|S=1)+p(1−p)m² by E[Y²]=p E[D²|S=1], |G|≤2p. For strata with population weight w, observed switch fraction p, paired SD s and unit pair cost c, minimizing Σ(wps)²/n subject to Σcn=B gives n=B(wps/√c)/Σwps√c by Cauchy-Schwarz, conditional on fixed census and independent draws.

Mutation — Cost-weighted switched-stratum replay scheduling with positive pilot coverage, excluding training scores from terminal claims.

## R06 Independent sign and selector counterexamples

Independent review reconstructed p m and bound. Visits (6,5), means (.2,.1), two zero B backups give (6,7), (.2,1/14). B wins visits despite an increased Q gap. With terminal utilities (+1,−1) the gain is −2. One +1 B backup instead gives (6,6), (.2,.25), positive crossing yet incumbent wins the tie. For p∈[l,u], m∈[a,b], cost∈[d,e] and price ρ≥0 per second, L=min(la,ua)−ρe and U=max(lb,ub)−ρd. Including stop [0,0], maximizing L bounds one-step regret by max U−max L on simultaneous coverage. No automatic calibration guarantee.

Mutation — Use sign-aware rectangular interval products to avoid optimistic scaling of harmful switches.

## R07 Check geometry and historical switch support

check168.py: 160 random/degenerate FP64 cases, maximum Gram residual 7.11e−14, 4000 interval corners. Wolfram returned 0 variance identity residual, minimum 25/12 at x=y=12/5 for 1/x+4/y, x+4y=12. Raw 166: 178/3520 action switches. Go9 CN, Omok15, Othello8 had zero. Snapshot selects decide162 with EB ties. Pairs at cap return zero regardless of termination, even when exact_oracle field is present.

Mutation — Measure unsupported strata by count and censoring status, not a zero conditional effect.

## R08 Choose a measurable mutation

Derived contrast preservation is local to the transform. Adopt as candidate only. Learn on natural terminal labels for value and all observed visits for policy. Screen a wider block on high branching by recording decision exposure. A 16-simulation block can leave the majority untouched. Do not infer increased strength from preserved rank.

Mutation — First exposure at legal count completion for root sweeps as a future comparator to fixed 16.

## R09 Define implementation and replay estimands

At fixed q use ~p=(switches+0.5)/(n+1), ~m=sum(Y)/(switches+1) with neutral pseudocount. Compare to zero and pooled means using grouped forecasts. Q2 is a deeper CPU proxy. p m is signed. Post-decision root utility in [−1,1]; reserved VRAM in MiB, wall seconds; no cross-resource pooling. Use squared spectrum entropy rank per centered board, define zero energy as zero rank. Use a canonical-grid stem and one Transformer layer, residual reflection and legal action modulation.

Mutation — Diagnose loss of signal before vs after capsule attention with a within-board Gram defect and separate rank-zero indicator.

## R10 Freeze primary tests and handoff

Frozen before new data. H1 reflected centered contrasts FP32 relative Gram defect <1e−4 on nondegenerate batches. H2 effective rank ≥6 and warmed B32 N225 forward median <1.8 ms (exploratory small width). H3 held-out macro value MSE of event-driven plastic training data < fixed-source on identical reflected learner, matched positions, disjoint game records. H4 held-out signed gain MSE < zero. Check actual termination rates. All nine coevol lanes and external diagnostic inventory. One bounded pilot, no production or P2 promotion; no claim of equal time from equal rows.

Mutation — Use source-by-backbone training contrasts and require direct readout failure diagnostics even if H1 holds.

## C01 Bind pilot to locked Rust release

Base c9fadfad source at R10; offline release, LTO off, 8 codegen units. --coevol166 counterfactual tictactoe 4 168. RTX 3070, Torch 2.11.0 cu128.

Mutation — Compare keyed move paths, excluding wall jitter.

## C02 Trace state channels and targets

snapshot_root uses decide162 EB ties. Capped paired rollout returned 0. selfplay blended 0.65 discounted return with 0.35 root value. Use terminal_z only on finished games. qcn_rt166 drops chess 12–35 and Go 12–16. Reuse 167 spatial_tokens and decode_chess_action.

Mutation — Channel-preserving 36+4 schema coupled to explicit censor masks.

## C03 Bound signed benefit and stabilize reflection

Normalize μ in FP32, identity at zero; per-board SVD. Bound unconditional observer gain by ±2 p_flip then subtract existing price per ms times cost. Respect minimum blocks and drift fallback. Coverage of learned p is empirical.

Mutation — Project onto the signed switch constraint before ranking feasible calculations.

## C04 Bound hardware and source experiment

Nine native lanes, 24 fresh roots × 4 blocks each. 8 games per source, separate fixed evaluation games. Nominal 2ms CPU. Shared d64 K16 one layer local SE, 3 seeds. Match positions per lane. Eight external runtimes for diagnostic use only.

Mutation — Interleave capped lane workers and record position-matched paired-source estimates.

## C05 Execute signed switch and censor-aware collection

Opt-in signed_switch in Rust. q0 and q1 only, with the inherited minimum and fallback. Instrument counterfactual pairs, self-play and arena censoring. The 36 fresh trace files live beside the checkout.

Mutation — Stop offering GPU blocks based on q2 labels and expose terminal status through each stream.

## C06 Compare base traces and enforce endpoint invariants

897 Rust tests passed, 89 ignored. All 16 decisions on four TTT roots retain the base paths and shared non-clock fields. 37 legal checks and one GNU Go resignation on 19 external cells, eight runtimes. These are frozen-model and rule diagnostics, not new-vs-engine wins. The inherited exact_oracle metadata does not certify labels; generator uses paired capped rollouts.

Mutation — Check decisions before forecasts, distinguish resignation from illegal output and terminal draws from censoring.

## C07 Replay bounded MathHarness proposals on fresh roots

44 switches on 864 blocks. H4 capped MSE 0.0597432 vs 0.0601852. Six unidentified chess continuations give terminal difference bounds [−0.000950,0.000179]. New scheduler used historical 3520 and 864 fresh measurements separately. Independent even-to-odd allocation changed 90/90/90 to 96/90/84. Old unit-specific banks preserved. 1291 retained contexts get proposals, not historical upgrades.

Mutation — Fork the schedule before seeing odd roots and replace the partial posterior on final update. Keep capped benefit credits separate.

## C08 Train twelve models and run paired GPU search

RTX 3070, FP32, d64 K16, 128100 parameters incl unused heads. AdamW 0.001, five epochs, 410 optimizer steps per run. H1 worst relative defect 2.655e−6. H2 warmed median 1.482–1.710 ms but 1710/1710 heldout states below six for every reflected checkpoint. H3 event MSE 0.899807 vs fixed 0.765574 across six labelled families, five training-supported 0.864483 vs 0.770283. 944 overlapping evaluation records excluded. Nine GPU lanes, 18 swapped-opening pairs, same first reflected event weights. 11 wins 18 losses 7 capped. 586/601 GPU calls; wall per move 46.25/47.16 ms far above nominal 8 ms. Smoke only.

Mutation — Separate source intervention from routing with matched labels and a crossed design. Null out direct action reads to measure dependence.

## C09 Independently challenge the learning and switch claims

Review flagged fixed-source only evaluation, missing means and the value head's blindness to centered contrast. On identical seed-168 weights, reflection toggled: maximum value shift 1.2e−7, mean policy TV 0.000375. Cubic spectral flattening lifted rank 1.249 to 2.293 with TV 0.000024. H4 raw q mean 0.0597415 edges shrinkage. Root-bootstrap 95% delta [−0.001016,0.000107]. Six new runs on balanced fresh fixed/signed tests: value MSE 0.879891 → 0.740129, CE 2.642261 → 2.726331. Follow-up only. Independent 2304 blocks tested eight derivative rules × three queries. 1291 lineage pointers share these cells, without individual empirical credit.

Mutation — Two matched test sources, frozen-weight intervention, first-block vs later-block gain probes and a parameter-free spectral redistribution test.

## C10 Archive replay evidence and hold promotion

Split supervision MSE 0.765507, CE 2.650562, MSE without Connect Four 0.689586 vs fixed 0.686426. 87.58% of signed-only MSE drop comes from Connect Four. No deployment change. Verified 21 checkpoint hashes, archived 98 inputs, recomputed 4 files byte-identically. See README.md, result.json, OBSERVATIONS.json and verify168.py. Recovery priority is paid inference time, then independent generation seeds and second-moment readout.

Mutation — A single network learns visit policy on fixed boards and value on signed boards using separate forwards. Allocate next-panel learning proposals by endpoint.
