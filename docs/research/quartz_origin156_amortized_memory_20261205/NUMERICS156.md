# Origin156 numerical and statistical contract

Authority: EXECUTION_CONTRACT156.json and the frozen R01–R10 derivations. Runtime arithmetic is actual Torch2.11 CPU float32 for SmallNet, f64 gate inference/fit, existing deterministic native search and exact rule/history/action contracts. Sources and binary are frozen in PLAN156 before science release.

## Estimands and cost

Main cost cells use all23lanes, six contexts with session lengths1,2,8,32,2,2, nominal16, fixed-logical or calibratedCPU stopping, and F/M/G/T/B. Two sequential balanced-order windows give2760maincells. Binding factorial uses the same staticG artifact and evaluator at legacy155/gate-only/model-only/both scopes, four lengths and two resource modes, giving1472cells. Total4232complete process cells. Each charges complete native processes plus client CPU once, including opening, bind, warmup, search, JSON handling, close and bound-state destruction. Per-query diagnostic timers are nested and not added again. Gate acquisition/training, students and archive/audit overhead are separately reported setup/workflow costs; no free amortization.

The CPU threshold begins at search entry, whereas binding is a separately paid event. It is not a hard episode-wide CPU cap. Completed quanta can overrun the threshold; the actual stop receipt and overrun are checked. Fixed-logical equality requires adequate physical/CPU caps and compares policy/value/chosen typed action, not timing features/admissions or evaluator-call counts. The timing feedback can differ even for a pointwise identical gate.

For paired complete costs C_a,C_b>0 report log2(C_a/C_b), additive(C_b−C_a)/actual_query_count, physical evaluations and logical work. Aggregate within lane, then equal-weight within each of six families, then equal-weight families. Exponentiation yields an equal-family geometric ratio. Also report each window/context/lifetime and arithmetic savings; a near-one geometric ratio alone is not positive deployment payoff. Binding2×2interaction and symmetric marginal attribution are descriptive for those matched cells, not proof that residual timings are absent. Setup break-even is only conditional on a specified stable future per-query saving distribution.

## Gate acquisition and temporal causality

1840planned paired episodes: four training roots per lane, five contexts, two caps16/32 and fixed-logical/CPU modes. Both arms execute the same trace gate and warmup-memory policy; final override differs. Active target is final native operationCPU(F−M) milliseconds. Full session differences are retained separately. Terminal final queries have no admission target and are excluded by fixed semantic rule, with full costs retained. Current prequery features come from the bypass arm; paired hardware/timing history is not claimed identical.

T/B use the same14→7→1architecture, parameter count113, initialization seed1560501 and512Adamupdates. B zeros last two neural inputs but native traces are still computed and committed. G uses12→8→1, also113parameters, with the same update budget and first12features. Equal family weights sum to1. TargetRMSscale is train-only and no target clipping occurs. No heldout gate selection or current/future outcome leakage.

## Actual student objective and Q

Each of368fits uses48SGDsteps,lr.08, shared initial model per lane/seed, the same ordered16trainingroots and fixed final checkpoint. F/M/G/T/B use corresponding teacher targets; D/P/Q use G targets. Primary base loss is mean(CE+valueMSE), finite masked logits−1e9 and actual stored target mass. D adds0.25meanhinge. P/Q perform the same primary base step then propose a policy-head correction relative to their own post-base checkpoint. Q uses a newly cached hidden/value snapshot eachstep; no cache crosses a primary update.

Head CE residual is M⊙(m softmax(maskedZ)−p)/n. Hinge selected pullback is M_i(e_i−B_j e_j)/n from the actual rounded(gap+Z−zbest) array and Torch max(dim) tie semantics. Algebraic Q can differ from autograd P by float32 reduction; they are distinct experimental arms. Original gradients are captured before mutation. Every candidate is serialized/reloaded, all nonpolicy bytes checked equal, and actual base/hinge loss must not increase relative to the same post-base computational function. Value loss is preserved. Failed candidates restore every post-base parameter byte. The guard is local and does not imply improved heldout loss or superiority over another arm's trajectory.

Reference search uses128fixedlogical iterations with the common frozen evaluator. Unvisited typed actions are explicitly imputed by reference root value; per-policy-index minimum typed Q defines the alias-aware proxy. Its alias floor and visited fraction are reported. Neither this self-search proxy nor the empirical policy gap has a uniform true-value error bound. Heldout test CE+MSE, hinge, proxy regret and actualgames are reported separately.

## Game and uncertainty treatment

736native starts:184search,460mainstudent and92second-opening Q/P. Eachcolor pair shares declared opening/seed. Everyplayer has a dedicated process/session and immutablemodel/gate, with both states advanced by everyplayedmove.76external starts cover19route-lane combinations, G/T and reversedcolors. External opponents retain their original heterogeneous budgets; no equal-compute-strength inference is made.

Count W,D,L and unknown separately. Japanese cyclevoid is notdraw. Wall/plycensor, enginecrash and protocolerror are notloss/draw substitutes. A completed-score estimate conditions on completion and is labelled so. For Nstarts with unknownU, the deterministic net-win completion interval is[(W−L−U)/N,(W−L+U)/N]; it is not a samplingconfidenceinterval. Report per-lane/family/route and all aliases. Small panels cannot establish generalstrength or the original preregisteredP2noninferiority target.

## Evidence updates and reproducibility

Inherited1051contexts plus20final155candidates remain1071source-bound recovery contexts; numeric-only or unresolvedpayloads are not described as reconstructed executablealgorithms. New156events have unique semantic IDs and rawartifact hashes. Separate cost, learning and strength namespaces prevent a timing improvement from becoming a winningprobability. Proposal priority is an explicit utility score, not a Bayesianposterior without likelihoodmodel. Repeat/update is idempotent by exacteventID+payloadhash. Hypotheses receive no empiricalincrement.

Reproduce by exactbinary/source/model/gate/plan identities, nativeprocessreceipts, originalgradientarrays and samefailureprefixes. Reconcile both sourcebytes and semantictrialidentity. Finalexternalrestore verifies allcurrent and historicalCAS bytes, filemodes, exactGitHEAD/tree and actualnative/student/externalruntime probes before deleting independentHOT duplicates.
