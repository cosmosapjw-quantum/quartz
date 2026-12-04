# Cognitive source-to-code mapping for154

Primary sources rechecked on2026-12-05 KST:

- Darlow et al., Continuous Thought Machines,2025: https://pub.sakana.ai/ctm/ and https://pub.sakana.ai/ctm/paper/ctm.pdf . The authors use neuron-level activity histories and synchronization representations on an internal recurrent time axis.
- Regan et al., Continuous Memory Machines, arXiv2610.07907v1 (submitted2026-10-06): https://arxiv.org/abs/2610.07907 . The abstract describes distinct matrix-valued short/long recurrent states, neuron-level computation and joint Transformer read/write updates.
- Sakana's primary architecture account of Plastic CTM: https://pub.sakana.ai/cmm/ ; its linked paper is Differentiable Plastic Recurrent Neural Networks: A Systematic Evaluation, https://openreview.net/forum?id=8z0trg6tku . The publisher page returned a verification wall in the root's retrieval, so only the accessible primary architecture account is used here for fast-weight claims.
- Lu, Hasson and Norman, selective event-end encoding: https://pmc.ncbi.nlm.nih.gov/articles/PMC9000961/ . The survey agent retrieved the paper; the root's later PMC retrieval met a verification wall. R10's exact-history reachability proposition is directly derived, not attributed to that paper.
- Jones, Snyder and Ching, competitive memory selection,2024: https://pmc.ncbi.nlm.nih.gov/articles/PMC11045047/ . Source-verified survey details are in SURVEY154.md. The exact additive victim-exchange condition in R02 is our declared finite-resource application.
- Sezener and Dayan, Static and Dynamic Values of Computation in MCTS,UAI2020: https://proceedings.mlr.press/v124/sezener20a.html . The computation objective is eventual action quality; its assumption-dependent optimality results are not imported as a general neural-PUCT theorem.

## Formal adaptations and implementation status

CTM's internal time motivates explicitly separating logical simulation index n from physical CPU time c. The current implementation realizes this distinction through the common-prefix control and CPU stopping receipt. It does not implement CTM neuron-level recurrence.

CMM's separation of short computation and persistent retention motivates separate current-search statistics and exact evaluator-payload storage. Quartz retains history/model/config/legal-support identity, revives compatible observed branches at ordinary demand locations, and starts live N/W/M2 from zero. Gate-off queries preserve the resident memory exactly, allowing a later gate-on query to recall it. Separate temporary and longer-lived payload tiers are inherited153 mechanisms, not new154 neural CMM cells.

Plastic CTM motivates distinguishing slow parameters from fast adaptive state. For an evaluator with changing fast weights, the payload identity must bind that state. C05 derives why adapting only a resource controller can preserve exact value-payload reuse while still changing which computations occur. Current154 actually trains the small controller offline and freezes it for evaluation; online plasticity remains unimplemented.

SNN-style eligibility traces suggest the candidate e_{t+1}=rho e_t+u_t, 0<=rho<1, with observed retrieval demand u_t and separately priced write/read actions. This recurrence is a proposed abstract metacontrol feature, not a spiking-neuron simulation or biological fidelity claim. Related hazard/EMA ideas already exist in the canonical history, so the recurrence itself is explicitly reused. The new unresolved question is whether a compact stateful gate with these observable pre-query signals improves the paid routing estimand beyond the static8D gate on untouched future trajectories.

The event-boundary candidate retains only exact-forward-reachable provisional payloads before durable copying, plus an explicitly budgeted recurrence tier. The competitive-admission candidate subtracts the specific victim set's future value. Both have derived contracts; neither is silently inserted into the selected154 cost comparison. This preserves interpretability of positive and negative results and gives the next mutation concrete code boundaries.
