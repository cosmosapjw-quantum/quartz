# Prospective155 numerical, experiment and allocation specification

Frozen before implementation release and before155 scientific outcomes. Finite exploratory study; no confirmatory Elo or confidence claim.

## Inputs and resources

Six families and23 inherited lanes. Generate50 nonterminal rule-only roots per lane:32 train,8 calibration,8 test,2 play. One selected root per independently seeded trajectory; uniform sorted typed legal moves; depth2+(ordinal mod4),4096 attempts/split. Exclude all retained152/153/154 full-history/config, actual encoded-feature and available semantic keys and duplicates within155. This is root-key exclusion, not all symmetry or full trajectory exclusion. Later game overlap is logged.

Common evaluator is actual154 F at seed1545101 for every lane, with fit/teacher/initial/PLAN identities. Distinct epoch is actual154 D at the same seed; each F/D pair has distinct bytes. They are historical trained evaluators, not blind foundation models. Students use1555101 and1555103 and common initial bytes within each lane/seed.

Calibrate nominal32 threshold once by median stop-poll CPU of five fresh32-logical calibration roots, minimum1000ns; nominal16 scales by1/2. Timed native logical cap256 and physical cap4096. Fixed-logical control uses10^12ns and nominal16/32; fresh reference uses128 logical. Native clocks start before model load and include paid header/gate. Final operation_process_cpu_ns stops before JSON serialization, while primary all-in cost is full wait4 user+system plus declared client process CPU. Nested timers are never summed into that total. CPU thresholds are not hard real-time deadlines or equal realized cost.

## Gate acquisition and fitting

Use8 train roots/lane,5 contexts(cold,repeat_root,forward_descendant,trained_epoch,repeat8),2 nominal caps and2 resource modes:3680 paired acquisitions. Each pair runs paid forced-F Z and paid forced-M acquisition in independent processes with matching warmup instructions, models, logical seeds and query ordinals. Cold has no warmup; other contexts use one forced-memory warmup, except repeat8 uses seven. Descendant steps the first sorted native legal move after warmup; epoch uses the actual154 D model at the final query. Both final headers and complete warmup/lifetime costs are retained. Pair order alternates deterministically.

The feature row is the actual paid-Z pre-query12-vector. Label in ms is (final paid-Z operation_process_cpu_ns - final paid-M operation_process_cpu_ns)/1e6. The M header is retained for feature-mismatch diagnostics, not used as future input. This noisy paired operational contrast does not identify an exact conditional potential-outcome function at identical hardware state. It omits serialization/startup from the target; the independent full-process cost campaign tests whether any learned effect survives those costs.

G and blind C use the same tanh12->8->1 architecture, float64 training/inference arithmetic and common initial seed1550501, Adam512 updates lr0.01, no target clipping. C still pays header construction but zeros indices4..11. Equal-family mean MSE is fitted after dividing targets by training RMS (zero RMS maps to1); exported last-layer weights restore ms. All-zero explicit fixture has the same schema and period16 phase0. Native parity against direct Python/Torch evaluation is required with absolute and relative tolerance1e-10. No gate hyperparameter selection on calibration/test costs. Periodic revival and raw network decisions are separately logged.

## Teachers and actual student fitting

On each32 train roots run F/M/G three times with identical logical seed; first two queries are fully paid acquisition/warmup, third gives target. Fresh128-logical reference supplies32 train+8 calibration+8 test roots. Unvisited action q is explicitly filled by reference root_value; true value-error bounds are unknown. Report legal-action coverage and alias floors.

230 actual SmallNet256->32 fits =23 lanes*2 seeds*F/M/G/D/P. Full-batch SGD48 updates lr0.08, common initial weights. F/M/G minimize actual mean CE+value MSE; D uses G teachers plus0.25 mean hinge. P uses G teachers, ordinary base SGD, then the frozen FIT155_DESIGN policy-head correction using actual stored target mass, gamma0.05, sigma0.5 and t=min(0.08,0.9*tau,-a/Ldir). Actual serialized float32 base and hinge must not increase relative to the current P-step theta_B, otherwise restore every parameter byte. No heldout input enters correction. This local guarantee does not order final P and independently trained G.

All original primary gradients (66,240 named step tensors) and actual P extra head gradients/directions are saved before updates, losslessly hashed and read back. Raw gradient upper payload1,816,802,304 bytes. Count48 primary optimizer updates separately from extra backward calls, serializations and accepted manual corrections. Final update is fixed, with no heldout checkpoint selection. Native/Torch model inference parity remains required.

## Cost and games

Cost:23 lanes*4 contexts(repeat_root,forward_descendant,trained_epoch,repeat8)*2 caps*2 resource modes*5 arms(F,M,G,C,Z)=1840 cells/window, two serial windows=3680. Two queries/cell except repeat8 has8; all startup/warmup/close costs included. Rotate labels by(lane_index+context_index+cap_index+resource_index+2*window)%5. No concurrent fitting, builds or engine games during either timing window. Both windows reuse states and are not independent root samples. Fixed-logical policy/chosen/root values must agree across all five arms; CPU-stopped searches may do different work.

Native games: search M/F,G/F,C/F, one common evaluator, both colors ->138. Weight M/F,G/F,D/G,P/D, both seeds and colors, fresh155 search ->368. Total506. One frozen play[0] opening/lane; play[1] reserved. Nominal16, Go ply cap128 and other120, wall180s. Nonterminal caps are censored, not draws. Byte-identical paired students are alias null controls without strength credit. Terminal scores use actual native rules. Record overlap with train/calibration/test roots.

External:76 starts =19 compatible route-lane combinations*2 colors*F/G, all8 inventoried routes, fresh155 play[0] opening replayed exactly. Frozen EXTERNAL_DESIGN155 sets GNU Go caps5:80,9:200,13:400,19:800 and core/specialist wall180/240s. Stockfish512 nodes; GNU Go level1; Rapfi100ms one thread; MoHex128 games/1s one thread with numeric perform_pre_search0 and use_root_data0. Policy-only routes receive zero tree-search credit. Unsupported matching Korean-Go/Omok/Caro contracts stay blocked. ISA/model variants are not independent engines.

## Aggregation and prospective allocation mapping

For cost comparisons M/F,G/F,C/F,Z/F,G/M,G/C report equal-lane means within families then equal-six-family mean log2 all-in CPU ratio; report both windows, pooled descriptive mean, raw CPU differences and physical/logical work. Withhold incomplete comparisons rather than dropping failures. Native/observational gate savings cannot replace full-cost evidence.

Learning comparisons M/F,G/F,D/G,P/G,P/D report equal-six-family heldout common-reference base CE+MSE improvement, hinge/proxy changes, seed-specific results and aliases. Hinge/proxy are not extra independent training credits. Training overhead and inference CPU remain separate.

Game scores W=1,D=0,L=-1,unknown in[-1,1]. For planned eligible n, completion interval[(W-L-U)/n,(W-L+U)/n]; report families and equal-family bounds. This is an identification interval, not a confidence interval. No post-selection Elo.

MathHarness retains all1051 contexts and parent actual empirical priorities. Initial lineage prior coefficient0.25 is a heuristic;20% uniform+80% softmax prevents a zero exploration weight. Stage artifacts receive no performance credit. Cost score is negative macro log2 CPU ratio; learning score is macro heldout base improvement; strength score is lower bound if wholly positive, upper bound if wholly negative, otherwise0, each clipped[-1,1]. Context identity includes exact plan/binary/panel/scoring/kind/resource/comparison and raw file digests; repeated credit of the same semantic raw trial within a context is forbidden. Shared baselines remain dependent evidence.

Freeze routing now, before outcomes: M/F ->N155-C01 for cost,learning and search/weight strength; G/F ->N155-C02 for the same kinds; C/F ->N155-C03 for cost/search strength; D/G ->N155-C07 for learning/weight strength; P/G learning and P/D weight strength ->N155-R07. Both resource modes give cost credits for M/F,G/F,C/F. P/D learning, G/C and G/M costs, Z/F paid null control, absolute external opponent scores and hinge/proxy changes are retained diagnostics without extra increments. These are composite route allocation weights, not isolated causal effects of every named component. Expected increments6 cost+4 learning+7 strength=17.
