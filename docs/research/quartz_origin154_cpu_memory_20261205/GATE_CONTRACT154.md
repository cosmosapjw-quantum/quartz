#154 paid query gate: implementation contract

Authoritative inputs are the frozen R05.md, NUMERICS154.md and EXECUTION_CONTRACT154.json. This module only learns from completed153 source cost receipts; it never reads154 teachers, cost outcomes or games.

The source index is the actual REPRO_PAIRS153.json list. Select its828 L/F pairs, verify both actual raw files against REPRO_RESULTS153.raw_id_sha_map, and verify canonical window0 against REPRO_PLAN153.original_raw. Validate completed processes, exact native+client CPU decomposition, paired query count, model/seed identity, nominal cap and actual model action dimension. A label is(C_F-C_L)/n_queries in CPU nanoseconds per query. Source acquisition/startup/close is amortized over this observed count. Averaging three windows gives276 semantic rows,184 at caps16/32 for training and92 at cap64 for extrapolation diagnostics. No clipping is applied.

There are six one-hot family features in order chess,go,gomoku,connect4,hex,tictactoe. Gomoku and rapfi15 are explicitly mapped before any Go interpretation. The remaining features are log2(actual native model n_actions)/12 and log2(nominal cap)/6. No current outcome or search-derived feature is permitted. The controller is Torch float32 Linear8x8–tanh–Linear8x1,81 parameters,512 full-batch Adam updates, lr0.01, seed1540501. Adam betas(.9,.999),epsilon1e-8,weight decay0,one Torch thread are explicit. The last update is used.

Equal-family weights arew_j=1/(6*n_family(j)). Conditioning uses sqrt(sum_train w_j*y_j^2), so the RMS has the same empirical measure as the learning objective. Cap64 contributes neither to normalization nor gradients. A zero training RMS uses scale1 and records that degeneracy. This is a numerical conditioning convention, not clipping or a choice based on validation performance.

## Repeated-window reduction

For a fixed semantic row with common features and equally weighted windows,ybar=(y0+y1+y2)/3,

mean_r[(f_theta(x)-y_r)^2]=(f_theta(x)-ybar)^2+mean_r[(y_r-ybar)^2].

The cross term vanishes because sum_r(y_r-ybar)=0. The second term is independent oftheta. Therefore averaging windows preserves every minimizer of the declared repeated-window MSE while retaining its within-window variance separately. This conclusion requires the three windows and the same features/weights; missing or duplicate windows are rejected. It does not turn repeated measurements into independent state observations.

## Deployment

`decide(state, nominal_cap, force_off=False, *, n_actions=None, artifact_path=None, expected_gate_sha256=None)` returns memory_admit,score_cpu_ns,score_normalized,features,gate_sha256,client_cpu_ns,load_cpu_ns,prediction_cpu_ns and cache/timing metadata. The state supplies lane and actual n_actions. An explicit n_actions override must agree when the field is present. Model parameters are cached once per artifact path and made read-only. Each decision includes feature construction and inference in its measured client CPU; the first call additionally includes JSON/hash/NumPy initialization and parameter load. The load cost is separately identified, not subtracted.

The forced-off Z path still performs feature construction, model loading and inference, preserves the same predicted score, and sets memory_admit=false. The prediction rule is score_cpu_ns>0 with no held-out threshold tuning. All these diagnostic CPU times are nested inside the parent driver's full-cell Python CPU and must not be added to it a second time.

Deployment uses the exact serialized GATE154.json SHA and NumPy float32 inference. It must match Torch within1e-5 absolute plus1e-5 relative error in normalized units. Actual source rows plus a declared feature grid are checked before publication; focused tests additionally reload the serialized artifact and invoke the public decide API.

## Provenance and storage

`train()` builds a temporary directory outside RUN and atomically renames it only after fitting and deployment checks. Existing completed outputs are verified and reused; differing outputs are never overwritten. Failure directories are preserved. The source dataset, all1,656 CPU/query/model projections, source raw SHA map, original153 document bytes, initial parameters, all512 gradient/loss records, final model, and a completion manifest are retained. The projection is lossless for this learning input, while full native traces remain in the separately identified153 backup; it is not described as a full raw-trace copy.

The per-fit receipt labels optimizer CPU separately from the attempt scope. A process-lifetime receipt from the launcher can include import/startup/exit CPU; it is not reconstructed by summing nested timers. No training or deployment performance claim follows merely from fit completion.
