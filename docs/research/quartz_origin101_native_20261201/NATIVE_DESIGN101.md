# Native readout101 design and source mapping

## Scope / skill context

This is the read-only C02 prerequisite and implementation design for the parent-authorized Origin101 cycle. Production changes await the parent's explicit C05 go after R10. Read: PhysMath Research Loop1.3.0 SKILL, CODING_LOOP and POLICY_INTEGRATION; Keystone implementation plus isolation/red/proof gates from installed2.0.4 executor files. No delegated child, Git publication or backup deletion is performed by this worker.

Original invariant: a distinct metacontroller uses already-paid MCTS state over unchanged evaluator checkpoints41,101,211. Preserve frozen Origin100 neural coefficients, GEOM continue/stop decisions, safe action set, missing empirical return at n=0, proof bypasses, same-history physical calls/cache and Python round(score,12) tie order (base preferred, then lower move). Native inference parity is implementation evidence, not a fresh win.

## Isolation observed

Repo /home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130; active branch research/quartz-origin101-native-20261201. Git-dir /home/cosmosapjw/Dropbox/personal_projects/quartz/.git/worktrees/quartz_multigame_decomp_20261130; common-dir /home/cosmosapjw/Dropbox/personal_projects/quartz/.git. Initial tracked source clean; untracked default.log is outside scope and remains untouched. Parent owns D checkpoint/weights/arena; this worker owns only this design until C05. Planned code ownership is below.

## Actual implementation route

Existing src/mcts_server/k47_nn.rs::origin65_inner handles research_gomoku7_origin76, origin76 history encoding, prefix87 stage0/1/2/4, native geom89 and compact90. Origin100 neural100.Controller currently receives a full prefix87 snapshot at each stage, delegates GEOM to Python and applies the frozen readout only after stop. Existing options96 demonstrates an integrated native branch with typed geom89::Cell[49], immutable OnceLock model initialization, optional full audit snapshots and explicit Python fallback. This is a direct integration point; an unused standalone scorer is unnecessary.

New opt-in request fields: readout101_id (0=PAID_PRIOR,1=PC_ADD,2=PC_JOINT), readout101_audit (false by default). Require native geom89_seed, prefix87/history-aware origin76 and compact90; reject simultaneous teacher91/seq92/options96. No extra top-level command needed. Three frozen projected models are compiled through include_str of PROJECTED101.json and initialized once. Model/source identities are preserved in PROJECTION101.json.

At k=0 construct and retain the root's typed initial cells (fixed array). Each stage calls unchanged geom89::decide. If GEOM continues, keep its action and continue. If GEOM stops, native readout builds all safe candidate features and scores only that stopped state. PAID_PRIOR can omit auxiliary prediction entirely because its frozen features do not consume it. PC_ADD/PC_JOINT compute auxiliary prediction from the initial cells; current n/w are never substituted for initial priors. No further evaluator query is permitted.

Head compilation: beta=M*[1,-0.16], rho=v^T S_gate v with DIAG_LCB taking diag(S) first; score=d.beta-sqrt(max(0,(d^T P d)*rho)). Preserve original P and auxiliary precision, coefficient dimensions and full mean/variance semantics. Dimensions are12/17/27 respectively; auxiliary dimension24. Fixed arrays avoid feature heap allocation in the scorer; ordinary receipt construction remains an allocation and must not be described as whole-request zero allocation.

Native float reduction order differs from NumPy. A separated winner can run natively; close winners/invalid numerics go to the original Python selection with both initial/current snapshots. Exact identical feature differences are zero and preserve the base tie. A practical margin must be explicitly scoped to empirical validation unless an outward bound is proved. In particular Python rounding boundaries and cancellation cannot be certified just by naming a constant tolerance.

Fallback protocol: readout101_mid carries the full current prefix snapshot plus initial snapshot, GEOM base/go when available and fallback reason. Python first computes missing GEOM reference decision if needed, then uses frozen neural100.select only if stopped; returns strict readout101_choice with base, go and move. Native validates safe/base membership, stage cap and (when GEOM available) go/base equality. Compact success emits no full prefix snapshots. Audit mode retains them for parity. Result readout101 trace records k/base/move/go/native/readout fallback, id, physical count; prefix87 chosen/cap remain compatible.

## Planned owned files

- Modify src/mcts_server/k47_nn.rs (module wiring, two optional request fields, isolated native branch).
- Add src/mcts_server/readout101.rs (fixed arrays, model, features, scoring, tie fallback and tests).
- Add D/project101.py, PROJECTED101.json, PROJECTION101.json (frozen coefficient projection).
- Add D/native101.py (integrated NativeResident wrapper and reference fallback, available as research runtime).
- Add D/verify_native101.py, NATIVE_VERIFY101.json and native implementation/report artifacts.
- RUN/native101 for raw replay/check/log data; RUN/mcts_native101 immutable built binary after successful checks.
- Do not edit Origin100 files, geom89 source, baseline NN files/checkpoints, root stopping parameters, evaluation/training code, arena/weights/checkpoints or other agents' paths. Parent alone stages and commits.

## Characterization and exact source identities

k47_nn.rs SHA256 0b786e8b380926efb9e2e1f301e1676f7704edf0597f6baaa5160a392d7522f4.
geom89.rs SHA25631d2057bd3b4a8a34c7d27596a08ce96384832d93dcf8de8da1ec006aee373bb.
Origin100 neural100.py SHA2562fddaec3786caf86169387c899bd0ed0c1b1381864dc2010887d36e480ee3d22.
NN_MODELS100.json SHA256c78299e4b9fcfe441abd44d8824b60459cd9358695c3336409dbc518347fb4af.

An actual read-only raw census of Origin100 NN100_41/101/211 shards found683 candidate actor rows (PAID_PRIOR225,PC_ADD227,PC_JOINT231),253 unique(seed,history) contexts,76 active contexts and177 proof-bypass contexts. NEXT100's211 active figure is a count of candidate actor occurrences, not211 distinct roots. Replay all recorded occurrences for their original policy; deduplicate per(seed,history,policy) for expensive live parity and preserve mapping. Add saved NEURAL_CHECK100 contexts to cover declared roots not already in arena. Report both occurrence and unique-context counts explicitly.

## Acceptance and red/green plan

Before production edit, send the new request to the existing source-built/reference binary through a real evaluator-capable process; it must reject the unknown opt-in field, recording the actual failure. A plain fake-snapshot scorer test is not sufficient integration evidence.

After implementation, release build the main binary; run focused readout101 tests (finite shapes, no-model/base, n=0, exact ties, near ties, invalid ids/exclusivity and safe masks). Replay the historical recorded same states using Python frozen reference and new integrated native path, comparing move, continue/stop stage, physical/logical calls, cache keys/hits, visits, paths and safe masks. Proof-bypass calls must remain zero and no readout trace appear. Audit vs compact must agree on all decision/call quantities. Wrong tie fallback must be forced with a meaningful exact/near-tie fixture. Run focused existing k47/geom tests as regression. Freeze source/model/binary identity for parent arena.

Timing belongs to the parent's C08 paired schedule but NativeResident exposes cpu_ns/wall_ns/request_bytes/wire_bytes with process clock. Model load cold-start is measured separately or warmed identically; never compare Python full/audited vs native compact without naming that full-path change.

Status: design/read-only source mapping complete; no production code or scientific result changed. Next event: parent C05 authorization, then complete implementation and one direct verification pass, followed by parent-owned C09 independent review.

## Additional read-only census and split guard contract

The second census counted exactly211active candidate actor occurrences and472proof-bypass occurrences,683total;253unique(seed,history) contexts are76active+177proof-bypass. These are different counting units. Requested parity covers all683occurrences, reusing deterministic per-policy/context outputs where identical, plus all253unique contexts on all3readout arms if runtime remains modest. No historical replay increases strength sample size.

Parent accepted optional split-guard implementation for C05. Add `guard_delta: Option<f64>` to both Rapfi and generic Resident100Req (finite in[0,1]); omitted means the effective readout delta, including Rapfi cell_deltas. Preserve public resident_pair100 as an old-semantics wrapper and add resident_pair101 with explicit guard_delta; only call the new path for an explicitly supplied option. Existing `intervals` remain computed from readout delta. New opt-in receipts add `guard_delta`, `guard_intervals`, and a policy description, including inactive Rapfi receipts where applicable. Compute skipped from guard intervals. If skipped choose incumbent with no forced visit; otherwise force the same2+2 visits and compute values with readout delta. No global-discount safety claim is made when guard_delta differs. New verifiers must validate this conditional policy explicitly; frozen verify100.py is untouched.

Extended native source ownership, after C05 only: src/mcts/four_axis.rs; src/mcts_server/rapfi_k36.rs; src/bin/quartz_multigame_decomp.rs. Combined with k47_nn.rs and newreadout101.rs this is five source files. Multigame agent owns all adapter and independent verifier changes; native worker does not edit those files.
