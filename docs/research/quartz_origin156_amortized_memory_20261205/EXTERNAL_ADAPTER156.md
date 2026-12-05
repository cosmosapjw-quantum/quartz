# Origin156 external adapter — source handoff

Status: source-only implementation verified. The 35 standard-library unittest methods passed, including parameterized corruption subcases. No actual engine, native binary, external game, inference, training, remote command, or Git operation was executed by this handoff.

## Owned production files

Copy these three files flat into the Origin156 research document directory (the same directory as research156.py, common156.py, PLAN156.json and EXECUTION_CONTRACT156.json):

- external156.py
- asset_snapshot156.py
- EXTERNAL_DESIGN156.json

Tests remain operational source; they do not require pytest. Parent protocol152 and asset resolver154 are imported privately and retain their exact historical source bytes. ASSET_BACKUP154.json retains its name and byte identity. Origin155 is the source of CAS adoption and frozen evaluator F/epoch-D provenance; there is no ASSET_BACKUP156 rewrite or original-path runtime fallback.

## Concrete contract

The frozen panel contains exactly 19 route/lane combinations × two arms × two colors = 76 starts, covering eight actual engine/policy routes and 18 native lanes. G is cpu_gate156, T is cpu_trace156; both use completed Origin155 F, seed1555101. Opponent budgets, maximum plies and per-game wall bounds are inherited unchanged. Fresh Origin156 play[0] roots are selected by the main driver; this is a heterogeneous diagnostic and does not establish equal compute or general playing strength.

One owned research156.Native instance is used per external game. Its first active query binds the frozen model and the arm's gate with scope model_gate. Later queries provide only the immutable binding handle. Ordinary state steps preserve binding and pair traces. SessionAudit replays the receipts and rejects rebinding, binding overrides, ordinal skips, a step-induced trace reset, current-query trace input, bad recurrence/event clocks, or per-query model/gate loads. G uses the inherited 12-input schema; T uses the new 14-input schema. Both gates have 113 numeric parameters.

The gate score consumes the previous trace. Active T queries update
q'[k] = lambda[k] q[k] + (1-lambda[k]) z[i[k]] z[j[k]],
z=x/(1+abs(x)), with pairs (4,5),(7,9) and decays .5,.9.
Only successful active T queries advance the trace clock; ordinary steps and terminal queries do not. Terminal queries retain the general query ordinal but charge neither model/gate work nor trace events.

check_fit verifies both frozen F and epoch-D: exact manifest parent/schema, model bytes/path/hash, completed48-update receipts, seed1555101, copied PLAN155/teachers/init identities, changed weights, distinct F/D models and equal action dimensions. External games use F only. Historical training receives no new156 fit credit.

Game-level wait4 and runner child CPU include binding and all native work. Header/gate/binding diagnostic counters are nested and never added a second time. Failed, censored, void and ambiguous process-exit games remain unscored. In particular, MoHex SIGSEGV/nonzero-exit evidence cannot become a win or silently alter the inherited engine configuration.

## C06 preparation, to be run by root after binary/panel/gates are ready

1. asset_snapshot156.py --adopt --root ROOT156 --run-dir RUN156 --parent-run RUN155
2. asset_snapshot156.py --probe-original --root ROOT156 --run-dir RUN156 --output-dir NEW_ABSOLUTE_PROBE_DIR
3. asset_snapshot156.py --probe --root ROOT156 --run-dir RUN156 --output-dir NEW_RUNTIME_PROBE_DIR --ambient-python PYTHON
4. external156.py --prepare

The absolute probe is read-only and records MATCH/CHANGED/UNAVAILABLE for all manifest source paths. It never chooses runtime inputs or updates the frozen snapshot. The runtime probe runs seven one-decision routes and two retained MoHex regression-prefix decisions: eight routes and nine attempted decisions. Its native operations are rules/opening replay only, not native MCTS search. It preserves actual failure/exit status and creates no WDL or training credit.

C07, after release: external156.py --run, followed by --audit and --summarize. Existing receipts and unreceipted partial attempts are retained; no silent retry, overwrite, score replacement or new cell selection occurs.

## Restore entry point

external156.py --restore-probe --root RESTORED_REPO --run-dir RESTORED_RUN --output-dir NEW_PROBE_DIR --ambient-python PYTHON

This branch returns before initialize() and does not import the live research driver. The asset wrapper supplies the explicit restored repository/RUN to immutable152/154 helpers, checks copied runtime paths remain inside the supplied RUN and checks repository helper paths remain inside the supplied repository. The native rule binary and PANEL156 also remain inside that RUN. No PARENT_RUN or historical absolute-source probe is invoked. The immutable154 manifest's historical source strings remain provenance only. Restored runtime uses external_assets/runtime beneath the supplied RUN; the 154 manifest name is intentionally retained.

The MoHex diagnostic uses the retained154 repair and two retained failure-prefix fixtures without changing parameters. A real restored engine failure remains FAILED and must be reported as such. CPython/Torch/NumPy, CPU ISA and ordinary OS shared libraries are explicitly ambient dependencies; there is no full environment or self-contained restoration claim.

## Local verification

python -m unittest discover -s origin156_build/external_agent -p 'test_*.py' -v

35 test methods passed. The model-byte fixtures exercise identity/provenance only and are not executable neural-network files. The eight-route dispatch test uses explicitly mocked protocol objects; it validates aggregation/failure handling, not actual engine availability. Real native/engine integration remains pending C06 authorization/readiness.

The attempted initial pytest command failed because pytest is not installed in this local interpreter. Tests were converted to standard-library unittest; no dependency installation or remote execution was needed.
