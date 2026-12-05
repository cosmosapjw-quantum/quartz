# Consolidation runtime bounded source review

Reviewed source: `origin156_build/portability_agent/consolidation_runtime156.py`, SHA256 `665ee0b8510eb78e08504c0b7aee4bb88b81ec9560837a8a64d54150603482d0`.

Verdict: no concrete source/schema blocker found within the requested scope. This is a source review, not an actual portable-native or full-archive restore PASS.

- Checked `PLAN_FILES` against actual `research156.input_identities()` and `guard()`: binary, all three gates, acquisition manifest, panel, calibration, contract/scoring/frozen-model manifest, harness sources and F/D models are included. Rebinding common before importing R sets the actual frozen guard's paths. The unchanged Native receives the rebound binary explicitly.
- Checked deployment/result/fit correspondence against `export_deployment156.py`, `credit_results156.py` and `analysis_agent/reconcile_fit156.py`: the original six-entry raw identity dictionaries and recorded context/array status fields match the producer schema. Absolute historical teacher/gradient paths are compared as identity data; they are not opened by this runner.
- Required source bytes are tied to the supplied Git HEAD blob and executable-bit mode. Both retention preparation and later execution recalculate the closure. Model/fit coverage is all 23 lanes and both prespecified seeds, with no winner selection.
- The actual query contract remains F/model-only/no gate, one calibration query per model, four logical iterations and physical cap128. Individual failures retain an output record and close the native process; completed query accounting is distinguished from new scientific fits/games/credit.
- Checked source/member symlink refusal, supplied HEAD and manifest pins, output disjointness, fresh output directory and final source identity recheck. No feature extension is requested.

Author's reported 14 focused tests are separate evidence; this reviewer did not rerun them or invoke remote/native queries. Final current C10 HEAD/deployment SHA, actual curated-copy byte/mode preservation, and all46 actual portable probes still require root execution. This entry verifies delivery behavior and recorded evidence binding; it does not repeat historical gradient reconciliation or claim a full-RUN restore. Package/working environment preservation is governed by the separate actual runtime observation (live p2_env and base CPython3.12.13).

