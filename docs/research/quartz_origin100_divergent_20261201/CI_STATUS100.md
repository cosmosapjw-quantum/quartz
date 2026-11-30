# Origin100 CI status

**Merge/release CI remains blocked.** C08 run [46457495032](https://github.com/cosmosapjw-quantum/quartz/actions/runs/46457495032), commit `3fcd58a0497f7c4409de0e88dc3b00d3669e858a`, concluded failure. The Rust default/idea-foundry and real-loop jobs succeeded; the Python job stopped at Ruff and its pytest step was skipped.

## Actual CI jobs

| Job | Result | Evidence |
|---|---|---|
| cargo test --release | success | job 141984359449; 538314 bytes; SHA256 `6b65560dd295b96a1dd02e594b32476b47cbb6f0af19553232e98e0124d02887` |
| pytest tests/ | failure | job 141984360172; 236908 bytes; SHA256 `6f892a26b7d89cb6c9edbc381d249259a41984cf95ccbcbed4d67a98a5974836` |
| real-loop smoke | success | job 141984360179; 189269 bytes; SHA256 `42b646bddbb1b9bd42f222721680c7f3544d67852043ca85e83a19d479ea0e8e` |

Rust ran both `cargo test --release --locked` and `cargo test --release --locked --features idea-foundry`. The logs contain 28 successful result chunks and zero reported failed tests; repeated feature/doc-test chunks are not unique independent samples. The real-loop CI job reports 2 passed in 8.77 s. No local full Rust rerun was performed.

## Formatting and parser classification

Ruff 0.15.22 executed `python -m ruff format --check .` and returned exit 2: **1,624 would reformat, 227 already formatted, 2 parser errors**. Relative to BASE `119a0347bcfb96dbf6f814d38ab9e4fa91cfe790`, the exact would-format split is **1,600 preexisting unchanged files + 24 newly added Origin100 files + 0 modified existing files**. Both parser-error files are unchanged historical bytes.

| Parser error location | BASE / C08 byte identity | CPython 3.12.13 |
|---|---|---|
| docs/research/quartz_kinetic21_20261126/audit_k21.py:136:12 | identical; `1192f355ee609416f9ac3acfa13b3721f06fcfcb2b5411b3087248fd38c7389c` | AST parse and in-memory compile succeeded |
| docs/research/quartz_origin97_retain_20261130/audit97.py:92:32 | identical; `ba432578620a18cee37557f2e38c19b6e5e7ca0c3a9523085a1fda13199d883e` | AST parse and in-memory compile succeeded |

These are Ruff parser failures on CPython-valid input, not demonstrated Python syntax or behavioral errors. Both occur at a `match` variable after a semicolon; the precise Ruff parser defect was not separately isolated. The complete 1,624-path inventory and original error messages are preserved under `CI100_logs/format_classification.json`. Historical file bytes were not changed.

The 24 new Origin100 files still named by the formatter are:

- `arena100.py`
- `audit_main100.py`
- `audit_multi100.py`
- `checkpoint100.py`
- `cost_update100.py`
- `fit_discount100.py`
- `fit_neural100.py`
- `independent_checks.py`
- `intake_handoff100.py`
- `multi100.py`
- `multiplan100.py`
- `neural100.py`
- `paths100.py`
- `plan100.py`
- `prepare_native100.py`
- `red_native100.py`
- `results100.py`
- `test_native100.py`
- `timing100.py`
- `verification_neural100.py`
- `verify100.py`
- `verify_api100.py`
- `verify_theory100.py`
- `weights100.py`

## Finite local behavioral diagnosis

The existing NN venv initially had no pytest. The diagnostic reused already installed user/system packages, retaining the venv's Torch/NumPy precedence. No downloads, editable install or new environment was used. The first wrapper lacked repository ROOT on sys.path and stopped with 38 collection errors; its logs and exact launcher were preserved as attempt1. Adding the exact repository ROOT enabled collection.

| Execution | Result | Exit |
|---|---|---:|
| Current C08 full tests/, GUI ignored | 1,147 passed; 6 failed; 20 skipped; 15 subtests passed (38.94 s) | 1 |
| BASE119a0347, the same six failed nodes, same diagnostic environment | 6 failed with matching causes (1.97 s) | 1 |
| Current C08, exactly those six nodes, corrected environment | 6 passed (10.63 s) | 0 |

Three failures were child processes unable to import the existing Matplotlib installation because appended parent sys.path entries were not inherited. Three Torch stub tests saw zero compile calls because this diagnostic had set `QUARTZ_NO_COMPILE=1`. The exact six failures reproduced at BASE. Their test and source files are byte-identical between BASE and C08. Unsetting that diagnostic flag and transmitting the existing ordered paths through child `PYTHONPATH` resolved all six without source changes.

The corrected six-node run is **not a single full-suite PASS**. The actual GitHub pytest step remains skipped. Local packages also differ from CI: local Torch 2.15.0+cpu / pytest 9.1.1 / Matplotlib 3.10.8, versus CI Torch 2.11.0+cpu / pytest 9.2.0 / Matplotlib 3.11.2. Local pytest-timeout is absent; explicit outer process timeouts were used.

The temporary BASE worktree was clean and removed after logs, command, environment and HEAD were saved. No other worktree or historical archive was removed.

## Publication and release distinction

The scoped research artifacts can report their completed tests and scientific limits alongside this unresolved gate. Default promotion and merge/release readiness are not certified by this CI record. No source repair is indicated for the six local environment failures. A separate provenance-aware formatting/parser maintenance decision and an actual successful CI pytest run are still required before reporting CI green. Reformatting frozen research sources would change their recorded identities; no broad rewrite or CI-exclude change was performed.

Exact commands, environments, JUnit outputs, original three job logs and SHA256 inventory are recorded in `CI_STATUS100.json` and `/home/cosmosapjw/quantum/research/quartz_origin100_divergent_run_20261201/CI100_logs`. No weights, native/arena sources or scientific results were changed.
