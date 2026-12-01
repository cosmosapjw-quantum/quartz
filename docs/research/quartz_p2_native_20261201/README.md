# P2 native metacontroller rebuild (2026-12-01)

Branch `research/quartz-p2-native-20261201`, based on foundry `65e7d3e9`
(engine core = common ancestor `5399114`).  Files in this directory:

| File | Content |
|---|---|
| `AUDIT.md` | independent audit of both lineages, root causes, environment |
| `THEORY.md` | metalevel formulation, zero-VOC lemma, exact lock and certificate propositions |
| `PREREG.json` | confirmatory plan, committed (`2505be2b`) before any confirm-split game |
| `RESULTS.md` | development, confirmatory and transfer results with claim status |
| `MATHHARNESS_P2.json` | component-level operator ledger for consumed computation actions |
| `evidence/` | raw per-game JSONL (gzip), run manifests, logs, verdict, reports (`evidence/README.md`) |

## Environment

```bash
uv venv ~/quantum/research/quartz_p2_env_20261201 --python 3.12
uv pip install --python ~/quantum/research/quartz_p2_env_20261201/bin/python \
    "torch==2.11.0" --index-url https://download.pytorch.org/whl/cpu
uv pip install --python ~/quantum/research/quartz_p2_env_20261201/bin/python \
    "numpy>=2,<3" tqdm "scipy>=1.14,<2" "psutil>=7,<8" "pytest>=9,<10" pytest-timeout
cargo build --release --bin mcts_demo
cargo test --release --bin mcts_demo meta::   # certificate, lock and decided-leaf regression (9 tests)
```

## Benchmark

Arms are `BASE[_k<kappa>][_m<min>][_t1]@<iters>`; `BASE` in `A1` (historical
anchor built by `scripts/controller_sweep.py`), `FIX`, `PUCT`, `SH` (A1 +
shadow telemetry), `C` (2-ply certificate), `C3` (+ 3-ply Win3), `L` (exact
lock), `CL`, `C3L`, `I` (decided-leaf certificates inside the tree, mutation
M1), `C3I`, `C3LI`.  `_t1` = single thread, batch 1 (deterministic).
`scripts/p2/p2bench_ext.py` adds `A2`/`A3`/`A4` (the other historical
anchors of `controller_sweep.py`; A3/A4 are the theory configurations, i.e.
the "latest Quartz") and `KLS`/`KGS`: the engine's pre-existing
halt-only KL-LUCB and KG stopping policies (fixed cap = iterations), attached
per side through `scripts/p2/bin/mcts_demo_<policy>` wrappers that set
`QUARTZ_SEARCH_POLICY` for that server only, size the policy for the cap
(`QUARTZ_{KL,KG}_MIN_TOTAL`) and send its stderr to a log.  `P2_RUST_BINARY` selects a
second build (the M1 runs used `CARGO_TARGET_DIR=target_m1`, commit
`6d79ea3d`; both arms of every M1 comparison ran on that build).

```bash
PY=~/quantum/research/quartz_p2_env_20261201/bin/python
# one comparison: X vs Y on a split, all three locked NN7 checkpoints
$PY scripts/p2/p2bench.py --x C3L@64 --y A1@64 --models 41,101,211 \
    --split confirm --workers 8 --block 7 --out results_p2/confirm/C3L_64__vs__A1_64.jsonl
# summaries (opening-cluster bootstrap)
$PY scripts/p2/summ.py results_p2/confirm/*.jsonl
$PY scripts/p2/p2analyze.py results_p2/confirm/C3L_64__vs__A1_64.jsonl
# queues actually executed (each waits for its predecessor)
scripts/p2/queue_dev1.sh; scripts/p2/queue_dev2.sh; scripts/p2/queue_confirm.sh
scripts/p2/queue_m1.sh; scripts/p2/queue_ext.sh; scripts/p2/queue_transfer.sh
scripts/p2/queue_ext2.sh      # KLS/KGS re-run sized for the cap (build fda4adf3 in target_ext)
scripts/p2/queue_ext3.sh      # theory anchors A3/A4 vs A1
scripts/p2/finalize.sh        # all reports, meta unit tests on the M1 build, evidence package
# held-out confirmatory test (plan PREREG_HELDOUT.json, frozen in 9a97b1f9 before the games)
$PY scripts/p2/heldout_openings.py results_p2/heldout/heldout_openings.json --n 300 --seed 20261201
scripts/p2/queue_heldout.sh   # EXIT1 evaluator, M1 build, p2bench.py --openings-file
scripts/p2/final_reports.sh heldout   # report + prereg_verdict_heldout.py -> results_p2/heldout/VERDICT.json
# report tables (markdown) and evidence package
$PY scripts/p2/p2report.py [--by-model] results_p2/confirm/*.jsonl
bash scripts/p2/package_evidence.sh # gzip JSONL, summaries, ledger, checksums
bash scripts/p2/backup.sh           # verified local backup (bundle, tarball, binaries)
```

`package_evidence.sh` and `backup.sh` are tracked without the executable
bit; call them through `bash`.

The Python NN cache is disabled (`QUARTZ_DISABLE_NN_CACHE=1`, set by the
runner) so evaluator calls equal physical forward rows; both are recorded.

## Diagnostics

* `scripts/p2/a1_smoke.py`: A1 reconstruction smoke with physical receipts.
* `scripts/p2/audit_blocks.py`: independent pure-Python replay of shadow certificates.
* `scripts/p2/probe_history.py`: evaluator prior on certified moves under three input encodings.
* `scripts/p2/probe_models.py`: tactical-literacy scan of gomoku7 checkpoints (`--engine-encoding` for EXIT1).
* `scripts/p2/exit_train.py`: same-architecture expert-iteration evaluator (transfer study only).
* `scripts/p2/counterfactual_sh.py`: same-position cost of L / C3 / C3L on A1's own searches (shadow runs).
* `scripts/p2/compare_runs.py`: move-by-move identity of two runs (determinism, lock decision preservation).
* `scripts/p2/reanalyze_foundry960.py`: replicate structure and cluster re-analysis of the foundry 960-game factorial.
