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
| `evidence/` | raw per-game JSONL (gzip), run manifests, logs |

## Environment

```bash
uv venv ~/quantum/research/quartz_p2_env_20261201 --python 3.12
uv pip install --python ~/quantum/research/quartz_p2_env_20261201/bin/python \
    "torch==2.11.0" --index-url https://download.pytorch.org/whl/cpu
uv pip install --python ~/quantum/research/quartz_p2_env_20261201/bin/python \
    "numpy>=2,<3" tqdm "scipy>=1.14,<2" "psutil>=7,<8" "pytest>=9,<10" pytest-timeout
cargo build --release --bin mcts_demo
cargo test --bin mcts_demo meta::        # certificate + lock semantic regression
```

## Benchmark

Arms are `BASE[_k<kappa>][_m<min>][_t1]@<iters>`; `BASE` in `A1` (historical
anchor built by `scripts/controller_sweep.py`), `FIX`, `PUCT`, `SH` (A1 +
shadow telemetry), `C` (2-ply certificate), `C3` (+ 3-ply Win3), `L` (exact
lock), `CL`, `C3L`.  `_t1` = single thread, batch 1 (deterministic).

```bash
PY=~/quantum/research/quartz_p2_env_20261201/bin/python
# one comparison: X vs Y on a split, all three locked NN7 checkpoints
$PY scripts/p2/p2bench.py --x C3L@64 --y A1@64 --models 41,101,211 \
    --split confirm --workers 8 --block 7 --out results_p2/confirm/C3L_64__vs__A1_64.jsonl
# summaries (opening-cluster bootstrap)
$PY scripts/p2/summ.py results_p2/confirm/*.jsonl
$PY scripts/p2/p2analyze.py results_p2/confirm/C3L_64__vs__A1_64.jsonl
# queues actually executed
scripts/p2/queue_dev1.sh; scripts/p2/queue_dev2.sh; scripts/p2/queue_confirm.sh
```

The Python NN cache is disabled (`QUARTZ_DISABLE_NN_CACHE=1`, set by the
runner) so evaluator calls equal physical forward rows; both are recorded.

## Diagnostics

* `scripts/p2/a1_smoke.py`: A1 reconstruction smoke with physical receipts.
* `scripts/p2/audit_blocks.py`: independent pure-Python replay of shadow certificates.
* `scripts/p2/probe_history.py`: evaluator prior on certified moves under three input encodings.
* `scripts/p2/probe_models.py`: tactical-literacy scan of gomoku7 checkpoints on disk.
* `scripts/p2/exit_train.py`: same-architecture expert-iteration evaluator (transfer study only).
