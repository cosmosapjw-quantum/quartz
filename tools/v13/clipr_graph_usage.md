# Frozen CLIPR inference with exact CUDA graphs

This optional adapter connects the native Rust search process and Quartz's Unix socket worker to a CLPRW01 tic-tac-toe evaluator. The existing evaluator and device defaults remain unchanged. Python 3.12, PyTorch 2.11.0+cu128 and GeForce RTX 3070 Ti were used. Set QUARTZ_BIN to the native mcts_demo executable and CLIPR_ROOT to a CLIPR_Net tree at ee47fc3fd7154279ce7faeab73e3e79d16ec34eb. The sample weights live in that project. Run from the Quartz source root using its environment.

```sh
export PYTHONPATH="$PWD:$CLIPR_ROOT/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CLIPR_WEIGHTS="$CLIPR_ROOT/production/followup/pattern/terminal_0.clprw"
export QUARTZ_V13_BIN="$QUARTZ_BIN"
./venv/bin/python -m tools.v13.clipr_adapter "$QUARTZ_BIN" "$CLIPR_WEIGHTS" --sizes 6 7 8 9 --moves 0 4
```

An uncovered batch size runs eagerly. Use --graph off for all-eager dispatch (the default), --graph selective for sizes 3, 4, 5, 6 or --graph full for 1 through 16. Construct a persistent session to amortize setup.

```python
import os
from clipr_net.quartz_gpu import configure_deterministic_runtime
from tools.v13.clipr_adapter import session, move

configure_deterministic_runtime(7, use_cuda=True)
with session(os.environ["QUARTZ_BIN"], os.environ["CLIPR_WEIGHTS"], sizes=(6,7,8,9)) as (w, s):
    for path in ([], [0], [0,4]):
        print(move(w, s, path, seed=7)["move"])
    print(w.worker.predictor.stats())
```

Only 3 by 3 CLPRW01 weights with the expected architecture are accepted. The helper uses a fixed virtual search budget. Real deadline behavior is unmeasured. FrozenPredictor supports the Quartz batch runtime for FP32 networks with fixed geometry, one vector of logits and one scalar per board. Create a fresh predictor for new weights and complete all captures before issuing concurrent calls. Do not capture a stateful or random network. Unsupported graph configurations fail at setup. An empty slot tuple permits CPU eager execution. The API copies results to the host with each call.

## Recount without a GPU

```sh
for name in graph adaptive; do
  ./venv/bin/python tools/v13/clipr_recount.py "tools/v13/clipr_$name.json.gz"
done
./venv/bin/python -m tools.v13.clipr_graph_check tools/v13/clipr_graph.json.gz --verify
./venv/bin/python -m tools.v13.clipr_adaptive tools/v13/clipr_adaptive.json.gz --verify
./venv/bin/python -m pytest -q tests/test_v13_deadline.py tests/test_frozen_clipr.py tests/test_torch_inference_runtime.py
```

The first two recounts use only the standard library. The two module commands need PyTorch and CLIPR. The test suite uses the binary and weights when configured.

## Repeating the live comparison

Use an idle GPU. On systems with reservations, acquire the device through the local scheduler. The strict reproduction mode checks both binary and weight identities in clipr_graph_check.py before comparing responses. Run the following with new output names. The second experiment always uses the committed calibration trace. It never trains a network or learns from its own evaluation boards.

```sh
./venv/bin/python -m tools.v13.clipr_graph_check run1.json.gz --binary "$QUARTZ_BIN" --weights "$CLIPR_WEIGHTS"
./venv/bin/python -m tools.v13.clipr_adaptive run2.json.gz --binary "$QUARTZ_BIN" --weights "$CLIPR_WEIGHTS"
```

In one fixed-work paired run on 384 distinct early positions the eager, four-size and sixteen-size plans used 1876.82, 1588.72 and 1513.18 ms including incremental graph setup. On another 128 positions, the original four sizes replayed 38/75 batches and the recalibrated four sizes 75/75. Eager used 761.19 ms, the prior plan 743.27 ms, the recalibrated plan 604.69 ms and all sixteen 752.91 ms. This includes counting the 8025 ns needed to rank existing counts, but excludes producing the calibration stream and cold start. All 1664 responses agreed within each board on actions, values, visits and search work. This result does not establish either a guaranteed speedup or stronger play. Full conventions and limits are in clipr_graph_protocol.md and per-position records are in the two gzip archives.
