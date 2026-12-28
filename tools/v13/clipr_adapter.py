"""Native QZ173 lane for frozen CLPRW01 weights. Run via python -m tools.v13.clipr_adapter."""
from contextlib import contextmanager
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns

import numpy as np

from quartz.frozen_graph import FrozenPredictor

SELECTIVE = (3, 4, 5, 6)
FULL = tuple(range(1, 17))


class CliprLane:
    """Translate Quartz action IDs into a full mask and preserve wire order."""
    n = 9
    ch = 17
    lane_id = 1
    require_v13_digest = True

    def __init__(self, path, *, device="cuda:0", sizes=()):
        from clipr_net.quartz_gpu import (
            DEFAULT_ARCH_CFG, LANE_ID_TICTACTOE, build_clipr_quartz_net, load_canonical_weights,
        )
        state, meta, self.sha, self.digest = load_canonical_weights(path)
        if meta.get("arch_cfg") != DEFAULT_ARCH_CFG or LANE_ID_TICTACTOE != self.lane_id:
            raise ValueError("unsupported lane or network geometry")
        if any(type(n) is not int or n not in FULL for n in sizes):
            raise ValueError("valid graph sizes for this lane are 1 to 16")
        model = build_clipr_quartz_net(meta["arch_cfg"])
        model.load_state_dict(state, strict=True)
        self.predictor = FrozenPredictor(model.eval(), device, (17, 3, 3), 9, sizes=sizes)

    def validate_items(self, items):
        for item in items:
            order = item["legal"]
            if (item["n_actions"] != self.n or len(set(order)) != len(order)
                    or any(i < 0 or i >= self.n for i in order)
                    or not np.isfinite(item["planes"]).all()):
                raise ValueError("invalid CLIPR row")

    def run_rows(self, rows, vectorized=True):
        if not rows:
            return np.empty((0, 10), dtype="<f4"), 0, 0
        start = monotonic_ns()
        x = np.stack([r["planes"] for r in rows]).reshape(len(rows), 17, 3, 3)
        legal = np.zeros((len(rows), self.n), dtype=bool)
        for i, row in enumerate(rows):
            legal[i, row["legal"]] = True
        packed = monotonic_ns()
        probs, values = self.predictor.predict(x, legal)
        result = np.zeros((len(rows), 10), dtype="<f4")
        result[:, 0] = values
        for i, row in enumerate(rows):
            order = row["legal"]
            result[i, 1:1 + len(order)] = probs[i, order]
        return result, packed - start, monotonic_ns() - packed


@contextmanager
def serve(weights, *, device="cuda:0", sizes=()):
    from .worker_v13 import SocketGpuServerV13
    lane = CliprLane(weights, device=device, sizes=sizes)
    with TemporaryDirectory(prefix="qcg-") as folder:
        sock = str(Path(folder) / "q.sock")
        worker = SocketGpuServerV13(lane, sock, lane.digest, lane.sha)
        try:
            yield worker
        finally:
            worker.close()


@contextmanager
def session(binary, weights, *, device="cuda:0", sizes=()):
    """Persist an isolated native server. Explicitly link this worker only."""
    from .client_v13 import PersistentServerV13
    with serve(weights, device=device, sizes=sizes) as worker:
        server = PersistentServerV13(Path(binary).resolve(), env={
            "OMP_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1", "QUARTZ_MLOCK_SERVER": "0",
            "Q170_CACHE_FAST": "1", "QUARTZ173_PROD": "1",
        })
        try:
            reply = server.send(dict(cmd="configure_prod", lane="tictactoe",
                gpu_spec=f"bin_io_fast_unix:{worker.sock_path}",
                evaluator_path=str(Path(weights).resolve()), require_evaluator=True,
                clear_cache=True))["response"]
            if (reply.get("evaluator_sha256") != worker.weights_sha256
                    or reply.get("weights_digest") != worker.weights_key):
                raise RuntimeError("evaluator attachment failed")
            yield worker, server
        finally:
            server.close()


def move(worker, server, moves, seed):
    """Return the response under a fixed work cap, requiring a verified evaluator."""
    response = server.send(dict(cmd="move", game="tictactoe", moves=moves,
        controller_mode="quartz_prod", require_evaluator=True, seed=seed,
        iters=64, virtual_clock_blocks=4, include_visit_probs=True))["response"]
    if (not response.get("evaluator_loaded") or response.get("evaluator_sha256") != worker.weights_sha256
            or response.get("weights_digest") != worker.weights_key
            or response.get("clock") != "virtual" or response.get("deadline_miss", True)):
        raise RuntimeError(f"unqualified reply: {response}")
    return response


def main():
    from clipr_net.quartz_gpu import configure_deterministic_runtime
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("weights", type=Path)
    plans = parser.add_mutually_exclusive_group()
    plans.add_argument("--sizes", type=int, nargs="+", choices=FULL, help="capture these exact sizes")
    plans.add_argument("--graph", choices=("off", "selective", "full"), default="off")
    parser.add_argument("--moves", type=int, nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    configure_deterministic_runtime(args.seed, use_cuda=True)
    torch.set_num_threads(1)
    sizes = tuple(args.sizes) if args.sizes else {"off": (), "selective": SELECTIVE, "full": FULL}[args.graph]
    with session(args.binary, args.weights, sizes=sizes) as (worker, server):
        reply = move(worker, server, args.moves, args.seed)
        print(json.dumps(dict(response=reply, stats=worker.worker.predictor.stats())))


if __name__ == "__main__":
    main()
