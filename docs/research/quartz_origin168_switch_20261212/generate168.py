"""Fresh nine-lane traces using the Origin167 search substrate."""

import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
OLD = Path(
    os.environ.get(
        "Q168_OLD", ROOT.parent / "quartz_origin166_coevol_arch_run_20261208"
    )
)
RUN = Path(os.environ.get("Q168_RUN", str(ROOT) + "_run"))
BIN = RUN / "target/release/mcts_demo"
FAMILY = dict(
    tictactoe="tictactoe",
    othello6="othello",
    othello8="othello",
    gravity_connect4="connect4",
    hex5="hex",
    chess="chess",
    gomoku7="gomoku",
    gomoku15_omok="gomoku",
    go9_cn="go",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(task):
    lane, mode = task
    path = RUN / f"{lane}_{mode}.jsonl.gz"
    seed = 168000 + list(FAMILY).index(lane) * 100
    obs = OLD / "exp_b_observers166" / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
    if mode == "cf":
        args = ["counterfactual", lane, 24, seed + 50]
    else:
        fixed = mode in ("fixed", "test")
        args = [
            "selfplay_data",
            lane,
            8,
            seed + int(mode == "test"),
            "fixed" if fixed else "event",
            "stat" if fixed else "plastic_ctm",
            "none" if fixed else obs,
            "none",
            2000,
        ]
    t = time.perf_counter()
    data = subprocess.check_output([BIN, "--coevol166", *map(str, args)], timeout=240)
    elapsed = time.perf_counter() - t
    rows = [json.loads(r) for r in data.splitlines()]
    assert rows and all(r["lane"] == lane for r in rows)
    if mode == "cf":
        assert len(rows) == 24 and all(len(r["steps"]) == 4 for r in rows)
    else:
        assert len({r["game_id"] for r in rows}) == 8
        assert all(r["finished"] in (True, False) for r in rows)
    path.write_bytes(gzip.compress(data, mtime=0))
    result = dict(
        lane=lane,
        mode=mode,
        positions=len(rows),
        seconds=elapsed,
        sha256=digest(path),
        observer_sha=digest(obs) if mode == "event" else None,
    )
    print(lane, mode, len(rows), flush=True)
    return result


if __name__ == "__main__":
    jobs = [
        (lane, mode) for mode in ("cf", "fixed", "event", "test") for lane in FAMILY
    ]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        data = list(pool.map(run, jobs))
    (D / "panel.json").write_text(
        json.dumps(dict(binary=digest(BIN), jobs=data), indent=2) + "\n"
    )
