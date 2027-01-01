"""Cross the two pinned binaries, server roles and instrumentation on all old M02 requests."""

from .dev_crossover import summary

import json
import os
from pathlib import Path
import tempfile

from . import dev_latency as lat
from . import dev_replay as d

BASE = d.OUT / "p01"
DATA = Path(__file__).resolve().parents[2] / "docs/research/quartz-v13-dev-20261230"
VERSIONS = ("before", "after")


def main():
    work = d.OUT / "jan01"
    stage = "Jan01-diagnostic"
    paths = (
        Path(os.environ["BIN"]),
        Path(os.environ["JB"]) / "drop/target/release/mcts_demo",
    )
    hashes = list(map(d.digest, paths))
    d.require(
        hashes[0] == "d46b52639f6ecc89b15cd12a8c7c4fe599c6c06ca5ede8a8d7bab4522a73b2b1"
        and hashes[1]
        == "85d7ed776570e3a5cd3bf555920313cd181822216230fd0ee8bc2c6fa09d2aed"
        and not os.getenv("QUARTZ_TREE_PROBE"),
        "wrong binaries",
    )
    d.require(os.getenv("QUARTZ_DEV_CERTIFIED_DEFENSE") is None, "legacy benchmark")
    ref = BASE / "tactical/gpu/pairs.jsonl"
    d.require(
        d.digest(ref)
        == json.loads((DATA / "post_patch.json").read_text())["pairs_sha256"],
        "raw",
    )
    reference = [
        r for r in map(json.loads, ref.read_text().splitlines()) if r["clock"] == "wall"
    ]
    d.require(
        [d.digest(p) for p in paths] == hashes
        and d.digest(d.BIN) == d.BINARY
        and not any(
            os.getenv(k) for k in ("QUARTZ_DEV_LATENCY_LOG", "QUARTZ_V12_BLOCK_LOG")
        ),
        "assets",
    )
    root = work / "profile"
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=root))
    print(out, flush=True)
    inv = d.load_assets()
    rows = []
    with (out / "requests.jsonl").open("x") as stream:
        from .worker_v13 import load_checkpoint_file
        import torch

        d.require(torch.cuda.is_available(), "CUDA")
        for idx, model in enumerate(d.MODELS):
            shared = load_checkpoint_file(d.ASSETS / "models" / d.MODELS[model])
            for li, lane in enumerate(d.GAMES):
                for k in range(4):
                    swap = (idx + li + k // 2) % 2
                    bins = paths[::-1] if swap else paths
                    group = lat.one_lane(
                        out, model, shared, idx, lane, li, k, inv, stream, binaries=bins
                    )
                    for r in group:
                        r["version"] = VERSIONS[r["server"] ^ swap]
                    rows.extend(group)
                print(model, lane, len(rows), flush=True)
            del shared
    d.require(
        [d.digest(p) for p in paths] == hashes and len(rows) == 2304, "incomplete"
    )
    with (out / "joined.jsonl").open("x") as stream:
        for r in rows:
            stream.write(d.encode(r) + "\n")
    result = dict(
        **d.DEV,
        stage=stage,
        source=d.digest(Path(__file__)),
        binaries=hashes,
        gpu=torch.cuda.get_device_name(),
        reference=d.digest(ref),
        distinct=d.audit_positions(rows),
        joined=d.digest(out / "joined.jsonl"),
        **summary(rows, reference),
    )
    result["breakdown"] = {}
    for label in VERSIONS:
        for arm in (d.A, d.B):
            z = [r for r in rows if r["version"] == label and r["arm"] == arm]
            result["breakdown"][label + "_" + arm] = dict(
                rtt=lat.stats([r["rtt_ns"] for r in z]),
                over=sum(r["rtt_ns"] > 8000000 for r in z),
                server_over=sum(r["response"]["request_wall_ms"] > 8 for r in z),
                search_over=sum(r["response"]["wall_ms"] > 8 for r in z),
                sims=sum(r["response"]["sims_total"] for r in z),
                blocks=sum(r["response"]["blocks"] for r in z),
                gpu_blocks=sum(r["response"]["gpu_blocks"] for r in z),
            )
    print(result["breakdown"])
    (out / "crossover.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["cells"], flush=True)


if __name__ == "__main__":
    main()
