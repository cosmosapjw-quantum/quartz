"""Profile engine destruction on the original 138 paired CPU requests."""

from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import sys
import tempfile

from . import jan_latency as base
from .dev_replay import PersistentServerV13, OUT, DEV, digest, encode, require

PRIOR = "d46b52639f6ecc89b15cd12a8c7c4fe599c6c06ca5ede8a8d7bab4522a73b2b1"
TAGS = ("jan_engine_ns", "jan_engine_eval_ns")


def tags(pair):
    left, right = (z["reply"] for z in pair)
    require(not any(k in left for k in TAGS), "contaminated reference")
    require(all(type(right.get(k)) is int for k in TAGS), "missing engine measurement")
    engine, both = (right[k] for k in TAGS)
    require(
        0
        <= engine
        <= both
        <= round(right["request_wall_ms"] * 1e6) - round(right["wall_ms"] * 1e6),
        "inconsistent timers",
    )
    return engine, both


def run(control, diagnostic):
    bins = [control, diagnostic]
    hashes = list(map(digest, bins))
    require(hashes[0] == PRIOR and hashes[1] != PRIOR, "candidate")
    require(
        not any(
            os.getenv(k)
            for k in (
                "QUARTZ_TREE_PROBE",
                "QUARTZ_V12_BLOCK_LOG",
                "QUARTZ_DEV_LATENCY_LOG",
                "QUARTZ_DEV_CERTIFIED_DEFENSE",
            )
        ),
        "intervention",
    )
    inputs = base.fixtures()
    folder = Path(tempfile.mkdtemp(dir=OUT / "jan01/drop"))
    raw = folder / "paired.jsonl"
    print(folder, flush=True)
    with raw.open("x") as f:
        for slot in (0, 1):
            with ExitStack() as stack:
                servers = {
                    side: stack.enter_context(closing(PersistentServerV13(bins[side])))
                    for side in (slot, 1 - slot)
                }
                for clock in ("virtual", "wall"):
                    for rep in range(2):
                        for idx, request in enumerate(inputs):
                            req = base.request(request, clock)
                            first = (idx + rep + slot) % 2
                            pair = [None, None]
                            for side in (first, 1 - first):
                                pair[side] = base.observe(req, servers[side])
                            f.write(
                                encode(
                                    dict(
                                        slot=slot,
                                        clock=clock,
                                        rep=rep,
                                        idx=idx,
                                        first=first,
                                        req=req,
                                        pair=pair,
                                    )
                                )
                                + "\n"
                            )
                            tags(pair)
                            base.compare(pair, clock)
                    print(slot, clock, flush=True)
    require(list(map(digest, bins)) == hashes, "binary change")
    result = dict(
        **DEV,
        binaries=hashes,
        patch=digest(Path(__file__).with_suffix(".patch")),
        source=digest(Path(__file__)),
        driver=digest(Path(base.__file__)),
        input=base.SOURCE,
        raw=digest(raw),
    )
    (folder / "binding.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
