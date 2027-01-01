"""Compare closed, CPU-only replay ledgers, keeping the four runtime conditions separate."""

import json
from pathlib import Path
import sys
from . import jan_drop_audit as check
from . import jan_drop as run
from .dev_replay import DEV, digest, require

CONDITIONS = {
    "replay": {},
    "arena": {"QUARTZ173_PROD": "1", "Q170_CACHE_FAST": "1"},
    "arena_off": {
        "QUARTZ173_PROD": "1",
        "Q170_CACHE_FAST": "1",
        "QUARTZ163_TT_REUSE": "0",
    },
    "arena_lazy": {
        "QUARTZ173_PROD": "1",
        "Q170_CACHE_FAST": "1",
        "QUARTZ163_TT_REUSE": "0",
        "QUARTZ162_LAZY_TT": "1",
        "QUARTZ163_LAZY_PREFETCH": "1",
    },
}


def build(root):
    groups = {}
    logs = {}
    comparisons = {}
    reference = None
    for label in CONDITIONS:
        logfile = root / (label + ".log")
        lines = logfile.read_text().splitlines()
        require(
            lines[1:] == ["0 virtual", "0 wall", "1 virtual", "1 wall"],
            "incomplete log",
        )
        folder = root / Path(lines[0]).name
        logs[label] = digest(logfile)
        z = check.audit(folder)
        groups[label] = z
        virtual = [
            r["pair"][0]
            for r in map(json.loads, (folder / "paired.jsonl").read_text().splitlines())
            if r["clock"] == "virtual"
        ]
        if reference is None:
            reference = virtual
        for a, b in zip(reference, virtual, strict=True):
            check.semantic([a, b])
        comparisons[label] = len(virtual)
    require(
        len({g["raw"] for g in groups.values()}) == len(CONDITIONS),
        "reuse of measurements",
    )
    require(
        len({tuple(g["binaries"]) for g in groups.values()}) == 1, "different binaries"
    )
    return dict(
        **DEV,
        conditions=CONDITIONS,
        commands=digest(root / "replicate.sh"),
        logs=logs,
        source=digest(Path(__file__)),
        audit=digest(Path(check.__file__)),
        probe_patch=digest(Path(run.__file__).with_suffix(".patch")),
        responses=sum(z["requests"] for z in groups.values()),
        groups=groups,
        virtual_matched_to_first=comparisons,
    )


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1])), indent=2, sort_keys=True))
