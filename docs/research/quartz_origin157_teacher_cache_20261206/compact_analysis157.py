#!/usr/bin/env python3
"""Memory-bounded input projection for the immutable Origin157 analyzer.

Every full input file is still hashed by the original Ledger.load before
reading. Only game move histories and final board states are discarded after
JSON parsing; the frozen analyzer never reads those two fields. The wrapper
source is itself a manifest input, including on immutable-cache replay.
"""

import ast
import json
from pathlib import Path
import analyze157 as a

SOURCE_SHA256 = "d77bf48b015a982e61f2e7aeef53c796671cd47d7f0270429968c58b84b7b49c"
DISCARDED = frozenset(("moves", "last_state"))


def install(api):
    source = Path(a.__file__).resolve()
    a.require(a.sha(source) == SOURCE_SHA256, "frozen analyzer identity changed")
    # Explicitly check the semantic condition against the actual locked source.
    constants = {
        n.value
        for n in ast.walk(ast.parse(source.read_text()))
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    a.require(
        not constants.intersection(DISCARDED), "analyzer accesses a projected field"
    )
    original_read, original_ledger = a.read, a.Ledger
    game_dir = (api.OUT / "games").resolve()
    wrapper = Path(__file__).resolve()
    key, identity = a.path_key(api, wrapper), a.sha(wrapper)
    output = api.RUN / "analysis157/ANALYSIS157.json"
    if output.exists():
        old = original_read(output)
        a.require(
            old["inputs"].get(key) == identity,
            "cached analysis lacks the identical compact reader producer",
        )

    def projected_read(path):
        value = original_read(path)
        if Path(path).resolve().parent == game_dir:
            a.require(value.get("schema") == "origin157_game/v1", "unknown game schema")
            for field in DISCARDED:
                value.pop(field, None)
        return value

    class SourceBoundLedger(original_ledger):
        def __init__(self, context):
            super().__init__(context)
            self.add(wrapper, identity)

    a.read, a.Ledger = projected_read, SourceBoundLedger
    return {
        "wrapper_sha256": identity,
        "analyzer_sha256": SOURCE_SHA256,
        "projection": sorted(DISCARDED),
        "full_file_hashing": True,
    }


def main():
    api = a.context()
    provenance = install(api)
    result = a.report(api)
    print(
        json.dumps(
            {
                "status": result["status"],
                "schema": result["schema"],
                "coverage": result["coverage"],
                **provenance,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
