"""Recompute diagnostic coverage, identity and timing directly from JSONL."""

from collections import defaultdict
import json
import statistics
import sys
from pathlib import Path

from tools.release.v12_evidence import compare, require, validate

LANES = set(
    "tictactoe othello6 othello8 gravity_connect4 hex5 chess gomoku7 gomoku15_omok go9_cn".split()
)
MODES = ["warmup", "virtual", "search", "request", "control", "virtual"]


def inspect(path, checkpoint, ref, cand):
    data = defaultdict(dict)
    latency = defaultdict(list)
    for line in path.open():
        row = json.loads(line)
        pair, side = row["pair"], row["side"]
        require(side not in data[pair] and side in ("ref", "cand"), "duplicate side")
        data[pair][side] = row
        require(
            row["binary"] == {"ref": ref, "cand": cand}[side]
            and row["checkpoint"] == checkpoint,
            "wrong input",
        )
        require(
            "failure" not in row and row["client_rtt_ns"] > 0,
            "timeout or failed request",
        )
        lane = row["lane"]
        rep = int(pair.rsplit("-", 1)[1])
        require(pair == f"{lane}-{rep}" and row["mode"] == MODES[rep], "wrong mode")
        r, q = row["response"], row["request"]
        require(
            r["observer_sha256"] == row["observer"]
            and r["evaluator_sha256"] == checkpoint,
            "observer or model",
        )
        legal = dict(row["legal"])
        require(legal[r["chosen_idx"]] == [r["move"], r["move_str"]], "illegal move")
        if row["mode"] == "virtual":
            require(q["include_visit_probs"] is True, "visits disabled")
        elif row["mode"] == "control":
            require("visit_probs" not in r and r["clock"] == "virtual", "bad control")
        else:
            require(
                "visit_probs" not in r
                and q["budget_us"] == 8000
                and q["hard_budget"] is True,
                "changed wall-clock payload",
            )
            validate(
                r,
                checkpoint,
                legal,
                "wall",
                "request" if row["mode"] == "request" else "search",
            )
        latency[side + "_" + row["mode"]].append(row["client_rtt_ns"])
    require(
        set(data) == {f"{lane}-{i}" for lane in LANES for i in range(len(MODES))},
        "missing request",
    )
    for pair, sides in data.items():
        require(set(sides) == {"ref", "cand"}, "incomplete pair")
        a, b = sides["ref"], sides["cand"]
        for k in (
            "request",
            "opening",
            "observer",
            "legal",
            "rules",
            "order",
            "color",
            "ply",
        ):
            require(a[k] == b[k], "pair differs: " + k)
        if a["mode"] == "virtual":
            compare(
                [pair],
                [(pair, a["response"])],
                [(pair, b["response"])],
                checkpoint,
                {pair: dict(a["legal"])},
            )
    return {
        k: dict(
            n=len(v),
            median_ns=statistics.median(v),
            max_ns=max(v),
            over_8ms=sum(t > 8000000 for t in v),
        )
        for k, v in latency.items()
    }


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1]), *sys.argv[2:]), indent=2))
