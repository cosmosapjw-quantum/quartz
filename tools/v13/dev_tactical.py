"""Repeat a fixed hard-deadline case and audit the two return-game decisions."""

from collections import Counter
from contextlib import closing
import gzip
import json
from pathlib import Path
import sys

from . import dev_replay as d
from .dev_veto import loss_witness

ROOT = [109, 110, 0, 111, 2, 112, 4, 113]
DATA = Path(__file__).resolve().parents[2] / "docs/research/quartz-v13-dev-20261230"


def wins(stones, move):
    x, y = divmod(move, 15)
    for a, b in ((0, 1), (1, 0), (1, 1), (1, -1)):
        n = 1
        for s in (-1, 1):
            i, j = x + s * a, y + s * b
            while 0 <= i < 15 and 0 <= j < 15 and i * 15 + j in stones:
                n += 1
                i, j = i + s * a, j + s * b
        if n >= 5:
            return True
    return False


def oracle():
    free = set(range(225)).difference(ROOT)
    black, white = set(ROOT[::2]), set(ROOT[1::2])
    d.require(not any(wins(black, a) for a in free), "own immediate win")
    losses = {a: sorted(r for r in free - {a} if wins(white, r)) for a in free}
    safe = sorted(a for a, rs in losses.items() if not rs)
    d.require(safe == [114] and len(losses) == 217, "wrong position")
    return dict(safe=safe, legal=len(losses), reply_pairs=len(free) * (len(free) - 1))


def probe(binary):
    rows = []
    with closing(d.PersistentServerV13(binary)) as srv:
        for _ in range(10):
            for clock in ("wall", "virtual"):
                req = d.request("gomoku15", ROOT, d.A, 173, False, "virtual")
                if clock == "wall":
                    del req["virtual_clock_blocks"], req["virtual_clock_step_ns"]
                    req["hard_budget"] = True
                r = srv.send(req)
                z = r["response"]
                d.require(
                    z["clock"] == clock
                    and z["budget_scope"] == "search"
                    and z["budget_us"] == 8000
                    and z["evaluator_kind"] == "none_seeded_rollout"
                    and z["chosen_idx"] in set(range(225)) - set(ROOT),
                    "request drift",
                )
                rows.append(
                    dict(
                        rtt_ns=r["rtt_ns"],
                        **{
                            k: z[k]
                            for k in (
                                "clock",
                                "blocks",
                                "deadline_miss",
                                "wall_ms",
                                "block0_ms",
                                "chosen_idx",
                            )
                        },
                    )
                )
    return dict(sha256=d.digest(binary), rows=rows)


def returned(panel, moves):
    from .l02_architectures import PlanesEncoder

    meta = json.loads((DATA / "return.json").read_text())
    d.require(
        d.digest(d.BIN) == meta["binary"] == d.BINARY
        and d.digest(panel / "panel.json") == meta["panel"]
        and d.digest(moves) == meta["moves_sha256"],
        "return provenance",
    )
    d.require(
        d.digest(panel / "inputs.json")
        == json.loads((panel / "panel.json").read_text())["files"]["inputs.json"],
        "opening",
    )
    lane = "gomoku15_omok"
    start = json.loads((panel / "inputs.json").read_text())["eval"][lane][0]["indices"]
    histories, cases = {}, []
    with closing(PlanesEncoder(d.BIN)) as enc, gzip.open(moves, "rt") as f:

        def read(h):
            return enc.read(lane, h)

        for row in map(json.loads, f):
            if row["lane"] != lane:
                continue
            key = row["seed"], row["q_seat"]
            hist = histories.setdefault(key, list(start))
            z = row["response"]
            a, support = z["chosen_idx"], dict(z["visit_probs"])
            d.require(len(hist) == row["ply"], "move order")
            if a not in support:
                p = row["player"]
                root = read(hist)
                d.require(
                    p == root["player"]
                    and a in root["legal"]
                    and support
                    and set(support) <= set(root["legal"]),
                    "root mismatch",
                )
                cases.append(
                    dict(
                        seed=key[0],
                        seat=key[1],
                        ply=len(hist),
                        source=row["model_source"],
                        action=a,
                        executed=loss_witness(read, hist, p, a),
                        visited={i: loss_witness(read, hist, p, i) for i in support},
                    )
                )
            hist.append(a)
    d.require(len(histories) == 6 and len(cases) == 2, "return coverage")
    return dict(cases=cases, input=meta["moves_sha256"])


def tests(folder, prefix):
    counts = Counter()
    for i in range(1, 11):
        s = (folder / f"{prefix}.{i}.log").read_text()
        if "test result: ok. 1 passed" in s:
            counts["success"] += 1
        elif "must find unique safe block" in s and "left: 1" in s:
            counts["wrong_action"] += 1
        elif "unique forced defense must be detected" in s:
            counts["sieve_failed"] += 1
        else:
            raise ValueError("unclassified test result")
    return dict(
        counts=dict(counts), sha256=(folder / f"{prefix}.sha").read_text().split()[0]
    )


if __name__ == "__main__":
    folder, panel, moves = map(Path, sys.argv[1:])
    report = dict(
        **d.DEV,
        rule=oracle(),
        returned=returned(panel, moves),
        repeats={
            p: tests(folder, p)
            for p in ("before", "optimized", "debug.after", "release.after")
        },
    )
    report["server"] = {
        k: probe(binary)
        for k, binary in {
            "frozen": d.BIN,
            "before_debug": folder / "debug-prev",
            "before_release": folder / "release-prev",
            "after_debug": d.OUT / "build/debug/mcts_demo",
            "after_release": d.BUILT,
        }.items()
    }
    with (folder / "tactical.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
