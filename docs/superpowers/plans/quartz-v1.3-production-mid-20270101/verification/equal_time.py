"""Post-publication independent verification using the 96th deadline as a common horizon."""

import json
import gzip
import sys
import hashlib
from collections import Counter
from pathlib import Path

p = Path(__file__).resolve().parents[4] / "research" / "quartz-mid-20270101"


def read(x):
    return json.loads(x.read_text())


def digest(x):
    return hashlib.sha256(x.read_bytes()).hexdigest()


def recompute(a):
    panel = read(a / "panel/positions.json")
    assert digest(a / "panel/positions.json") == read(p / "PANEL.json")["panel"]
    scores = read(p / "CPU_SCORE.json")["results"]
    results = {}
    for model, info in scores.items():
        for phase in (0, 1):
            totals = {
                mode: Counter() for mode in ("native", "pace", "U", "Uwall", "coinwall")
            }
            for lane, rows in panel.items():
                suffix = a / f"follow/cpu/{model}-{lane}.jsonl.gz"
                trace = a / f"wall/cpu/{model}-{lane}.jsonl"
                assert (
                    digest(suffix)
                    == read(p / "CPU_FOLLOW.json")["logs"][suffix.name]["raw"]
                )
                assert digest(trace) == read(p / "CPU_WALL.json")["files"][trace.name]
                with gzip.open(suffix, "rt") as f:
                    vals = {
                        (x["i"], x["first"]): (1 + rows[x["i"]]["player"] * x["winner"])
                        / 2
                        for x in map(json.loads, f)
                    }
                data = [
                    x
                    for x in map(json.loads, trace.read_text().splitlines())
                    if x["phase"] == phase
                ]
                lists = {k: [x for x in data if x["mode"] == k] for k in totals}
                horizon = 95 * 4_000_000 + 8_000_000
                assert all(len(stream) == 96 for stream in lists.values())
                done = {
                    k: sum(x["stop"] <= horizon for x in stream)
                    for k, stream in lists.items()
                }
                for mode, stream in lists.items():
                    assert [x["i"] for x in stream] == list(range(96))[:: 1 - 2 * phase]
                    assert all(
                        x["stop"] >= x["start"] >= j * 4_000_000
                        and (not j or x["start"] >= stream[j - 1]["stop"])
                        for j, x in enumerate(stream)
                    )
                    assert [x["stop"] for x in stream] == sorted(
                        x["stop"] for x in stream
                    )
                    for j, x in enumerate(stream):
                        y = vals[x["i"], x["response"]["chosen_idx"]]
                        due = x["stop"] <= j * 4_000_000 + 8_000_000
                        assert due == x["ok"]
                        totals[mode].update(
                            by_end=int(j < done[mode]),
                            matched=int(j < min(done.values())),
                            common_score=y * (j < min(done.values())),
                            timely=int(due),
                            deadline_score=y * due,
                        )
            for k, t in totals.items():
                published = info["total"][f"phase{phase}"][k]
                assert (
                    t["timely"] == published["on_time"]
                    and t["deadline_score"] == published["deadline_score"]
                )
            results[f"{model}-{phase}"] = totals
            print(
                model,
                phase,
                "matched",
                totals["U"]["matched"],
                {k: (v["by_end"], v["common_score"]) for k, v in totals.items()},
            )
    return results


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("Run without -O and give the path to the mid01 raw directory.")
    calculated = recompute(Path(sys.argv[1]))
    if json.loads(json.dumps(calculated)) != read(
        Path(__file__).with_name("equal_time.json")
    ):
        raise ValueError("replay mismatch")
    print("9,600 requests and all score totals checked")
