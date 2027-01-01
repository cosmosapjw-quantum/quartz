"""One-sided calibration at the registered optional-work boundary. No sweep."""

from __future__ import annotations
from pathlib import Path
import json
import math
import numpy as np

from . import dev_replay as d
from . import dev_cost as c

NET = c.BUDGET_NS - c.RESERVE_NS
INPUT = (
    Path(__file__).resolve().parents[2]
    / "docs/research/quartz-v13-dev-20261230/results.json"
)


def boundary_score(row):
    c.check(row)
    elapsed = row[0]
    for prev, nxt in zip(row, row[1:]):
        if elapsed > NET:
            return 0
        slack = NET - elapsed
        if nxt > slack:
            return max(0, slack - prev + 1)
        elapsed += nxt
    return 0


def calibrate(rows):
    ordered = sorted(map(boundary_score, rows))
    k = (19 * (len(ordered) + 1) + 19) // 20
    return ordered[k - 1] if k <= len(ordered) else math.inf


def score_panel(rows, q, parent):
    d.require(0 <= q <= parent, "rank domination")
    for row in rows:
        score = boundary_score(row)
        d.require(score <= c.innovation(row), "score domination")
        n = c.prefix(row, q)
        d.require(
            c.prefix(row, parent) <= n <= c.prefix(row, 0), "nonmonotone stopping"
        )
        if row[0] <= NET and score <= q:
            d.require(sum(row[:n]) <= NET, "bad conditional implication")
    return dict(
        previous=c.evaluate(rows, 0),
        simultaneous=c.evaluate(rows, parent),
        boundary=c.evaluate(rows, q),
        boundary_score_covered=sum(boundary_score(r) <= q for r in rows),
    )


def restore(root):
    manifest = json.loads(INPUT.read_text())
    expected = {
        r["pairs_sha256"]: r for r in manifest["diagnostic_runs"] if r["mode"] == "gpu"
    }
    found = {}
    for path in root.glob("dev-gpu-*/pairs.jsonl"):
        key = d.digest(path)
        if key not in expected:
            continue
        logs = {p.name: d.digest(p) for p in path.parent.glob("*.blocks")}
        d.require(d.fingerprint(logs) == expected[key]["blocks_sha256"], "block digest")
        rows = []
        for r in map(json.loads, path.read_text().splitlines()):
            if not (
                r["model"] == "Gen2-174"
                and r["clock"] == "virtual"
                and r["arm"] == d.A
                and r["slot"] < 2
            ):
                continue
            name = f"Gen2-174-{r['lane']}-{r['server']}.blocks"
            b = json.loads((path.parent / name).read_text().splitlines()[r["line"]])
            d.require(len(b) == r["response"]["blocks"] == 10, "incomplete replay")
            rows.append([z["cost_ns"] for z in b[:8]])
        d.require(len(rows) == 36, "unbalanced input")
        found[key] = rows
    d.require(len(found) == len(expected) == 5, "missing prior run")
    return found, expected


def run():
    meta = c.historical(d.ARCHIVE)
    with np.load(d.ARCHIVE, allow_pickle=False) as data:
        rows = np.rint(1000 * data["block_us"]).astype(np.int64).tolist()
    q, parent = calibrate(rows[:36]), meta["margin_ns"]
    panels, manifest = restore(d.OUT)
    replay = {}
    for key, held in panels.items():
        r = score_panel(held, q, parent)
        baseline = manifest[key]["fresh_shadow"]
        d.require(
            r["previous"] == baseline["previous"]
            and r["simultaneous"] == baseline["rank"],
            "parent reproduction failed",
        )
        replay[key] = r
    return dict(
        **d.DEV,
        status="SHADOW_ONLY",
        unit="ns",
        source=d.digest(Path(__file__)),
        prior=d.digest(INPUT),
        archive=c.M02_SHA,
        boundary_ns=q,
        parent_ns=parent,
        calibration=score_panel(rows[:36], q, parent),
        historical_gen2=score_panel(rows[36:], q, parent),
        replay=replay,
    )


if __name__ == "__main__":
    out = d.OUT / "p01/boundary"
    out.mkdir(parents=True, exist_ok=True)
    r = run()
    with (out / "boundary.json").open("x") as f:
        f.write(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(r["boundary_ns"], r["parent_ns"])
    for name, item in [
        ("cal", r["calibration"]),
        ("prior", r["historical_gen2"]),
        *r["replay"].items(),
    ]:
        print(
            name[:9],
            [
                (
                    item[k]["over_budget_prefixes"],
                    item[k]["feasible_blocks_forgone"],
                    item[k]["pinball95_ns"],
                )
                for k in ("previous", "simultaneous", "boundary")
            ],
        )
