"""Independent ledger checks for paired GPU transposition-table allocation experiments."""

import json
from collections import Counter
from pathlib import Path
import sys

from . import paid_memgpu as g
from . import dev_replay as d
from .jan_latency import stats


def meter(w):
    d.require(
        w["variant"] == "native"
        and w["uniform_rows"] == 0
        and w["real_rows"] > 0
        and w["real_rows"]
        == w["offered"]
        == sum(w["requests"])
        == sum(x for x, _ in w["graphs"])
        and w["slots"] == sum(y for _, y in w["graphs"])
        and all(0 < x <= y and y in (1, 12, 48) for x, y in w["graphs"]),
        "meter",
    )


def check_group(rows):
    d.require(
        len(rows) == 4
        and len(
            {
                tuple(r[k] for k in ("model", "lane", "arm", "j", "phase", "clock"))
                for r in rows
            }
        )
        == 1,
        "group",
    )
    d.require(
        [r["slot"] for r in rows] == [0, 1, 2, 3]
        and [r["server"] for r in rows] in ([0, 1, 1, 0], [1, 0, 0, 1])
        and len({r["server"] ^ r["version"] for r in rows}) == 1,
        "role assignment",
    )


def summarize(rows):
    replies = [r["response"] for r in rows]
    return dict(
        n=len(rows),
        rtt_ns=stats([r["rtt_ns"] for r in rows]),
        over=sum(r["rtt_ns"] > 8000000 for r in rows),
        server_over=sum(r["request_wall_ms"] > 8 for r in replies),
        search_over=sum(r["wall_ms"] > 8 for r in replies),
        late_drop=sum(r["late_dropped"] for r in replies),
        worker_skips=sum(r["skips"] for r in rows),
        simulations=sum(r["sims_total"] for r in replies),
        gpu_blocks=sum(r["gpu_blocks"] for r in replies),
        calls=sum(len(r["work"]["requests"]) for r in rows),
        graphs=sum(len(r["work"]["graphs"]) for r in rows),
        real_rows=sum(r["work"]["real_rows"] for r in rows),
        slots=sum(r["work"]["slots"] for r in rows),
    )


def disagreement(rows):
    """Within-version replicates versus all four cross comparisons per ABBA group."""
    n = len(rows) // 4
    d.require(n > 0 and 4 * n == len(rows), "group count")
    within = [0, 0]
    cross = 0
    for i in range(0, len(rows), 4):
        choices = [[], []]
        for r in rows[i : i + 4]:
            choices[r["version"]].append(r["response"]["chosen_idx"])
        for k, actions in enumerate(choices):
            d.require(len(actions) == 2, "replicates")
            within[k] += actions[0] != actions[1]
        cross += sum(x != y for x in choices[0] for y in choices[1])
    return dict(
        groups=n, within=within, cross=cross, excess=(cross / 4 - sum(within) / 2) / n
    )


def compare(rows):
    d.require(len(rows) % 4 == 0, "length")
    pairs = 0
    changed = 0
    for i in range(0, len(rows), 4):
        grp = rows[i : i + 4]
        check_group(grp)
        for lft, rgt in [(grp[0], grp[1]), (grp[2], grp[3])]:
            pairs += 1
            a = lft["response"]
            b = rgt["response"]
            if lft["clock"] == "virtual":
                d.require(
                    lft["work"] == rgt["work"]
                    and lft["skips"] == rgt["skips"] == 0
                    and set(a) == set(b)
                    and all(
                        a[k] == b[k]
                        for k in set(a) - {"prefetch0_ms", "wall_ms", "request_wall_ms"}
                    ),
                    "virtual drift",
                )
            changed += a["chosen_idx"] != b["chosen_idx"]
    return dict(
        pairs=pairs,
        different_action=changed,
        posthoc_disagreement=disagreement(rows),
        before=summarize([r for r in rows if r["version"] == 0]),
        after=summarize([r for r in rows if r["version"] == 1]),
    )


def audit(root):
    result = json.loads((root / "manifest.json").read_text())
    raw = root / "moves.jsonl"
    d.require(
        result["source"] == d.digest(Path(g.__file__))
        and result["binaries"] == g.BINS
        and result["fixture"] == g.KEYS
        and result["raw"] == d.digest(raw)
        and all(result[k] == v for k, v in d.DEV.items()),
        "provenance",
    )
    requests = g.fixtures()
    assets = d.load_assets()
    data = list(map(json.loads, raw.read_text().splitlines()))
    coverage = Counter()
    for r in data:
        key = (r["model"], r["lane"], r["arm"], r["j"])
        req = requests[key]
        if r["clock"] == "virtual":
            req = d.request(
                r["lane"], req["moves"], r["arm"], req["seed"], True, "virtual"
            )
        d.require(
            r["request"] == req
            and r["clock"] in ("wall", "virtual")
            and r["phase"] in (0, 1)
            and r["version"] in (0, 1)
            and r["rtt_ns"] > 0,
            "request",
        )
        d.verify(
            req,
            r["response"],
            assets["models"][d.MODELS[r["model"]]],
            assets["observers"][f"obs_lofgo_no_{d.GAMES[r['lane']]}_plastic_ctm.bin"],
        )
        meter(r["work"])
        coverage[key, r["clock"], r["server"], r["version"]] += 1
    d.require(
        len(coverage) == 144 * 2 * 2 * 2 and set(coverage.values()) == {2}, "coverage"
    )
    result.update(
        audit=d.digest(Path(__file__)),
        requests=len(data),
        histories=len({(r["lane"], tuple(r["request"]["moves"])) for r in data}),
        grouped_only=True,
    )
    for clock in ("virtual", "wall"):
        subset = [r for r in data if r["clock"] == clock]
        result[clock] = compare(subset)
        for field in ("arm", "model", "lane", "phase"):
            result[clock]["by_" + field] = {
                str(x): compare([r for r in subset if r[field] == x])
                for x in sorted({r[field] for r in subset})
            }
    result["wall"]["events"] = [
        dict(
            lane=r["lane"],
            model=r["model"],
            arm=r["arm"],
            version=r["version"],
            j=r["j"],
            phase=r["phase"],
            rtt_ns=r["rtt_ns"],
            server_ms=r["response"]["request_wall_ms"],
            search_ms=r["response"]["wall_ms"],
        )
        for r in data
        if r["clock"] == "wall" and r["rtt_ns"] > 8000000
    ]
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
