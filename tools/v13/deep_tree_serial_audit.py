"""Independent score, censoring, budget and end-of-stream audit for P1-E2."""

import json
import hashlib
import statistics
from collections import defaultdict, Counter
from pathlib import Path
import sys
from .deep_tree_verify import regret, rows, FIELDS


def read(path, key):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == key
    return list(map(json.loads, raw.splitlines()))


def check(folder, reference):
    out = json.loads((folder / "online.json").read_text())
    prev = json.loads((reference / "tree.json").read_text())
    assert out["reference"] == prev["frozen"] and out["binary"] == prev["binary"]
    for key in [
        "calibration",
        "evaluation",
        "source",
        "kernel",
        "base",
        "observer",
        "checkpoint",
        "input",
        "relation_model",
        "device",
    ]:
        assert out[key if key != "source" else "probe"] == prev[key]
    control = read(reference / "frozen.jsonl", out["reference"])
    live = read(folder / "serial.jsonl", out["serial"])
    assert len(control) == 336 and len(live) == 8064
    data = {}
    for x, y in zip(live[::2], live[1::2], strict=True):
        k, i, m = key = tuple(x["tag"])
        assert key not in data and x["tag"] == y["tag"] and "actual" not in x
        data[key] = (x, y)
    total = Counter()
    cost = defaultdict(Counter)
    bounds = defaultdict(list)
    tails = defaultdict(list)
    forced_gain = Counter()
    by_orbit = defaultdict(Counter)
    timing = defaultdict(list)
    for k in range(8):
        episode = out["results"][k]
        assert episode["k"] == k
        score = Counter()
        diffs = []
        samples = []
        for i in range(84):
            rec = control[42 * k + i // 2]
            assert rec["tag"] == [k, i // 2]
            a, b, row = [rec[q][i % 2] for q in ("short", "long", "rows")]
            samples.append((a, b, row))
            loss, after = [regret(row["moves"], z["chosen_idx"]) for z in (a, b)]
            score.update(all_short=loss, all_long=after)
            diffs.append(loss - after)
        score["oracle"] = score["all_short"] - sum(sorted(diffs, reverse=True)[:42])
        for m in out["work"]:
            picks = []
            forced = []
            for i, (a, b, row) in enumerate(samples):
                x, y = data[k, i, m]
                p = x["prefix"]
                assert p["seed"] == row["seed"] and all(p[q] == a[q] for q in FIELDS)
                w = x["ticket"]
                n = 84 - i
                left = 42 - sum(picks)
                assert w["i"] == i and w["b"] == left and 0 <= left <= n
                assert w["observed"] == sum(picks[: max(0, 2 * (i // 2 - 1))])
                if left in (0, n):
                    forced.append(i)
                    assert w["cutoff"] is None and w["forced"]
                    needed = left == n
                    forced_gain[m] += int(needed) * diffs[i]
                else:
                    s, c = w["score"], w["cutoff"]
                    needed = s > c or (s == c and left * 2 >= n)
                    assert not w["forced"]
                assert needed == w["buy"]
                picks.append(int(needed))
                r = y["actual"]
                z = b if needed else a
                assert all(r[q] == z[q] for q in FIELDS) and r["work"] == z["work"]
                loss = regret(row["moves"], r["chosen_idx"])
                score[m] += loss
                by_orbit[i][m] += loss
                num, slots, batch = rows(r)
                cost[m].update(
                    real_rows=num, slots=slots, calls=batch, sims=r["sims_total"]
                )
                timing[m].append(x["decide_ns"] / 1000)
            assert (
                sum(picks) == 42
                and picks == episode["picks"][m]
                and forced == episode["forced"][m]
            )
            assert forced == list(range(forced[0], 84))
            bounds[m].append(sum(picks))
            tails[m].append(len(forced) * (1 if picks[-1] else -1))
        assert episode["picks"]["first"] == [1, 0] * 42 and score == episode["regret"]
        total.update(score)
    assert total == out["totals"] and len(cost) == 6
    print("Lo Shu totals", dict(total))
    for m, z in out["work"].items():
        assert cost[m] == Counter(z) and z["uniform_rows"] == 0
        assert sum(map(abs, tails[m])) == out["forced"][m]
        print(
            m,
            "buys min max",
            min(bounds[m]),
            max(bounds[m]),
            "forced tail (+buy,-skip)",
            tails[m],
            "gain in forced buys",
            forced_gain[m],
            "cost",
            dict(cost[m]),
            "median decision us",
            statistics.median(timing[m]),
            "minus neural_value",
            dict(Counter(z[m] - z["neural_value"] for z in by_orbit.values())),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verify without -O")
    check(Path(sys.argv[1]), Path(sys.argv[2]))
