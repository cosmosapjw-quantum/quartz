"""Post-hoc one-arm estimator on coin records, without any endpoint controls."""

import json
from pathlib import Path

from . import online_verify as v
from .dev_replay import require, digest, DEV


def credit(b, u, short, long, value):
    require(b in (0, 1) and u in (0, 1), "pair")
    if short == long:
        return 0
    x, y = value(short), value(long)
    require(x in (-1, 0, 1) and y in (-1, 0, 1), "labels")
    return (2 * int(u) - 1) * (2 * int(b) - 1) * (y - x)


def run(model, manifest):
    file = v.ROOT / "stream/records" / (model + ".jsonl")
    require(digest(file) == manifest["models"][model]["raw"], "stream")
    entries = {}
    for case in map(json.loads, v.PANEL.read_text().splitlines()):
        entries.setdefault(case["lane"], []).append(case)
    odd = None
    n = changed = nonzero = estimate = queries = 0
    for line in file.read_text().splitlines():
        row = json.loads(line)
        data = row["rows"]["coin"]
        tick = data["ticket"]
        if tick is None:
            continue
        pre = data["prefix"]
        require(pre["sims_total"] == 48 and tick["cut"] == 0.5465531748064272, "prefix")
        entry = (
            row["k"],
            row["i"],
            tick["buy"],
            pre["chosen_idx"],
            data["actual"]["chosen_idx"],
        )
        if odd is None:
            odd = entry
            u = 1 - pre["root_value"] ** 2 >= tick["cut"]
            require(abs(1 - pre["root_value"] ** 2 - tick["score"]) < 1e-14, "score")
            continue
        b = odd[2]
        require(b != entry[2], "complement")
        lane, i, _, short, long = odd if b else entry

        def lookup(action):
            nonlocal queries
            queries += 1
            case = entries[lane][i]
            return case["values"][case["legal"].index(action)]

        diff = credit(b, u, short, long, lookup)
        estimate += diff
        nonzero += diff != 0
        changed += short != long
        odd = None
        n += 1
    require(odd is not None and n == 560 and queries == 2 * changed, "support")
    return dict(
        n=n, changed=changed, nonzero=nonzero, queries=queries, estimate=estimate
    )


if __name__ == "__main__":
    path = v.ROOT / "stream/records/manifest.json"
    manifest = json.loads(path.read_text())
    require(digest(v.PANEL) == v.PIN == manifest["panel"], "panel")
    out = dict(
        **DEV,
        post_hoc=True,
        source=digest(Path(__file__)),
        stream=digest(path),
        results={m: run(m, manifest) for m in manifest["models"]},
    )
    print(json.dumps(out, indent=2))
