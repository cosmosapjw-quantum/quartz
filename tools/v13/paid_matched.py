"""Post-hoc matched horizon check. Keep each position, evaluator and RNG seed fixed."""

from pathlib import Path
import json
import sys
from collections import Counter
from . import paid_leaf as p, paid_burst as b
from .dev_replay import DEV, require, digest


def record(sess, pool, listener, lane, size, model, log, smoke):
    count = 0
    for r in p.inputs(size, lane):
        if r["i"] < 192:
            continue
        order = (1, 0) if r["i"] % 2 == 0 else (0, 1)
        rows = {
            c: p.play(sess, pool, listener, lane, r, lambda _, c=c: dict(buy=bool(c)))
            for c in order
        }
        p.pair(rows[0], rows[1])
        count += int(rows[1]["buy"])
        p.t.log(log, dict(i=r["i"], rows=[rows[0], rows[1]]))
    return dict(arrivals=64, offers=count)


def analyze(dest):
    meta = json.loads((dest / "manifest.json").read_text())
    old = p.ROOT / "burst/records"
    short = json.loads((old / "manifest.json").read_text())
    require(meta["panel"] == short["panel"] == digest(p.PANEL[8]), "panel")
    results = {}
    for model in p.MODELS:
        lags = Counter()
        lanes = {}
        all_cases = []
        for lane in p.LANES:
            fn = model + "-" + lane + ".jsonl"
            for root, a in [(dest, meta), (old, short)]:
                require(
                    digest(root / fn) == a["models"][model]["lanes"][lane]["raw"],
                    "binding",
                )
            cases = [
                z
                for z in map(json.loads, p.PANEL[8].read_text().splitlines())
                if z["lane"] == lane
            ][192:]
            counts = Counter()
            with (old / fn).open() as x, (dest / fn).open() as y:
                for i, (c, early, late) in enumerate(
                    zip(cases, map(json.loads, x), map(json.loads, y), strict=True), 192
                ):
                    require(i == early["i"] == late["i"], "history")
                    a, g, w = early["rows"]
                    base_long, m = late["rows"]
                    b.audit(early["rows"])
                    p.pair(base_long, m)
                    require(a["keys"] == base_long["keys"], "common input")
                    if g["offer"]:
                        require(
                            g["offer"] == m["offer"] and g["keys"] == m["keys"],
                            "prefix or leaf changed",
                        )
                    vals = dict(zip(c["legal"], c["values"], strict=True))
                    z = []
                    for k, t in zip(
                        ("cpu48", "gpu48", "batch48", "cpu160", "gpu160"),
                        [a, g, w, base_long, m],
                        strict=True,
                    ):
                        loss = max(vals.values()) - vals[t["actual"]["chosen_idx"]]
                        counts[k] += loss
                        z.append(loss)
                    counts["same_offer"] += int(bool(g["offer"]))
                    counts["late_only"] += int(bool(m["offer"]) and not g["offer"])
                    counts["cpu_sims"] += (
                        base_long["actual"]["sims_total"] - a["actual"]["sims_total"]
                    )
                    counts["extra_cpu_better"] += int(z[3] < z[0])
                    counts["extra_cpu_worse"] += int(z[3] > z[0])
                    require(
                        base_long["actual"]["sims_total"] >= a["actual"]["sims_total"],
                        "length",
                    )
                    lags[(z[0] - z[1], z[3] - z[4])] += 1
                    all_cases.append(
                        dict(lane=lane, i=i, loss=z, same=bool(g["offer"]))
                    )
            lanes[lane] = dict(counts)
        require(len(all_cases) == 320, "cases")
        totals = dict(sum((Counter(z) for z in lanes.values()), Counter()))
        for key in lanes[p.LANES[0]]:
            totals.setdefault(key, 0)
        results[model] = dict(
            lanes=lanes,
            total=totals,
            paired_gain=[[a, b, n] for (a, b), n in sorted(lags.items())],
            nonzero=[z for z in all_cases if len(set(z["loss"])) > 1],
        )
        print(model, totals, results[model]["paired_gain"])
    return dict(
        **DEV, post_hoc=True, source=digest(Path(__file__)), meta=meta, results=results
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if not (path / "manifest.json").exists():
        p.run(path, 8, p.MODELS, record)
    (path.parent / "matched.json").write_text(
        json.dumps(analyze(path), indent=2) + "\n"
    )
