"""Paired spread controls at six and seven blocks on the same verified inputs."""

from pathlib import Path
import json
import sys
from . import online_verify as z, paid_retest as r, paid_leaf as p
from .dev_replay import digest, require


def record(sess, pool, listener, lane, size, model, log, smoke):
    n = 0
    for x in p.inputs(size, lane):
        i = x["i"]
        x["seed"] = 5501000 + p.LANES.index(lane) * 1000 + i
        res = {k: r.measure(sess, lane, x, k) for k in ((6, 7) if i % 2 else (7, 6))}
        left, right = res[6], res[7]
        require(
            left["work"] == right["work"] and left["keys"] == right["keys"], "drift"
        )
        a, b = left["actual"], right["actual"]
        require(
            (a["sims_total"], b["sims_total"]) in ((16, 16), (96, 112))
            and (a["sims_total"] == 96 or a == b),
            "horizon",
        )
        n += int(a["sims_total"] == 96)
        p.t.log(log, dict(i=i, seed=x["seed"], short=left, long=right))
    require(i == 255, "panel")
    return dict(eligible=n, used_binary=p.BASE, source=digest(Path(__file__)))


def main(dest):
    require(digest(z.PANEL) == z.PIN, "panel")
    live = digest(z.ROOT / "stream/records/manifest.json")
    old = p.PANEL[8]
    try:
        p.PANEL[8] = z.PANEL
        p.run(dest, 8, p.MODELS, record)
    finally:
        p.PANEL[8] = old
    report = json.loads((dest / "manifest.json").read_text())
    report["unused_probe"] = report.pop("binary")
    report.update(binary=p.BASE, live=live)
    (dest.parent / "middle.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
