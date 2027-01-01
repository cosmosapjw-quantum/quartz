"""Independent exact finite contrasts, with and without each game family."""

from collections import defaultdict
from fractions import Fraction as Q
import json
from statistics import mean
from .dev_replay import GAMES, require, digest
from .future_head import ROOT


def estimate(games):
    cells = {}
    for g in games:
        seed, lane, j, seat, m = (
            g[k] for k in ("training_seed", "lane", "rank", "q_seat", "treatment")
        )
        key = (seed, lane, j, seat, m)
        require(key not in cells, "duplicate")
        x = g["result"]
        cells[key] = (
            Q({"W": 2, "L": 0, "D": 1, "C": 0}[x], 2),
            Q({"W": 2, "L": 0, "D": 1, "C": 2}[x], 2),
        )
    modes = ["OO", "CO", "OC", "CC"]
    require(
        set(cells)
        == {
            (seed, k, j, seat, m)
            for seed in (4109201, 4109202, 4109203)
            for k in GAMES
            for j in (0, 1)
            for seat in (-1, 1)
            for m in modes
        },
        "panel",
    )
    coeff = {
        "joint": (-1, 0, 0, 1),
        "policy": (Q(-1, 2), Q(1, 2), Q(-1, 2), Q(1, 2)),
        "value": (Q(-1, 2), Q(-1, 2), Q(1, 2), Q(1, 2)),
        "interaction": (1, -1, -1, 1),
    }
    out = {}
    for contrast, coefs in coeff.items():
        rows = defaultdict(list)
        for seed, k, j, seat in sorted({i[:4] for i in cells}):
            terms = [
                (a, cells[seed, k, j, seat, m])
                for a, m in zip(coefs, modes, strict=True)
            ]
            lo = sum(min(a * x, a * y) for a, (x, y) in terms)
            hi = sum(max(a * x, a * y) for a, (x, y) in terms)
            rows[GAMES[k]].append((lo, hi))
        # Each lane has the same number of openings, seeds and seats.
        raw = {k: [mean(s) for s in zip(*v, strict=True)] for k, v in rows.items()}
        levels = {"all": None} | {x: x for x in sorted(raw)}
        out[contrast] = {}
        for level, drop in levels.items():
            diff = [
                mean(s)
                for s in zip(*(v for k, v in raw.items() if k != drop), strict=True)
            ]
            out[contrast][level] = [str(z) for z in diff]
    return out


def main():
    data = json.loads((ROOT / "HEAD.json").read_text())
    report = ROOT / "checked.json"
    require(digest(report) == data["report_digest"], "audit")
    raw = json.loads(report.read_text())["raw"]
    seq = []
    for name, z in raw.items():
        p = ROOT / (name + ".json")
        require(digest(p) == z["pair"], "record")
        seq.extend(json.loads(p.read_text())["games"])
    result = estimate(seq)
    for tag in result:
        for scope, reference in (("all", "all"), ("hex", "no_hex")):
            require(
                all(
                    abs(Q(x) - y) < 1e-14
                    for x, y in zip(
                        result[tag][scope], data["effects"][reference][tag], strict=True
                    )
                ),
                "contrast",
            )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
