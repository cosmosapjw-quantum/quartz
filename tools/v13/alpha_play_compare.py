"""Paired descriptive opening sensitivity. Reconstruct from marker scores."""

from collections import Counter
from fractions import Fraction
from statistics import mean
from pathlib import Path
from itertools import product

from . import alpha_play as run, alpha_play_plan as p, dev_replay as d
from .dev_replay import require, digest


def endpoint(score):
    return {
        "W": (1, 1),
        "D": (Fraction(1, 2), Fraction(1, 2)),
        "L": (0, 0),
        "C": (0, 1),
    }[score]


def contrast(table, lanes, left, right):
    import numpy as np

    # Preserve all initializations and seats inside the resampled opening.
    rng = np.random.default_rng(6500917)
    families = Counter(d.GAMES[k] for k in lanes)
    point = [Fraction(0), Fraction(0)]
    boot = np.zeros((10000, 2))
    signs = Counter()
    for k in lanes:
        w = Fraction(1, len(families) * families[d.GAMES[k]])
        arr = []
        for j in range(3):
            cells = []
            for s in p.SEEDS:
                sides = []
                for seat in (1, -1):

                    def resolve(arm):
                        model, gate = arm
                        mode = run.other(k) if gate == "base" else gate
                        return endpoint(table[k, j, s, seat, model, mode])

                    a, b = resolve(left), resolve(right)
                    sides.append((a[0] - b[1], a[1] - b[0]))
                pair = tuple(Fraction(sum(v), 2) for v in zip(*sides, strict=True))
                signs[
                    "positive"
                    if pair[0] > 0
                    else "negative"
                    if pair[1] < 0
                    else "tie"
                    if pair[0] == pair[1]
                    else "censored"
                ] += 1
                cells.append(pair)
            arr.append([mean(values) for values in zip(*cells, strict=True)])
        for i in (0, 1):
            point[i] += w * mean([row[i] for row in arr])
        # Percentile interval extending the two censor bounds outwards.
        boot += float(w) * np.asarray(arr, float)[
            rng.integers(0, 3, (len(boot), 3))
        ].mean(axis=1)
    return dict(
        point=list(map(float, point)),
        sensitivity=[
            np.quantile(boot[:, 0], 0.025).item(),
            np.quantile(boot[:, 1], 0.975).item(),
        ],
        pairs=dict(signs),
    )


def run_all():
    report = p.read(p.ROOT / "PLAY.json")
    design = report["design"]
    table = {}
    for k, j, s in product(d.GAMES, range(3), p.SEEDS):
        mark = run.stem(s, k, j)
        require(
            digest(mark.with_suffix(".json")) == report["raw"][mark.name]["record"],
            "marker",
        )
        z = run.read(s, k, j, d.fingerprint(design))
        for (m, g, seat), (result, turns) in zip(
            p.schedule(s, k, j), z["results"], strict=True
        ):
            require(turns > 0 and (k, j, s, seat, m, g) not in table, "game")
            table[k, j, s, seat, m, g] = result
    require(len(table) == 756, "size")
    out = {}

    def add(t, lanes, left, right, checked):
        z = contrast(table, lanes, left, right)
        require(
            max(abs(x - y) for x, y in zip(z["point"], checked, strict=True)) < 1e-12,
            "independent scores",
        )
        out[t] = z

    for group, gate, keys in [
        ("baseline", "base", tuple(d.GAMES)),
        ("proof", "proof", p.NATIVE),
        ("veto", "veto", p.NATIVE),
    ]:
        for a, b in [("PR", "CC"), ("PR", "OO"), ("CC", "OO")]:
            add(
                group + "_" + a + "-" + b,
                keys,
                (a, gate),
                (b, gate),
                report["summary"][group]["all"][a + "-" + b],
            )
    for model in p.MODELS:
        add(
            "veto-proof_" + model,
            p.NATIVE,
            (model, "veto"),
            (model, "proof"),
            report["summary"]["veto_minus_proof"][model],
        )
    obj = dict(
        **d.DEV,
        source=digest(Path(__file__)),
        play=digest(p.ROOT / "PLAY.json"),
        seed=6500917,
        draws=10000,
        description="post hoc opening sensitivity only",
        contrast=out,
    )
    path = p.ROOT / "PLAY_COMPARE.json"
    if not path.exists():
        run.commit(path, obj)
    require(obj == p.read(path), "sensitivity drift")
    print(d.encode(out))


if __name__ == "__main__":
    run_all()
