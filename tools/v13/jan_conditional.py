"""Conditional reference distributions on the frozen eight-empty replay."""

from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path
import json

from .dev_replay import DEV, require, digest

DATA = Path(__file__).resolve().parents[2] / "docs/research/quartz-20270101"


def law(hist, b):
    """Count subsets by total signed gain, without replacement."""
    n = sum(hist.values())
    require(0 <= b <= n and all(v >= 0 for v in hist.values()), "invalid budget")
    dp = {(0, 0): 1}
    for x, h in sorted(hist.items(), key=lambda item: item[1]):
        nd = Counter()
        for (k, g), w in dp.items():
            for j in range(min(b - k, h) + 1):
                nd[k + j, g + x * j] += w * comb(h, j)
        dp = nd
    out = Counter({g: w for (k, g), w in dp.items() if k == b})
    require(sum(out.values()) == comb(n, b), "subset count")
    require(
        sum(g * w for g, w in out.items()) * n
        == comb(n, b) * b * sum(g * v for g, v in hist.items()),
        "first moment",
    )
    return out


def compare(s, g, method):
    combined = {0: 1}
    short = actual = budget = delta = n = 0
    expected = Fraction(0)
    by_lane = {}
    fixed = method in s["totals"]
    for k, r in s["lanes"].items():
        c = g["lanes"][k]["results"]
        hist = dict(r["signed_gain"])
        size = sum(hist.values())
        require(size == 128 and not r["automatic_loss"], "population")
        profit = sum(v * x for x, v in hist.items())
        require(r["short"] - r["long"] == profit, "orientation")
        b = sum(s["masks"][method][k]) if fixed else c[method]["bought"]
        a = r["regret"][method] if fixed else c[method]["regret"]
        local = law(hist, b)
        require(local[r["short"] - a] > 0, "unsupported observation")
        mean = Fraction(b * profit, size)
        by_lane[k] = float(r["short"] - a - mean)
        conv = Counter()
        for x, wx in combined.items():
            for y, wy in local.items():
                conv[x + y] += wx * wy
        combined = conv
        short += r["short"]
        actual += a
        n += size
        delta += profit
        budget += b
        expected += mean
    global_mean = Fraction(delta * budget, n)
    gain = short - actual
    fitted = s["work"][method] if fixed else g["totals"][method]
    require(22144 + 128 * budget == fitted["sims"], "matched simulations")
    mass = sum(combined.values())
    count = sum(w for v, w in combined.items() if v >= gain)
    return dict(
        bought=budget,
        regret=actual,
        expected_regret=float(short - expected),
        within=float(gain - expected),
        between=float(expected - global_mean),
        vs_global=float(gain - global_mean),
        per_lane=by_lane,
        tail=float(Fraction(count, mass)),
        at_least=str(count),
        subsets=str(mass),
        min_regret=short - max(combined),
        max_regret=short - min(combined),
    )


def compute():
    paths = [DATA / f"{name}.json" for name in ("STREAM", "GAIN")]
    seq, obs = (json.loads(p.read_text())["runs"] for p in paths)
    require(set(seq) == set(obs) == {"Gen2-174", "Combo171"}, "models")
    out = {}
    for m, s in seq.items():
        g = obs[m]
        require(not (set(s["totals"]) & set(g["totals"])), "method collision")
        out[m] = {k: compare(s, g, k) for k in (*s["totals"], *g["totals"])}
    return dict(
        **DEV, post_hoc=True, inputs={p.name: digest(p) for p in paths}, results=out
    )


if __name__ == "__main__":
    print(json.dumps(compute(), ensure_ascii=False, indent=2))
