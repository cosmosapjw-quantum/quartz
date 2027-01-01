"""Exact price intervals and shadow-policy controls from public summaries."""

from fractions import Fraction as F
from pathlib import Path
import json

from .dev_replay import require

DATA = Path(__file__).resolve().parents[2] / "docs/research/quartz-20270101"


def compare(s, g):
    z = g["totals"]["centered"]
    b, loss = z["bought"], z["regret"]
    n = g["totals"]["long"]["bought"]
    q = n // 2
    require(n == 640 and q < b < n, "interior budget")
    complete = g["totals"]["long"]["regret"]
    lower = F(loss - complete, n - b)
    upper = F(g["totals"]["short"]["regret"] - loss, b)
    refs = {}
    for k, w in s["totals"].items():
        a = w["total"]
        price = F(a - loss, b - q)
        upper = min(upper, price)
        expected = F(a) - F((b - q) * (a - complete), n - q)
        matched = F(a)
        counts = 0
        for lane, r in s["lanes"].items():
            x = g["lanes"][lane]["results"]
            u = x["centered"]["bought"]
            masks = s["masks"][k][lane]
            paid = sum(masks)
            require(
                paid == 64
                and len(masks) == 128
                and paid <= u <= 128
                and r["long"] == x["long"]["regret"],
                "support",
            )
            counts += u
            matched -= F((u - paid) * (r["regret"][k] - r["long"]), 128 - paid)
        require(counts == b and z["sims"] == 22144 + 128 * b, "cost")
        refs[k] = dict(total=str(expected), by_lane=str(matched), ceiling=str(price))
    return dict(
        lower=str(lower), upper=str(upper), nonempty=lower < upper, references=refs
    )


def compute():
    seq, obs = (
        json.loads((DATA / (name + ".json")).read_text())["runs"]
        for name in ("STREAM", "GAIN")
    )
    return {m: compare(s, obs[m]) for m, s in seq.items()}


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2))
