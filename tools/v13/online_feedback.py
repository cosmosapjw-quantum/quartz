"""Can an evaluator recover the pair direction from the measured coin arm alone?"""

from pathlib import Path
import json
from . import online_score as a
from .dev_replay import require, DEV, digest
from .online_verify import ROOT


def signal(b, loss, baseline):
    require(b in (0, 1) and loss in range(5) and baseline in range(5), "pair")
    return 2 * (1 - 2 * b) * (loss - baseline)


def evaluate(rows):
    # Replay of the selected live arm. Both 48-prefix actions are available.
    active = [x for x in rows if x["active"]]
    estimates = []
    for i in range(0, len(active) - 1, 2):
        pair = active[i : i + 2]
        ticks = [x["live"]["coin"]["ticket"]["buy"] for x in pair]
        require(sum(ticks) == 1, "coin")
        b = ticks[0]
        total = sum(x["s"] for x in pair)
        observed = sum(
            x["t"] if paid else x["s"] for x, paid in zip(pair, ticks, strict=True)
        )
        estimates.append(
            (
                signal(b, observed, 0),
                signal(b, observed, total),
                int(pair[0]["live"]["u"]["ticket"]["buy"]),
            )
        )
    # Open counterfactuals only for validation and variance accounting.
    raw = controlled = truth = vr = vc = 0
    for i, (p, q, u) in enumerate(estimates):
        first, second = active[2 * i : 2 * i + 2]
        h = first["s"] - first["t"]
        k = second["s"] - second["t"]
        s = first["s"] + second["s"]
        factor = (2 * u - 1) / 2
        raw += p * factor
        controlled += q * factor
        truth += (h - k) * factor
        vr += (2 * s - h - k) ** 2 / 4
        vc += (h + k) ** 2 / 4
        require((signal(0, s - k, s) + signal(1, s - h, s)) / 2 == h - k, "identity")
    return dict(
        n=len(estimates),
        raw=raw,
        controlled=controlled,
        target=truth,
        variance_raw=vr,
        variance_controlled=vc,
    )


if __name__ == "__main__":
    res = {m: evaluate(a.load(m)) for m in a.c.MODELS}
    out = dict(
        **DEV,
        post_hoc=True,
        source=digest(Path(__file__)),
        score=digest(ROOT / "screen/score.json"),
        results=res,
    )
    print(json.dumps(out, indent=2))
