"""Post-hoc full crossing on the frozen decision ledger. No parameter selection."""

from pathlib import Path
import json
import tempfile
import numpy as np
from . import fusion_value as v

MODES = ("uniform", "likelihood", "reopen")
SRC = v.d.OUT / "fusion/value/tmp9xzf1bx4/tickets.jsonl"


def run(p, mu, y, mode):
    v.d.require(
        mode in MODES
        and p.shape == mu.shape
        and p.shape[1:] == (2, 28)
        and p.shape[:2] == y.shape
        and np.all((p > 0) & (p < 1)),
        "bad inputs",
    )
    w = np.full(28, 1 / 28)
    history = []
    selected = []
    for t in range(len(p)):
        if t >= 2 and mode != "uniform":
            h = t - 2
            j = selected[h]
            w = w * (p[h, j] if y[h, j] else 1 - p[h, j])
            w = w / w.sum()
            if mode == "reopen":
                w = v.share(w, h + 1)
        history.append(w)
        s = [w @ (a * b) for a, b in zip(p[t], mu[t], strict=True)]
        selected.append(int(s[1] > s[0]))
    return np.array(selected), np.array(history)


def main():
    report = json.loads((v.DOC / "value.json").read_text())
    v.d.require(v.d.digest(SRC) == report["tickets"], "different trace")
    nn, model = v.lookup()
    v.d.require(model == report["model"], "different observer")
    bank = v.Gain()
    cal = v.streams(v.INPUT)["tictactoe"][::2]
    v.d.require([r["i"] for r in cal] == report["calibration"], "different calibration")
    for r in cal:
        bank.release(v.features(r), v.changed(r), v.delta(r))
    lines = iter(map(json.loads, SRC.read_text().splitlines()))
    cases = {}
    for k in range(8):
        rows = []
        decisions = []
        for i in range(42):
            a, b = next(lines), next(lines)
            v.d.require(
                a["t"] == b["t"] == 2 * i and a["k"] == b["k"] == k and "long" not in a,
                "ordering",
            )
            rows.extend(
                dict(r, long=z) for r, z in zip(a["short"], b["long"], strict=True)
            )
            decisions.append(a["tickets"])
        v.d.require([r["i"] for r in rows] == report["evaluation"], "different eval")
        x = list(map(v.features, rows))
        kt = np.array([bank.forecast(z) for z in x])
        neural = nn[[v.index(z) for z in x]]
        counts = np.array([bank.changed[v.pair(z)] for z in x])
        mu = (counts @ np.arange(-2, 3)) / counts.sum(2)
        flip = np.array(list(map(v.changed, rows))).reshape(42, 2)
        g = np.array(list(map(v.delta, rows))).reshape(42, 2)
        ref = report["results"][k]["regret"]
        for name, p in (("pair", kt), ("neural", neural)):
            for goal, c in (("flip", np.ones_like(mu)), ("value", mu)):
                for mode in MODES:
                    pick, _ = run(
                        p.reshape(42, 2, 28), c.reshape(42, 2, 28), flip, mode
                    )
                    tag = name + "_" + goal
                    total = int(ref["all_short"] - g[np.arange(42), pick].sum())
                    if mode == "reopen" and tag in ref:
                        v.d.require(
                            total == ref[tag]
                            and all(
                                d[tag]["j"] == j
                                for d, j in zip(decisions, pick, strict=True)
                            ),
                            "frozen decision drift",
                        )
                    cases.setdefault(tag + "_" + mode, []).append(
                        dict(regret=total, chosen=pick.tolist())
                    )
    v.d.require(next(lines, None) is None, "trailing records")
    totals = {key: sum(u["regret"] for u in cases[key]) for key in cases}
    out = Path(tempfile.mkdtemp(dir=v.d.OUT / "fusion/ablation"))
    print(out, totals)
    data = dict(
        **v.d.DEV,
        source=v.d.digest(Path(__file__)),
        tickets=report["tickets"],
        model=model,
        post_hoc=True,
        totals=totals,
        results=cases,
    )
    (out / "ablation.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
