"""Fixed assignment test on held-out game families with exact values."""

import json
from pathlib import Path
import numpy as np
from . import fusion_value as v
from . import deep_capture as cap
from .dev_replay import require, digest, fingerprint, DEV, encode
from .fusion_ablation import run
from .deep_capture import BASE, LANES

A = "923ee4cb87838e12ac842e4b7aacbe604875d5b90b49f19eea2932ec5bcc7731"


def score(row, move):
    q = dict(zip(row["legal"], row["values"], strict=True))
    require(
        len(q) == len(row["legal"]) and move in q and set(q.values()) <= {-1, 0, 1},
        "wrong oracle",
    )
    return max(q.values()) - q[move]


def eligible(prefix):
    return prefix["blocks"] == 2 and prefix["sims_total"] == 32


def stats(r):
    return [(r[k]["blocks"], r[k]["sims_total"]) for k in ("short", "long")] == [
        (2, 32),
        (10, 160),
    ]


def load(folder, sha, model):
    files = [
        p
        for p in (BASE / folder).glob("*/manifest.json")
        if json.loads(p.read_text())["raw"] == sha
    ]
    require(len(files) == 1, "ambiguous trace")
    m = json.loads(files[0].read_text())
    p = files[0].with_name("data.jsonl")
    require(
        digest(p) == sha
        and m["panel"] == cap.EXPECTED
        and m["source"] == digest(Path(cap.__file__))
        and m["model"] == model
        and m["binary"] == cap.d.BINARY,
        "provenance",
    )
    lanes = {k: [] for k in LANES}
    for z, r in zip(
        cap.cases(), map(json.loads, p.read_text().splitlines()), strict=True
    ):
        lane = z["lane"]
        require(
            r["root"] == fingerprint([lane, z["moves"]])
            and r["lane"] == lane
            and r["i"] == len(lanes[lane]),
            "alignment",
        )
        a, b = [score(z, r[k]["chosen_idx"]) for k in ("short", "long")]
        require(a == b or v.changed(r), "gain without change")
        require(
            eligible(r["short"]) == stats(r), "mismatched cost or missing long response"
        )
        lanes[lane].append(
            dict(**z, **{k: w for k, w in r.items() if k != "lane"}, a=a, b=b)
        )
    return lanes, m


def group(rows):
    x = np.stack([v.features(r) for r in rows])
    a, b, y = np.array([(r["a"], r["b"], v.changed(r)) for r in rows]).T.reshape(
        3, -1, 2
    )
    return x, a, b, y


def margin(r):
    q = sorted([f for _, f in r["short"]["visit_probs"]] + [0], reverse=True)
    return q[1] - q[0]


def loss(a, b, j):
    return a.sum(1) - (a - b)[np.arange(len(j)), j]


def transfer(rows, cal):
    full = [r for r in rows if eligible(r["short"])]
    active = full[: len(full) // 2 * 2]
    x, a, b, y = group(active)
    p = np.array([cal.forecast(t) for t in x]).reshape(-1, 2, 28)
    c = np.array([cal.changed[v.pair(t)] for t in x])
    mu = ((c @ np.arange(-2, 3)) / c.sum(2)).reshape(-1, 2, 28)
    marg = np.array(list(map(margin, active))).reshape(-1, 2)
    chosen = {
        "first": np.zeros(len(a), dtype=int),
        "margin": marg.argmax(1),
        "oracle": (a - b).argmax(1),
    }
    for name, t in (("flip", np.ones_like(mu)), ("value", mu)):
        chosen[name] = run(p, t, y, "reopen")[0]
    costs = {key: loss(a, b, j) for key, j in chosen.items()}
    change = costs["flip"] - costs["value"]
    return dict(
        n=len(rows),
        eligible=len(full),
        paired=len(active),
        sims=int(224 * len(a)),
        gpu_blocks={
            key: int(
                sum(r["short"]["gpu_blocks"] for r in active)
                + sum(
                    active[2 * i + j]["long"]["gpu_blocks"] for i, j in enumerate(pick)
                )
            )
            for key, pick in chosen.items()
        },
        short=int(a.sum()),
        long=int(b.sum()),
        flip_count=int(y.sum()),
        improved=int((a > b).sum()),
        harmed=int((a < b).sum()),
        regret={k: int(z.sum()) for k, z in costs.items()},
        win_tie_loss=[int((np.sign(change) == k).sum()) for k in (1, 0, -1)],
        decisions={k: q.tolist() for k, q in chosen.items()},
    )


def main():
    q = json.loads((v.DOC / "value.json").read_text())
    cal = v.streams(v.INPUT)["tictactoe"][::2]
    require([r["i"] for r in cal] == q["calibration"], "calibration")
    bank = v.Gain()
    for r in cal:
        bank.release(v.features(r), v.changed(r), v.delta(r))
    lanes, m = load("p1a", A, "Gen2-174")
    result = {k: transfer(w, bank) for k, w in lanes.items()}
    oracle = json.loads((cap.PANEL.parent / "origin.json").read_text())
    require(
        oracle["oracle"] == digest(Path(__file__).with_name("deep_end.rs"))
        and oracle["builder"] == digest(Path(__file__).with_name("deep_panel.py")),
        "solver",
    )
    out = dict(
        **DEV,
        source=digest(Path(__file__)),
        capture=m,
        oracle=oracle,
        calibration=fingerprint(q["calibration"]),
        base=v.RAW,
        lanes=result,
    )
    (BASE / "p1b/transfer.json").write_text(encode(out) + chr(10))
    for k, w in result.items():
        print(k, {a: b for a, b in w.items() if a not in ("decisions", "gpu_blocks")})


if __name__ == "__main__":
    main()
