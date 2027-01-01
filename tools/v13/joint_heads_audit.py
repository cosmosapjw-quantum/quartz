"""Recompute paid training from stored batch receipts, logits and exact endgames."""

from collections import Counter
import subprocess
import json
from math import isclose, fsum
from pathlib import Path
from statistics import mean
import sys
from .dev_replay import digest, require, fingerprint, GAMES, OUT
from . import paid_train as t


from .paid_train_audit import verify_order, ordered_values
from . import joint_heads as h, online_verify as o
from .deep_train_audit import panel_training
from .future_cost_replay import won
from .dev_replay import DEV


def prove(k, x):
    require(
        k in ("hex5", "gomoku7") and x["target"] == 1 and x["z"] == -1,
        "unexpected case",
    )
    moves = x["moves"]
    p = x["player"]
    require(p == (-1) ** len(moves), "turn")
    ours = set(moves[len(moves) % 2 :: 2])
    theirs = set(moves[(len(moves) + 1) % 2 :: 2])
    available = set(range(25 if k == "hex5" else 49)) - set(moves)
    require(available == {a for a, _, _ in x["bounds"]}, "legal")
    wins = []
    for a in available:
        first = ours | {a}
        if won(first, a, p, k == "hex5") or all(
            not won(theirs | {b}, b, -p, k == "hex5")
            and any(won(first | {c}, c, p, k == "hex5") for c in available - {a, b})
            for b in available - {a}
        ):
            wins.append(a)
    require(
        sorted(wins) == sorted(a for a, lo, hi in x["bounds"] if lo == 1)
        and bool(wins),
        "win independent",
    )
    return wins


def check_labels(path, r):
    training = panel_training()
    require(
        fingerprint(training) == r["training"]
        and digest(path / "labels.json") == r["labels"],
        "labels",
    )
    values = json.loads((path / "labels.json").read_text())
    changed = []
    n = 0
    nodes = 0
    for k, rows in values.items():
        for i, (x, g) in enumerate(zip(rows, training[k], strict=True)):
            require(
                i == x["i"]
                and g["player"] == x["player"]
                and x["z"] == g["terminal_z"]
                and [v[0] for v in x["bounds"]] == g["legal"],
                "inputs",
            )
            n += 1
            nodes += x["nodes"]
            low = max(q[1] for q in x["bounds"])
            high = max(q[2] for q in x["bounds"])
            require(x["target"] == sorted([low, high, x["z"]])[1], "projection")
            if x["target"] != x["z"]:
                changed.append(
                    dict(
                        lane=k,
                        i=i,
                        player=x["player"],
                        old=x["z"],
                        new=x["target"],
                        forced_win=prove(k, x),
                    )
                )
    require(len(changed) == 2 and n == 856, "support")
    return dict(rows=n, nodes=nodes, changed=changed)


def audit(path):
    r = json.loads((path / "TRAIN.json").read_text())
    require(h.contrast(r["fits"]) == r["effects"], "factorial")
    changes = check_labels(path, r)
    require(
        r["source"] == digest(Path(h.__file__))
        and r["trainer"] == digest(Path(t.__file__))
        and r["plan"] == digest(path.parent / "protocol.txt"),
        "origin",
    )
    held = json.loads((path / "kept.json").read_text())
    require(fingerprint(held) == r["heldout"]["key"], "kept")
    cases = o.PANEL
    require(digest(cases) == r["panel"], "oracle")
    labels = [json.loads(x) for x in cases.read_text().splitlines()]
    require(digest(t.BIN) == r["binary"] == t.BINARY, "encoding")
    payload = "".join(json.dumps([a["lane"], a["moves"]]) + chr(10) for a in labels)
    response = subprocess.check_output(
        [str(t.BIN), "--coevol166", "planes"], input=payload, text=True
    )
    exact = [
        ordered_values(a, json.loads(st))
        for a, st in zip(labels, response.splitlines(), strict=True)
    ]
    out = {}
    for w in r["fits"]:
        checkpoint = path / f"{w['seed']}-{w['treatment']}.pt"
        require(digest(checkpoint) == w["checkpoint"], "checkpoint")
        jobs = json.loads(checkpoint.with_suffix(".order").read_text())
        verify_order(jobs)
        require(fingerprint(jobs) == w["order"], "jobs")
        raw = checkpoint.with_suffix(".scores")
        require(digest(raw) == w["prediction"], "predictions")
        data = json.loads(raw.read_text())
        penalties = {}
        for k, ix in held.items():
            q = data[k]
            row = w["exact"]["lanes"][k]
            loss = []
            expected = []
            vals = []
            for i, probs, y, pred in zip(ix, q["p"], q["y"], q["v"], strict=True):
                a = labels[i]
                require(a["lane"] == k and exact[i] == y, "WDL")
                require(isclose(fsum(probs), 1, abs_tol=1e-5), "mass")
                loss.append(max(y) - y[max(range(len(y)), key=probs.__getitem__)])
                expected.append(
                    max(y) * fsum(probs)
                    - fsum(v * p for v, p in zip(y, probs, strict=True))
                )
                vals.append((pred - max(y)) ** 2)
            require(
                row["regret"] == sum(loss)
                and row["miss"] == sum(x > 0 for x in loss)
                and isclose(mean(expected), row["soft"], abs_tol=1e-12)
                and isclose(mean(vals), row["mse"], abs_tol=1e-12),
                "metric",
            )
            penalties[k] = loss
        require(sum(sum(v) for v in penalties.values()) == w["exact"]["total"], "total")
        out[w["seed"], w["treatment"]] = penalties
    summary = {}
    for mode in h.MODES:
        fits = sorted(
            (x for x in r["fits"] if x["treatment"] == mode), key=lambda x: x["seed"]
        )
        pairs = [
            x - y
            for seed in t.SEEDS
            for k in held
            for x, y in zip(out[seed, mode][k], out[seed, "OO"][k], strict=True)
        ]
        summary[mode] = dict(
            ce=mean(w["general"]["macro_ce"] for w in fits),
            mse=mean(w["general"]["macro_mse"] for w in fits),
            proof_ce=mean(w["proof_ce"] for w in fits),
            hit=sum(w["hits"] for w in fits),
            primary=[w["exact"]["macro"]["regret"] for w in fits],
            avg={
                k: mean(w["exact"]["macro"][k] for w in fits)
                for k in ("regret", "soft", "mse")
            },
            by_family={
                k: mean(w["exact"]["families"][k]["regret"] for w in fits)
                for k in fits[0]["exact"]["families"]
            },
            pooled=[w["exact"]["total"] for w in fits],
            delta_histogram=dict(Counter(pairs)),
        )
    # Post-hoc reference: choose from legal actions with equal probability.
    uniform = {
        k: mean(max(exact[i]) - mean(exact[i]) for i in ix) for k, ix in held.items()
    }
    fam = {
        c: mean(v for k, v in uniform.items() if GAMES[k] == c)
        for c in sorted({GAMES[k] for k in held})
    }
    r = dict(
        **DEV,
        changes=changes,
        effects=r["effects"],
        post_hoc_uniform=dict(lanes=uniform, families=fam, macro=mean(fam.values())),
        summary=summary,
        audit=digest(Path(__file__)),
        raw=digest(path / "TRAIN.json"),
    )
    historical = json.loads((OUT / "paid01/train/run/TRAIN.json").read_text())
    actual = json.loads((path / "TRAIN.json").read_text())
    shared = []
    require(
        all(
            historical[k] == actual[k]
            for k in (
                "training",
                "test",
                "binary",
                "training_panel",
                "cert",
                "ordinary",
            )
        ),
        "prior split",
    )
    for w in actual["fits"]:
        if w["treatment"] not in ("OO", "CO"):
            continue
        who = {"OO": "visit", "CO": "proof"}[w["treatment"]]
        ref = next(
            q
            for q in historical["fits"]
            if q["seed"] == w["seed"] and q["treatment"] == who
        )
        require(
            all(w[k] == ref[k] for k in ("order", "initial", "steps")),
            "same source, same seed",
        )
        shared.append(
            dict(
                seed=w["seed"],
                condition=w["treatment"],
                mse=w["general"]["macro_mse"],
                previous=ref["general"]["macro_mse"],
                delta=w["general"]["macro_mse"] - ref["general"]["macro_mse"],
            )
        )
    r.update(same_targets=shared, prior=digest(OUT / "paid01/train/run/TRAIN.json"))
    return r


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
