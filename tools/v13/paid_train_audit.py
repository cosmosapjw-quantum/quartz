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


def verify_order(jobs):
    rows = Counter()
    total = Counter()
    for epoch, lane, ids in jobs:
        require(0 <= epoch < 5 and lane in GAMES and 1 <= len(ids) <= 64, "job")
        total[epoch, lane] += len(ids)
        rows.update((epoch, lane, i) for i in ids)
    require(
        len(jobs) == 255 and len(rows) == 5 * 3025 and max(rows.values()) == 1, "repeat"
    )
    for lane in GAMES:
        n = total[0, lane]
        require(
            n > 0
            and all(total[j, lane] == n for j in range(5))
            and all(rows[j, lane, i] == 1 for j in range(5) for i in range(n)),
            "permutation",
        )


def ordered_values(a, state):
    legal = state["legal"]
    require(
        state["player"] == a["player"]
        and not state["finished"]
        and len(legal) == len(a["legal"])
        and len(set(legal)) == len(legal)
        and set(legal) == set(a["legal"]),
        "invalid support",
    )
    return [a["values"][a["legal"].index(k)] for k in legal]


def audit(path):
    r = json.loads((path / "TRAIN.json").read_text())
    t.match(r["fits"])
    require(
        r["source"] == digest(Path(t.__file__))
        and r["plan"] == digest(path.parent / "protocol.txt"),
        "origin",
    )
    held = json.loads((path / "kept.json").read_text())
    require(fingerprint(held) == r["heldout"]["key"], "kept")
    cases = OUT / "jan01/eight/new/panel.jsonl"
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
    for mode in t.f.MODES:
        fits = sorted(
            (x for x in r["fits"] if x["treatment"] == mode), key=lambda x: x["seed"]
        )
        pairs = [
            x - y
            for seed in t.SEEDS
            for k in held
            for x, y in zip(out[seed, mode][k], out[seed, "visit"][k], strict=True)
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
    r.update(
        post_hoc_uniform=dict(lanes=uniform, families=fam, macro=mean(fam.values())),
        summary=summary,
        audit=digest(Path(__file__)),
        raw=digest(path / "TRAIN.json"),
    )
    return r


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
