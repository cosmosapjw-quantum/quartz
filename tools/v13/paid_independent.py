"""Independent retrospective cross-check of signed gain, paid leaf decisions and work."""

from pathlib import Path
from collections import Counter
from functools import cache
from itertools import combinations
import argparse
import json
import hashlib
import numpy as np
from scipy.special import betainc

LANES = ["othello6", "othello8", "gravity_connect4", "hex5", "gomoku7"]
MODES = ["alternate", "legacy", "kt", "absolute", "rank", "likelihood", "reopen"]
PINS = dict(
    live="0e6e636ea0f19c2aa8cca17daf7a42717fa7085bf5979bc377628f2af9638a3c",
    six="c1b8ca3a62c275335a25fd12a3edf391adcd0e052b138fdc3ef9e8675842e44d",
    eight="0b641df32ec77bb28affef3edf5f3b6c8506388ffe4918760dada797e1b8fd19",
    model="33fe62eb2d6994320f22a868ba75595ce554a8d8dfed0f064e73561784ac1da9",
)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def pin(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    check(pin(path) == expected, str(path))
    return json.loads(path.read_text())


def split(f):
    test = [k for k in LANES if k.startswith(f)]
    check(test, "fold")
    return [k for k in LANES if k not in test], test


def release(i):
    return i - i % 2 + 4


def supplement(gain):
    n = len(gain)
    check(n > 0 and n % 2 == 0, "size")
    return sum(gain) / 2, float(n * n * np.var(gain) / (4 * (n - 1)))


def quantiles(samples, t):
    v, h = np.unique(samples, return_counts=True)
    r = np.arange(1, t + 1)[:, None]
    return v[-1] - betainc(r, t + 1 - r, np.cumsum(h[:-1]) / len(samples)) @ np.diff(v)


def dp(samples, rank):
    v = np.array([0.0])
    table = {}
    for n in range(1, 97):
        x = quantiles(samples, 97 - n) if rank else samples
        diff = np.diff(v)
        table[n] = (diff, x)
        v = np.r_[
            0,
            v[1:] + np.mean((x - diff[:, None]).clip(min=0), axis=1),
            n * np.mean(samples),
        ]
    return table


@cache
def solve(board):
    for a, b, c in [
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
        (0, 4, 8),
        (2, 4, 6),
    ]:
        if board[a] and board[a] == board[b] == board[c]:
            return -1
    player = 1 if sum(board) == 0 else -1
    return max(
        (
            -solve((*board[:i], player, *board[i + 1 :]))
            for i, z in enumerate(board)
            if not z
        ),
        default=0,
    )


def labels(r):
    def value(k):
        board = [0] * 9
        for i, j in enumerate([*r["moves"], r[k]["chosen_idx"]]):
            board[j] = (-1) ** i
        return -solve(tuple(board))

    return value("long") - value("short")


def keys(r, p):
    q = dict(p["visit_probs"])
    a, b = sorted([0, *q.values()])[-2:]
    n = len(r["legal"])
    bits = [
        p["root_value"] >= 0,
        b >= 0.5,
        2 * sum(x > 0 for x in q.values()) >= n,
        a == b,
        q.get(p["chosen_idx"], 0) == b,
        len(r["moves"]) % 2,
        n <= p["sims_total"],
        (b - a) * n > 1,
    ]
    return np.array(
        [4 * j + 2 * x + y for j, (x, y) in enumerate(combinations(bits, 2))]
    )


def tables(records):
    K = np.stack([r[0] for r in records])
    y = np.array([r[1] for r in records])
    flips = np.array([r[2] for r in records])
    obs = np.array([r[3] for r in records])
    check(not y[~flips].any(), "impossible gain")

    def count(mask):
        return np.bincount(K[mask].ravel(), minlength=112)

    total = count(slice(None))
    f = count(flips)
    net = np.bincount(K.ravel(), weights=np.repeat(y, 28), minlength=112)
    pr = (f + 0.5) / (total + 1)
    return (
        K,
        y,
        flips,
        dict(
            prob=pr,
            feedback=(count(obs) + 0.5) / (total + 1),
            utility=pr * (net / (f + 2.5)),
        ),
    )


def legacy():
    cal = checked(
        Path(__file__).with_name("jan_ttt.json"),
        "2c2c23b9bd6d8b2358d5d2847d0950c97391aa5296b907e0aa76cafc3a25ac7d",
    )["rows"]
    records = []
    for r in cal:
        flip = r["short"]["chosen_idx"] != r["long"]["chosen_idx"]
        records.append((keys(r, r["short"]), labels(r), flip, flip))
    k, _, _, bank = tables(records)
    return bank, dp(bank["utility"][k].mean(axis=1), True)


def log(root, meta, group, m, lane):
    p = root / group / "records" / f"{m}-{lane}.jsonl"
    data = meta[group]["models"][m]["lanes"][lane]
    check(data["raw"] == pin(p), "raw digest")
    z = list(map(json.loads, p.read_text().splitlines()))
    check(len(z) == data["arrivals"], "length")
    return z


def pair(i, r, y, lane, size):
    check(
        i == r["i"]
        and y["moves"] == r["moves"]
        and y["legal"] == r["legal"]
        and r["seed"]
        == (5101000 if size == 6 else 5201000) + 1000 * LANES.index(lane) + i,
        "position",
    )
    c, g = r["cpu"], r["gpu"]
    p = c["offer"]
    check(p == g["offer"] and not c["buy"] and g["buy"] == (p is not None), "offer")
    v = dict(zip(y["legal"], y["values"], strict=True))
    check(len(v) == len(y["legal"]) and set(v.values()) <= {-1, 0, 1}, "action labels")
    a = c["actual"]["chosen_idx"]
    b = g["actual"]["chosen_idx"]
    if p:
        check(
            p["seed"] == r["seed"]
            and c["keys"] == g["keys"][:1]
            and len(g["keys"]) == 2
            and len(g["keys"][1]) == 1
            and g["keys"][1][0] not in c["keys"][0]
            and c["actual"]["sims_total"] == g["actual"]["sims_total"] == 160,
            "leaf",
        )
    else:
        check(c["actual"] == g["actual"] and c["keys"] == g["keys"], "auto path")
    return max(v.values()) - v[a], v[b] - v[a], a != b, p and p["chosen_idx"] != b


def fit_audit(root, meta, panels):
    import torch

    train = {}
    for k in LANES:
        train[k] = []
        for i, r in enumerate(log(root, meta, "six", "Gen2-174", k)):
            _, y, flip, obs = pair(i, r, panels[k][i], k, 6)
            p = r["cpu"]["offer"]
            if p:
                train[k].append((keys(r, p), y, flip, obs))
    banks = {}
    for f, info in meta["model"]["folds"].items():
        path = root / "model" / (f + ".pt")
        npz = path.with_suffix(".npz")
        check(
            pin(path) == info["checkpoint"] and pin(npz) == info["bank"], "checkpoint"
        )
        model = torch.load(path, weights_only=True, map_location="cpu")
        cfg = model["cfg"]
        check(
            (cfg["train"], cfg["test"]) == split(f)
            and all(info[k] == v for k, v in cfg.items()),
            "holdout",
        )
        K, y, flips, b = tables([r for g in cfg["train"] for r in train[g]])
        check(cfg["n"] == len(K) and cfg["changes"] == sum(flips), "training counts")
        n = {k: t.numpy() for k, t in model["model_state_dict"].items()}
        b.update(n)
        x = np.zeros((len(K), 112))
        x[np.arange(len(x))[:, None], K] = 1
        mu = (
            np.tanh(x @ n["0.weight"].T + n["0.bias"]) @ n["2.weight"].T + n["2.bias"]
        ).ravel()
        b["delta"] = float((y - mu)[flips].mean())
        check(abs(cfg["delta"] - b["delta"]) < 1e-12, "mean")
        b["delta"] = cfg["delta"]
        for k in ("prob", "utility"):
            check(np.array_equal(b[k], model[k].numpy()), k)
        with np.load(npz) as a:
            check(np.array_equal(b["feedback"], a["feedback"]), "proxies")
            for k, val in [
                ("kt", b["utility"][K].mean(axis=1)),
                ("neural", (mu + b["delta"]) * b["prob"][K].mean(axis=1)),
            ]:
                check(np.max(abs(a[k] - val)) < 1e-12, k)
                b[k] = a[k]
        b["checkpoint"] = pin(path)
        b["tables"] = {
            "kt": dp(b["kt"], False),
            "absolute": dp(b["neural"], False),
            "rank": dp(b["neural"], True),
        }
        for k in cfg["test"]:
            banks[k] = b
    return banks


def replay(mode, bank, old, records):
    n = 96
    b = n // 2
    age = 0
    pending = []
    w = np.ones(28) / 28
    past = []
    tie = np.random.default_rng(410005).permutation(96)
    rank = mode in ("legacy", "rank", "likelihood", "reopen")
    adaptive = mode in ("legacy", "likelihood", "reopen")
    table = (
        old[1] if mode == "legacy" else bank["tables"].get(mode, bank["tables"]["rank"])
    )
    active = old[0] if mode == "legacy" else bank
    errors = [0.0, 0.0]
    for i, (r, z) in enumerate(records):
        for when, prob in pending:
            if when == i:
                w *= prob
                w /= w.sum()
                age += 1
                if mode != "likelihood":
                    w = (age * w + 1 / 28) / (age + 1)
        k = keys(r, z["offer"])
        x = np.zeros(112)
        x[k] = 1
        if mode == "legacy":
            raw = float(w @ active["utility"][k])
        elif mode == "kt":
            raw = float(x @ active["utility"]) / 28
        else:
            h = np.tanh(bank["0.weight"] @ x + bank["0.bias"])
            mu = float((bank["2.weight"] @ h + bank["2.bias"])[0]) + bank["delta"]
            raw = float(w @ bank["prob"][k]) * mu
        ticket = z["ticket"]
        check((ticket["i"], ticket["b"], ticket["n"]) == (i, b, age), "lag state")
        pos = sum(s < (raw, tie[i]) for s in past)
        past.append((raw, tie[i]))
        d, v = table[n - i]
        score = v[pos] if rank else raw
        for j, (field, value) in enumerate([("raw", raw), ("score", score)]):
            err = float(abs(ticket[field] - value))
            check(err < 1e-11, (i, mode, field, err))
            errors[j] = max(errors[j], err)
        take = b == n - i or (
            b > 0 and (score > d[b - 1] or (score == d[b - 1] and b * 2 >= n - i))
        )
        if mode == "alternate":
            take = i % 2 == 0
        check(bool(take) == ticket["buy"] == z["buy"], ("allocation", mode, i))
        if take:
            b -= 1
            if adaptive:
                p = active["feedback"][k]
                pending.append(
                    (
                        release(i),
                        p
                        if z["actual"]["chosen_idx"] != z["offer"]["chosen_idx"]
                        else 1 - p,
                    )
                )
    check(len(records) == n and b == 0, "quota")
    return errors, age


def main(root, output):
    meta = {
        k: checked(
            root
            / ("model/model.json" if k == "model" else k + "/records/manifest.json"),
            v,
        )
        for k, v in PINS.items()
    }
    panels = {}
    for size, path in [
        (6, root.parent / "jan01/panel/six/panel.jsonl"),
        (8, root / "panel/new/panel.jsonl"),
    ]:
        check(pin(path) == meta["six" if size == 6 else "eight"]["panel"], "panel")
        panels[size] = {k: [] for k in LANES}
        for r in map(json.loads, path.read_text().splitlines()):
            panels[size][r["lane"]].append(r)
    check(
        meta["live"]["panel"] == meta["eight"]["panel"]
        and meta["live"]["binary"] == meta["eight"]["binary"] == meta["six"]["binary"],
        "origin",
    )
    banks = fit_audit(root, meta, panels[6])
    old = legacy()
    out = dict(
        scope="development_only",
        eligible_for_confirmation=False,
        eligible_for_release=False,
        source=pin(Path(__file__)),
        pins=PINS,
        results={},
    )
    for m in ("Gen2-174", "Combo171"):
        totals = {k: Counter() for k in MODES}
        maxerr = np.zeros(2)
        lanes = {}
        for k in LANES:
            base = meta["eight"]["models"][m]
            live = meta["live"]["models"][m]
            check(
                base["checkpoint"] == live["checkpoint"]
                and base["lanes"][k]["observer"] == live["lanes"][k]["observer"]
                and live["lanes"][k]["checkpoint"] == banks[k]["checkpoint"],
                "identity",
            )
            rows = log(root, meta, "eight", m, k)
            samples = log(root, meta, "live", m, k)
            lane = lanes[k] = {}
            measured = {}
            for mode in MODES:
                decisions = []
                c = Counter(regret=0, gain=0, buy=0)
                refused = []
                for i, (r, s) in enumerate(zip(rows, samples, strict=True)):
                    check(i == s["i"] and set(s["rows"]) == set(MODES), "stream order")
                    z = s["rows"][mode]
                    loss, gain, _, _ = pair(i, r, panels[8][k][i], k, 8)
                    ref = r["gpu" if z["buy"] else "cpu"]
                    check(
                        all(
                            z[x] == ref[x] for x in ("actual", "keys", "work", "offer")
                        ),
                        "AB disagreement",
                    )
                    h = z["work"]
                    calls = len(z["keys"])
                    check(
                        calls
                        == 1 + int(z["buy"])
                        == len(z["timing"])
                        == z["actual"]["gpu_blocks"]
                        and h["requests"] == list(map(len, z["keys"]))
                        and not h["uniform_rows"]
                        and h["real_rows"]
                        == sum(h["requests"])
                        == r["cpu"]["work"]["real_rows"] + int(z["buy"])
                        and h["slots"] == r["cpu"]["work"]["slots"] + int(z["buy"])
                        and h["graphs"]
                        == r["cpu"]["work"]["graphs"] + ([[1, 1]] if z["buy"] else []),
                        "work",
                    )
                    if z["offer"] is not None:
                        decisions.append((r, z))
                        if not z["buy"]:
                            refused.append(gain)
                    else:
                        check(not z["buy"] and "ticket" not in z, "automatic")
                    c.update(
                        regret=loss - z["buy"] * gain,
                        gain=z["buy"] * gain,
                        buy=int(z["buy"]),
                        calls=calls,
                        rows=h["real_rows"],
                        slots=h["slots"],
                        sims=z["actual"]["sims_total"],
                        arrivals=1,
                    )
                errors, age = replay(mode, banks[k], old, decisions)
                c["feedback"] = age
                c["tickets"] = len(decisions)
                maxerr = np.maximum(maxerr, errors)
                expected, var = supplement(refused)
                c["regret_72_mean"] = c["regret"] - expected
                c["regret_72_variance"] = var
                measured[mode] = tuple(c[t] for t in ("calls", "rows", "slots", "sims"))
                lane[mode] = dict(c)
                totals[mode].update(c)
            check(len(set(measured.values())) == 1, "budget mismatch")
        out["results"][m] = dict(
            max_abs_raw_score=maxerr.tolist(),
            lanes=lanes,
            totals={k: dict(v) for k, v in totals.items()},
        )
        print(
            m,
            totals["rank"],
            {k: (v["regret"], v["regret_72_mean"]) for k, v in totals.items()},
            maxerr,
            flush=True,
        )
    with output.open("x") as f:
        json.dump(out, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    main(args.root, args.output)
