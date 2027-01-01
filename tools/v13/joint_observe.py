"""Held-family, delayed observer replay on measured CPU first moves. Development only."""

from fractions import Fraction
import gzip
import json
from pathlib import Path
import sys
import numpy as np

from . import future_mid as m, future_sign as f, future_sign_eval as e
from .dev_replay import DEV, digest, require

SEED = 560005
PROTOCOL = "1f627acea3a59f4a63aaa4e2d53f6f55d09a5ec23898de1bfaa275171ac161a5"
DATA = m.REPORT.with_name("quartz-joint-20270101")
BOUND = {
    "SIGN": "16572d233d71d22a885a5a6b020e377f59423cb8bcee9f033e755f4ae9ea0163",
    "CPU_ROOTS": "7a545b79ee40ebeb8d43936d27b0f549eb494ff133a6e0cb029ba4e8a4a66e7f",
    "CPU_FOLLOW": "f938464cdc9271acce17c5fd5fdc76eea9fff5b9a4203a7a8be963f07b8c0002",
    "CPU_SCORE": "cc3bdf9eed56b56e5c2f940a7ace57db70dc0c970cdcc672fa2917b477942182",
    "COST_MID": "9941a03a11131a2f18fdfac900536c064b7db4cae7e36d00c4038ef95aaaebef",
    "PANEL": "9b5fc7f5dc853a9b3db61c7bbf599d74347b8b7b5aa16028fd038b0ee5a7783e",
}
WDL = (-1, -0.5, 0, 0.5, 1)


def selected(coins, gains):
    require(
        coins.ndim == 1
        and gains.shape == (2 * len(coins),)
        and np.isin(coins, (0, 1)).all(),
        "allocation",
    )
    y = gains[2 * np.arange(len(coins)) + 1 - coins.astype(int)]
    require(np.isin(y, WDL).all(), "invalid selected gain")
    return 2 * (2 * coins.astype(int) - 1) * y


def support(gains):
    g = np.array(gains, dtype=float)
    require(g.ndim == 1 and len(g) % 2 == 0 and np.isin(g, WDL).all(), "gains")
    a, b = g[::2], g[1::2]
    d = a - b
    q = Fraction(1)
    for u, v in zip(a, b, strict=True):
        q *= Fraction(int(u == 0) + int(v == 0), 2)
    return dict(
        pairs=len(d),
        plus=int((d > 0).sum()),
        minus=int((d < 0).sum()),
        nonzero=int((d != 0).sum()),
        expected_observed=float((g != 0).sum()) / 2,
        zero_probability=str(q),
        variance_sum=float(((a + b) ** 2).sum()),
    )


def fit(x, y):
    require(
        x.ndim == 2
        and len(x) > 0
        and y.shape == (len(x),)
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "finite inputs",
    )
    beta, _, rank, sv = np.linalg.lstsq(x, y, rcond=None)
    require(np.isfinite(beta).all(), "coefficients")
    return dict(
        beta=beta.tolist(),
        rank=int(rank),
        singular=sv.tolist(),
        n=len(y),
        nonzero=int(np.count_nonzero(y)),
        mse=float(np.mean((x @ beta - y) ** 2)),
    )


def complete(rows, residual, reverse):
    pool = [r for r in rows if not residual or not r["cert"]]
    if reverse:
        pool.reverse()
    n = len(pool) // 2 * 2
    return pool[:n], [r["i"] for r in pool[n:]]


def inputs():
    sources = {}
    require(digest(DATA / "OBSERVE_PROTOCOL.txt") == PROTOCOL, "plan")
    for name, pin in BOUND.items():
        path = m.REPORT / (name + ".json")
        require(digest(path) == pin, name)
        sources[name] = json.loads(path.read_text())
    meta = e.fit_record(m.ROOT / "sign")
    require(meta == sources["SIGN"]["metadata"], "frozen observer")
    return m.load(), sources, meta


def rows_for(model, k, positions, orig):
    root = m.ROOT / f"roots/cpu/{model}-{k}.jsonl"
    follow = m.ROOT / f"follow/cpu/{model}-{k}.jsonl.gz"
    meta = orig["CPU_FOLLOW"]["logs"][follow.name]
    require(
        digest(root) == orig["CPU_ROOTS"]["files"][root.name]
        and digest(follow) == meta["raw"]
        and meta["model"] == m.MODELS[1 - m.MODELS.index(model)],
        "raw logs",
    )
    winners = {}
    with gzip.open(follow, "rt") as fh:
        for v in map(json.loads, fh):
            key = v["i"], v["first"]
            require(
                key not in winners
                and v["winner"] in (-1, 0, 1)
                and v["turns"][-1][-2:] == [True, v["winner"]],
                "continuation",
            )
            winners[key] = v["winner"]
    require(len(winners) == meta["games"], "games")
    out = []
    for x, r, p in zip(
        positions,
        map(json.loads, root.read_text().splitlines()),
        orig["COST_MID"]["lanes"][k],
        strict=True,
    ):
        i = x["i"]
        require(
            i == r["i"] == p["i"]
            and x["seed"] == p["seed"] == r["seed"]
            and p["orbit"] == x["orbit"],
            "join",
        )
        s, t = r["end"]["3"], r["end"]["10"]
        if s["actual"]["sims_total"] != 48:
            continue
        by = []
        for point, n in [(s, 48), (t, 160)]:
            w = point["work"]
            z = point["actual"]
            require(
                z["chosen_idx"] in x["legal"]
                and z["sims_total"] == n
                and z["gpu_blocks"] == len(w["requests"])
                and sum(w["requests"]) == w["real_rows"]
                and not w["uniform_rows"],
                "budget",
            )
            by.append([len(w["requests"]), w["real_rows"], w["slots"]])
        require(by[0] == by[1], "work mismatch")
        short = {a: s["actual"][a] for a in f.b.FIELDS}
        action = t["actual"]["chosen_idx"]
        u, v = [
            (1 + x["player"] * winners[i, a]) / 2 for a in (short["chosen_idx"], action)
        ]
        out.append(
            dict(
                i=i,
                action=action,
                cert=p["chosen_idx"] is not None,
                obs=dict(short=short, moves=x["moves"], legal=x["legal"]),
                gain=v - u,
                short=u,
                long=v,
                work=by[0],
            )
        )
    return out


def training(pool):
    rng = np.random.Generator(np.random.PCG64(SEED))
    by = {}
    for k in m.LANES:
        rows = pool[k]
        coins = rng.integers(2, size=len(rows) // 2)
        x = {}
        for mode in f.MODES:
            if not rows:
                x[mode] = np.empty((0, 3))
                continue
            quotes, flags, _ = f.play(rows, mode, lambda i, z: coins[i])
            require(np.array_equal(flags, coins), "feedback history")
            x[mode] = quotes
        g = np.array([r["gain"] for r in rows])
        by[k] = dict(x=x, g=g, y=selected(coins, g), coin=coins.tolist())
    folds = {}
    for fam in f.FAMILIES:
        keep = f.train_lanes(fam)
        y = np.concatenate([by[k]["y"] for k in keep])
        g = np.concatenate([by[k]["g"] for k in keep])
        fits = {}
        for mode in f.MODES:
            x = np.concatenate([by[k]["x"][mode] for k in keep])
            fits[mode] = fit(x, y)
        folds[fam] = dict(
            train=keep,
            selected_nonzero=int(np.count_nonzero(y)),
            support=support(g),
            fits=fits,
        )
    return folds, {k: r["coin"] for k, r in by.items()}


def arms(rows, k, folds, meta):
    fam = f.g.family(k)
    fold = folds[fam]
    require(
        k not in fold["train"]
        and fold["train"] == meta["folds"][fam]["train"] == f.train_lanes(fam),
        "family leak",
    )
    votes = {}
    for mode in f.MODES:
        _, flags, _ = f.play(rows, mode, None)
        require(np.array_equal(flags, e.reference(rows, mode)), "reference")
        votes[mode] = flags
        beta = np.array(fold["fits"][mode]["beta"])
        _, flags, _ = f.play(rows, mode, lambda i, z: z @ beta >= 0)
        votes["mid_" + mode] = flags
        for label in f.LABELS:
            tag = label + "_" + mode
            path = m.ROOT / "sign" / "weights" / (fam + "_" + tag + ".npz")
            require(
                digest(path) == meta["folds"][fam]["fits"][tag]["checkpoint"],
                "frozen coefficients",
            )
            with np.load(path) as w:
                a, h = w["a"], w["h"]
            quotes, flags, _ = f.play(
                rows, mode, lambda i, z: f.predict(z, a, h)[0] >= 0
            )
            require(
                np.array_equal(f.predict(quotes, a, h) >= 0, flags), "sign mismatch"
            )
            votes["old_" + tag] = flags
    return {k0: v.tolist() for k0, v in votes.items()}


def summarize(lanes):
    flat = [r for rows, _ in lanes.values() for r in rows]
    require(len(flat) % 2 == 0 and flat, "empty support")
    s = np.array([r["short"] for r in flat])
    t = np.array([r["long"] for r in flat])
    h = t - s
    first = t[::2] + s[1::2]
    second = s[::2] + t[1::2]
    d = h[::2] - h[1::2]
    require(np.array_equal(d, first - second), "conditional difference")
    fair = float((first + second).sum() / 2)
    best = float(np.maximum(first, second).sum())
    votes = {}
    for rows, flags in lanes.values():
        if not rows:
            continue
        for arm, seq in flags.items():
            votes.setdefault(arm, []).extend(seq)
    require(len(votes) == 16 and all(len(b) == len(d) for b in votes.values()), "votes")
    totals = {}
    for key, bits in votes.items():
        chosen = np.array(bits, dtype=bool)
        score = float(np.where(chosen, first, second).sum())
        wrong = (chosen != (d > 0)) & (d != 0)
        require(score == best - float(np.abs(d[wrong]).sum()), "signed errors")
        totals[key] = dict(
            score=score,
            gain=score - fair,
            errors=int(wrong.sum()),
            vs_u=int((chosen != votes["u"]).sum()),
        )
    calls, rows, slots = np.sum([r["work"] for r in flat], axis=0).tolist()
    return dict(
        **support(h),
        calls=calls,
        rows=rows,
        slots=slots,
        visits=208 * len(d),
        fair=fair,
        best=best,
        arms=totals,
    )


def study(dest):
    panel, orig, meta = inputs()
    by = {
        model: {k: rows_for(model, k, panel[k], orig) for k in m.LANES}
        for model in m.MODELS
    }
    summary = dict(
        **DEV,
        protocol=PROTOCOL,
        source=digest(Path(__file__)),
        inputs=BOUND,
        numpy=np.__version__,
        seed=SEED,
        coverage={},
        results={},
    )
    for model, dom in by.items():
        coverage = {}
        for k, rows in dom.items():
            coverage[k] = {}
            for state in [True, False]:
                g = [r["gain"] for r in rows if r["cert"] == state]
                coverage[k]["certified" if state else "residual"] = dict(
                    n=len(g),
                    plus=sum(h > 0 for h in g),
                    minus=sum(h < 0 for h in g),
                    sum=sum(g),
                )
        summary["coverage"][model] = coverage
    for pop in ("base", "residual"):
        residual = pop == "residual"
        folds, coins = training(
            {k: complete(by[m.MODELS[0]][k], residual, False)[0] for k in m.LANES}
        )
        raw = dict(coins=coins, decisions={})
        table = dict(folds=folds, models={})
        for model, dom in by.items():
            table["models"][model] = {}
            raw["decisions"][model] = {}
            for order in ("forward", "reverse"):
                lanes = {}
                odd = {}
                rec = {}
                for k, lane in dom.items():
                    rows, odd[k] = complete(lane, residual, order == "reverse")
                    votes = arms(rows, k, folds, meta) if rows else {}
                    lanes[k] = (rows, votes)
                    rec[k] = dict(indices=[r["i"] for r in rows], votes=votes)
                raw["decisions"][model][order] = rec
                all_lanes = summarize(lanes)
                if pop == "base" and order == "forward":
                    ref = orig["CPU_SCORE"]["results"][model]["total"]["fixed"]
                    require(
                        all(
                            all_lanes["arms"][k]["score"] == ref[k]["score"]
                            for k in ("u", "reentry")
                        )
                        and all(
                            all_lanes[k] == ref["u"][k]
                            for k in ("calls", "rows", "slots")
                        ),
                        "prior replay",
                    )
                out = dict(
                    all=all_lanes,
                    outside=summarize(
                        {k: v for k, v in lanes.items() if f.g.family(k) != "othello"}
                    ),
                    odd=odd,
                )
                table["models"][model][order] = out
                print(
                    pop,
                    model,
                    order,
                    all_lanes["pairs"],
                    all_lanes["nonzero"],
                    all_lanes["fair"],
                    {k: z["score"] for k, z in all_lanes["arms"].items()},
                    flush=True,
                )
        path = dest / (pop + ".json")
        path.write_text(json.dumps(raw, allow_nan=False) + "\n")
        table["trace"] = digest(path)
        summary["results"][pop] = table
    (dest / "OBSERVE.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    study(Path(sys.argv[1]))
