"""Causal switch and stationary controls on a model-crossover panel."""

from pathlib import Path
import json
import numpy as np
from . import deep_transfer as tr
from . import fusion_value as v

B = "0d2e1ec3ff57a8964917fcde79809b85cff95b6fe7ba07da5c1cf92811bb636e"
MODES = ("blind", "static", "reopen", "batched", "reversed", "toggle", "rediscover")


def transition(w, mode):
    """Integrate a Bernoulli hazard before seeing the next observation."""
    tr.require(mode in ("toggle", "rediscover"), "transition")
    # w has n+1 rows after n transitions.
    p = (np.arange(len(w)) + 0.5)[:, None, None] / len(w)
    out = np.zeros((len(w) + 1, 2, 28))
    out[:-1] = w * (1 - p)
    if mode == "toggle":
        out[1:] += w[:, ::-1] * p
    else:
        out[1:] += w.sum((1, 2), keepdims=True) * p / 56
    return out


def allocate(q, g, y, mode, passive=False):
    tr.require(
        mode in MODES
        and q.shape == g.shape == (len(y), 2, 2, 28)
        and np.all((q > 0) & (q < 1)),
        "profiles",
    )
    w = np.full((1, 2, 28), 1 / 56)
    dyn = mode in ("toggle", "rediscover")
    selected = []
    phat = []
    pb = []
    seen = []
    for t in range(len(q)):
        ready = t - 2
        ids = [ready] if ready >= 0 else []
        # Negative control, adjacent mature outcomes consumed in reverse order.
        if mode in ("batched", "reversed"):
            ids = [ready, ready - 1] if ready >= 1 and ready % 2 else []
            if mode == "batched":
                ids.reverse()
        for i in ids:
            if mode == "blind":
                break
            pi = q[i, selected[i]]
            w = w * (pi if y[i, selected[i]] else 1 - pi)
            w /= w.sum()
            seen.append(i)
            if dyn:
                w = transition(w, mode)
            if mode in ("reopen", "batched", "reversed"):
                w = (len(seen) * w + 1 / 56) / (len(seen) + 1)
        # The hidden state after the updates refers to the next not-yet-revealed item.
        # Predict one further transition for lag two, without feeding future evidence.
        now = transition(w, mode) if dyn and t else w
        mass = now.sum(0)
        tr.require(abs(mass.sum() - 1) < 1e-10, "lost switch probability")
        score = (g[t] * mass).sum((1, 2))
        j = 0 if passive else int(score[1] > score[0])
        selected.append(j)
        phat.append((q[t, j] * mass).sum())
        pb.append(mass[1].sum())
    return np.array(selected), np.array(phat), np.array(pb)


def fit(rows):
    bank = v.Gain()
    for r in rows:
        bank.release(v.features(r), v.changed(r), r["a"] - r["b"])
    return bank


def quote(bank, x):
    p = np.stack([bank.forecast(z) for z in x])
    c = np.stack([bank.changed[v.pair(z)] for z in x])
    return p, p * ((c @ np.arange(-2, 3)) / c.sum(2))


def study(rows, banks, schedule):
    x, a, b, y = tr.group(rows)
    q, g = [
        np.stack(parts, axis=1).reshape(-1, 2, 2, 28)
        for parts in zip(*(quote(bank, x) for bank in banks), strict=True)
    ]
    n = len(a) // 3
    tr.require(3 * n == len(a) and n > 0, "segments")
    result = {}
    for m in MODES:
        j, forecast, pb = allocate(q, g, y, m)
        _, passive, mass = allocate(q, g, y, m, True)
        selected = y[np.arange(len(j)), j]
        regret = tr.loss(a, b, j)
        probs = np.where(y[:, 0], passive, 1 - passive)
        tr.require(
            np.all((pb >= 0) & (pb <= 1)) and np.isfinite(regret).all(), "invalid"
        )
        result[m] = dict(
            cost=regret.reshape(3, n).sum(1).tolist(),
            selected=j.tolist(),
            passive_nll=(-np.log(probs)).reshape(3, n).sum(1).tolist(),
            passive_pB=mass.reshape(3, n).mean(1).tolist(),
            selected_brier=float(np.mean((forecast - selected) ** 2)),
            pB=pb.reshape(3, n).mean(1).tolist(),
        )
    return dict(
        schedule=schedule,
        pairs=len(a),
        sims=224 * len(a),
        oracle=int(a.sum() - (a - b).max(1).sum()),
        results=result,
    )


def swap_long(left, right):
    return [dict(r, long=s["long"], b=s["b"]) for r, s in zip(left, right, strict=True)]


def main():
    aa, m = tr.load("p1a", tr.A, "Gen2-174")
    bb, s = tr.load("p1b", B, "Combo171")
    data = {}
    learn = [[], []]
    for lane in tr.LANES:
        tr.require(
            all(
                a["seed"] == b["seed"]
                and a["root"] == b["root"]
                and tr.stats(a) == tr.stats(b)
                for a, b in zip(aa[lane], bb[lane], strict=True)
            ),
            "misaligned models",
        )
        aligned = [[r for r in a[lane] if tr.eligible(r["short"])] for a in [aa, bb]]
        n = len(aligned[0]) // 4
        length = ((len(aligned[0]) - n) // 6) * 2
        for i in range(2):
            learn[i] += aligned[i][:n]
        data[lane] = [(a[n : n + length * 3]) for a in aligned]
    banks = [fit(rs) for rs in learn]
    alternate = [banks[0], fit(swap_long(*learn))]
    cases = {}
    for k, (a, b) in data.items():
        n = len(a) // 3
        tr.require(
            not {r["root"] for r in learn[0]} & {r["root"] for r in a},
            "calibration leakage",
        )
        changed = sum(
            v.changed(o) != v.changed(p) for o, p in zip(a[n : 2 * n], b[n : 2 * n])
        )
        difference = sum(
            o["a"] - o["b"] != p["a"] - p["b"]
            for o, p in zip(a[n : 2 * n], b[n : 2 * n])
        )
        mixed = swap_long(a[n : 2 * n], b[n : 2 * n])
        cases[k] = dict(
            signal_changes=sum(
                not np.array_equal(v.features(u), v.features(w))
                for u, w in zip(a[n : 2 * n], b[n : 2 * n])
            ),
            fixed_x_gain_changes=sum(
                o["b"] != p["b"] for o, p in zip(a[n : 2 * n], mixed)
            ),
            fixed_AAA=study(a, alternate, "fixed_AAA"),
            fixed_ABA=study(a[:n] + mixed + a[2 * n :], alternate, "fixed_ABA"),
            flip_disagreement=changed,
            gain_disagreement=difference,
            AAA=study(a, banks, "AAA"),
            ABA=study(a[:n] + b[n : 2 * n] + a[2 * n :], banks, "ABA"),
        )
    summaries = {}
    for setting in ("AAA", "ABA", "fixed_AAA", "fixed_ABA"):
        sums = {}
        for mode in MODES:
            arms = [r[setting]["results"][mode] for r in cases.values()]
            sums[mode] = {
                k: np.sum([z[k] for z in arms], axis=0).tolist()
                for k in ("cost", "passive_nll")
            }
            sums[mode]["passive_pB"] = np.average(
                [z["passive_pB"] for z in arms],
                axis=0,
                weights=[r[setting]["pairs"] for r in cases.values()],
            ).tolist()
        summaries[setting] = sums
        print(
            setting,
            {
                k: (
                    r["cost"],
                    round(sum(r["passive_nll"]), 3),
                    np.round(r["passive_pB"], 3).tolist(),
                )
                for k, r in sums.items()
            },
        )
    z = dict(
        **tr.DEV,
        source=tr.digest(Path(__file__)),
        gen=m["raw"],
        alternate=s,
        calibration_each=len(learn[0]),
        delay=2,
        lanes=cases,
        totals=summaries,
    )
    print(
        len(learn[0]),
        sum(k["AAA"]["pairs"] for k in cases.values()),
        sum(k["flip_disagreement"] for k in cases.values()),
        sum(k["gain_disagreement"] for k in cases.values()),
    )
    (tr.BASE / "p1b/reopen.json").write_text(
        json.dumps(z, indent=2, allow_nan=False) + chr(10)
    )


if __name__ == "__main__":
    main()
