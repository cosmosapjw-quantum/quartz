"""Prospective D4 replay. No oracle labels enter online readout, even on purchased arms."""

import json
from contextlib import closing
from pathlib import Path
import tempfile
import time
import numpy as np
from .fusion_observer import PAIRS, share, streams, signals, DOC, d, ttt_regret, RAW
from .fusion_queries import ask, canonical

KEYS = ("first", "margin", "direct", "pair_value", "neural_flip", "neural_value")
OBS = d.OUT / "fusion/observer/tmph0ky624p"
INPUT = d.OUT / "fusion/bridge/tmpxjpzkr0b/raw.jsonl"


def transform(path, k):
    out = []
    for m in path:
        x, y = divmod(m, 3)
        if k & 4:
            x, y = y, x
        if k & 1:
            x = 2 - x
        if k & 2:
            y = 2 - y
        out.append(3 * x + y)
    return out


def index(x):
    return int(x @ (1 << np.arange(8)))


def pair(x):
    return np.arange(28), x[PAIRS[:, 0]] * 2 + x[PAIRS[:, 1]]


class Gain:
    def __init__(self):
        self.full = np.full((256, 5), 0.5)
        self.changed = np.full((28, 4, 5), 0.5)
        self.flips = np.full((28, 4, 2), 0.5)
        self.w = np.full(28, 1 / 28)
        self.n = 0

    def release(self, x, flip, gain):
        # Only pre-existing calibration examples enter the value tables.
        d.require(gain in range(-2, 3) and (flip or gain == 0), "invalid gain")
        self.full[index(x), gain + 2] += 1
        ind, cell = pair(x)
        self.flips[ind, cell, int(flip)] += 1
        if flip:
            self.changed[ind, cell, gain + 2] += 1

    def forecast(self, x):
        p = self.flips[pair(x)]
        return p[:, 1] / p.sum(1)

    def update(self, quote, flip):
        self.w *= quote if flip else 1 - quote
        self.n += 1
        self.w = share(self.w / self.w.sum(), self.n)

    def quote(self, x, neural):
        vals = np.arange(-2, 3)
        conditional = self.changed[pair(x)]
        mu = (conditional @ vals) / conditional.sum(1)
        direct = self.full[index(x)]
        return dict(
            direct=float((direct @ vals) / direct.sum()),
            pair_value=float(self.w @ (self.forecast(x) * mu)),
            neural_flip=float(self.w @ neural),
            neural_value=float(self.w @ (neural * mu)),
        )


def lookup():
    import torch
    from torch.nn.functional import linear

    path = OBS / "tictactoe.pt"
    report = json.load(open(DOC / "observer.json"))
    model = report["folds"]["tictactoe"]
    d.require(
        d.digest(path) == model["sha"] and "tictactoe" not in model["train_lanes"],
        "wrong fold",
    )
    w = torch.load(path, map_location="cpu", weights_only=True)
    d.require(np.array_equal(w["pairs"].numpy(), PAIRS), "pair layout")
    t = (
        torch.tensor((np.arange(256)[:, None] >> np.arange(8)) & 1, dtype=torch.float32)
        * 2
        - 1
    )
    a = t[:, w["pairs"]]
    h = torch.cat([a, a.prod(-1, keepdim=True)], -1)
    h = linear(h, w["pair.0.weight"], w["pair.0.bias"]).tanh()
    z = linear(h, w["pair.2.weight"], w["pair.2.bias"]).squeeze(-1) + w["offset"]
    return z.sigmoid().double().numpy(), model["sha"]


def features(r):
    return np.array(signals(r["short"], len(r["legal"]), len(r["moves"])))


def delta(r):
    return ttt_regret(r["moves"], r["short"]["chosen_idx"]) - ttt_regret(
        r["moves"], r["long"]["chosen_idx"]
    )


def changed(r):
    return r["short"]["chosen_idx"] != r["long"]["chosen_idx"]


def choose(bank, model, group, nn):
    # Caller passes only two short observations. No long results or labels.
    scores = []
    forecasts = []
    for r in group:
        x = features(r)
        p = nn[index(x)]
        if model == "first":
            s = 0.0
        elif model == "margin":
            a, b = sorted(
                [q for _, q in r["short"]["visit_probs"]] + [0.0], reverse=True
            )[:2]
            s = b - a
        else:
            s = bank.quote(x, p)[model]
        scores.append(s)
        forecasts.append(p if model.startswith("neural") else bank.forecast(x))
    j = int(scores[1] > scores[0])
    return j, forecasts[j], scores


def session_run(sess, cal, test, k, nn, stream):
    banks = {m: Gain() for m in KEYS}
    for r in cal:
        for b in banks.values():
            b.release(features(r), changed(r), delta(r))
    waiting = {m: [] for m in KEYS}
    for t in range(0, len(test), 2):
        short = []
        for r in test[t : t + 2]:
            p = dict(
                i=r["i"],
                moves=transform(r["moves"], k),
                legal=transform(r["legal"], k),
                seed=301240000 + k * 1000 + r["i"],
            )
            p["short"] = ask(sess, "tictactoe", p, p["seed"], 2)
            d.require(
                p["short"]["blocks"] == 2 and p["short"]["sims_total"] == 32,
                "unexpected short",
            )
            short.append(p)
        tickets = {}
        for m, b in banks.items():
            begin = time.process_time_ns()
            if len(waiting[m]) >= 2:
                q, y = waiting[m].pop(0)
                b.update(q, y)
            j, q, s = choose(b, m, short, nn)
            tickets[m] = dict(
                j=j, q=q.tolist(), s=s, cpu_ns=time.process_time_ns() - begin
            )
        # Precommit every arm of the matched experiment before either long search.
        stream.write(d.encode(dict(k=k, t=t, short=short, tickets=tickets)) + "\n")
        stream.flush()
        long = [None, None]
        jj = tickets["neural_value"]["j"]
        for j in (jj, 1 - jj):
            p = short[j]
            long[j] = ask(sess, "tictactoe", p, p["seed"], 10)
            d.require(
                long[j]["blocks"] == 10 and long[j]["sims_total"] == 160,
                "unexpected long",
            )
        stream.write(d.encode(dict(k=k, t=t, long=long)) + "\n")
        stream.flush()
        for m, u in tickets.items():
            j = u["j"]
            waiting[m].append(
                (
                    np.array(u["q"]),
                    short[j]["short"]["chosen_idx"] != long[j]["chosen_idx"],
                )
            )


def analyze(path, cal, test, nn):
    it = iter(map(json.loads, path.read_text().splitlines()))
    summary = []
    for k in range(8):
        banks = {m: Gain() for m in KEYS}
        waiting = {m: [] for m in KEYS}
        for r in cal:
            for b in banks.values():
                b.release(features(r), changed(r), delta(r))
        sums = {m: 0 for m in (*KEYS, "oracle", "all_short", "all_long")}
        diff = []
        timing = {m: 0 for m in KEYS}
        for t in range(0, len(test), 2):
            x, y = next(it), next(it)
            d.require(
                x["t"] == y["t"] == t and x["k"] == y["k"] == k and "long" not in x,
                "alignment",
            )
            rows = [dict(r, long=z) for r, z in zip(x["short"], y["long"], strict=True)]
            d.require(
                all(
                    r["moves"] == transform(o["moves"], k) and r["i"] == o["i"]
                    for r, o in zip(rows, test[t : t + 2], strict=True)
                ),
                "fold mismatch",
            )
            s = sum(ttt_regret(r["moves"], r["short"]["chosen_idx"]) for r in rows)
            gains = list(map(delta, rows))
            sums["all_short"] += s
            sums["all_long"] += s - sum(gains)
            sums["oracle"] += s - max(gains)
            picked = {}
            for m in KEYS:
                if len(waiting[m]) >= 2:
                    q, f = waiting[m].pop(0)
                    banks[m].update(q, f)
                j, q, scores = choose(banks[m], m, x["short"], nn)
                ticket = x["tickets"][m]
                d.require(
                    j == ticket["j"]
                    and scores == ticket["s"]
                    and np.array_equal(q, ticket["q"]),
                    "replay",
                )
                waiting[m].append((q, changed(rows[j])))
                sums[m] += s - gains[j]
                timing[m] += ticket["cpu_ns"]
                picked[m] = gains[j]
            diff.append(picked["neural_value"] - picked["neural_flip"])
        summary.append(dict(k=k, regret=sums, process_ns=timing, delta_over_flip=diff))
    d.require(next(it, None) is None, "extra requests")
    return summary


def main():
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession
    import torch

    torch.set_num_threads(1)
    nn, ckpt = lookup()
    orig = streams(INPUT)["tictactoe"]
    cal, test = orig[::2], orig[1::2]
    d.require(
        len(cal) == len(test) == 84
        and not (
            {canonical(r["moves"]) for r in cal} & {canonical(r["moves"]) for r in test}
        ),
        "orbit overlap",
    )
    out = Path(tempfile.mkdtemp(dir=d.OUT / "fusion/value"))
    print(out, flush=True)
    inv = d.load_assets()
    name = d.MODELS["Gen2-174"]
    obs = "obs_lofgo_no_tictactoe_plastic_ctm.bin"
    d.require(d.digest(d.BIN) == d.BINARY, "controller")
    shared = load_checkpoint_file(d.ASSETS / "models" / name)
    trace = out / "tickets.jsonl"
    with (
        closing(
            PairedArenaSession(
                lane="tictactoe",
                rc_bin=d.BIN,
                ref_bin=d.BIN,
                ref_protocol="v13",
                ckpt_path=d.ASSETS / "models" / name,
                obs_path=d.ASSETS / "observers" / obs,
                shared_model=shared,
                warmup_requests=0,
            )
        ) as sess,
        trace.open("x") as f,
    ):
        d.require(
            sess.ckpt_sha == inv["models"][name]
            and sess.obs_sha == inv["observers"][obs],
            "binding",
        )
        for k in range(8):
            session_run(sess, cal, test, k, nn, f)
    results = analyze(trace, cal, test, nn)
    r = dict(
        **d.DEV,
        source=d.digest(Path(__file__)),
        input=RAW,
        model=ckpt,
        device=torch.cuda.get_device_name(),
        binary=d.BINARY,
        ckpt=inv["models"][name],
        obs=inv["observers"][obs],
        tickets=d.digest(trace),
        calibration=[x["i"] for x in cal],
        evaluation=[x["i"] for x in test],
        requests=1344,
        results=results,
        totals={
            m: sum(row["regret"][m] for row in results) for m in results[0]["regret"]
        },
    )
    (out / "value.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(r["totals"])


if __name__ == "__main__":
    main()
