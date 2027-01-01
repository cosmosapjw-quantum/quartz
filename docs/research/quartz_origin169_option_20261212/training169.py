"""Matched GPU training. A shared capsule reader can receive a relative diagonal correction."""

from common169 import *
from model168 import Q, Router, batch, take, contrast
import random, gzip, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from collections import defaultdict

WIDTH = 192
SEEDS = (1691, 1692)
BATCH = 64
EPOCHS = 5


def relative(c):
    v = (c - c.mean(1, keepdim=True)).square().mean(1)
    return v / (v.mean(-1, keepdim=True) + 1e-8)


class Lattice(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.point = nn.Linear(40, d)
        self.global_map = nn.Linear(Q.D_G, d)
        self.conv = nn.Conv2d(d, d, 3, padding=1, groups=d)
        self.norm = nn.LayerNorm(d)

    def forward(self, X, E, G, mask):
        h = self.point(X) + self.global_map(G)[:, None, :]
        z = self.conv(h.transpose(1, 2).reshape(len(X), h.size(2), *E))
        return self.norm(h + F.gelu(z.flatten(2).transpose(1, 2)))


class Reader(nn.Module):
    def __init__(self, moment):
        super().__init__()
        self.core = Q.QcnRtNet(
            "qcn_rt_direct_se", d=WIDTH, K=16, n_layers=2, se_mode="local_mod"
        )
        self.core.stem = Lattice(WIDTH)
        self.core.tr = Router(self.core.tr, True)
        self.delta = nn.Linear(WIDTH, WIDTH, bias=False)
        nn.init.zeros_(self.delta.weight)
        self.moment = moment
        self.delta.requires_grad_(bool(moment))

    def forward(self, b):
        r = self.core(b)
        c = r["capsules"]
        v = r["value"]
        # Both arms execute the same shape of forward. Mean arm gets no gradient on W.
        mu0 = c.mean(1)
        # Matched capacity control 2 uses a normalized mean instead of slot variance.
        feature = (
            mu0 / (mu0.abs().mean(-1, keepdim=True) + 1e-8)
            if self.moment == 2
            else relative(c)
        )
        mu = mu0 + self.delta(feature)
        alt = self.core.val_head(torch.cat([mu, b["G"]], 1)).squeeze(-1)
        return r["logits"], alt if self.moment else v, v, c, alt


def data(panel):
    db, ledger = {}, {}
    for lane in FAMILY:

        def load(tag):
            with gzip.open(RUN / f"p{panel}_{lane}_{tag}.jsonl.gz") as f:
                return [json.loads(l) for l in f]

        def key(r):
            return r["player"], tuple(r["planes"]), tuple(sorted(r["legal"]))

        a, b, u, v = map(load, ("fixed", "signed", "tfix", "tsign"))
        seen = set(map(key, a + b))
        old_n = len(u) + len(v)
        u, v = [[r for r in group if key(r) not in seen] for group in (u, v)]

        def pair(x, y):
            n = min(len(x), len(y))
            assert n
            k = min(sum(r["finished"] for r in x), sum(r["finished"] for r in y))

            def sample(rows):
                random.Random(169 + panel).shuffle(rows)
                labels = [r for r in rows if r["finished"]][:k]
                used = {id(r) for r in labels}
                return (
                    labels
                    + [dict(r, finished=False) for r in rows if id(r) not in used][
                        : n - k
                    ]
                )

            return sample(x), sample(y), n, k

        dropped = old_n - len(u) - len(v)
        a, b, n, k = pair(a, b)
        u, v, tn, tk = pair(u, v)
        db[lane] = dict(fixed=batch(a), signed=batch(b), test=batch(u + v))
        ledger[lane] = dict(
            n=n, k=k, heldout=tn * 2, natural=tk * 2, overlap_dropped=dropped
        )
    return db, ledger


def average(lanes, key, without=()):
    g = defaultdict(list)
    for lane, row in lanes.items():
        if row[key] is not None and FAMILY[lane] not in without:
            g[FAMILY[lane]].append(row[key])
    return float(np.mean([np.mean(v) for v in g.values()])) if g else None


@torch.inference_mode()
def measure(net, db, ledger):
    net.eval()
    lanes = {}
    for lane, t in db.items():
        b = t["test"]
        n = len(b["X"])
        pred, shadow, loss, rank = [], [], [], []
        for i in range(0, n, BATCH):
            s = take(b, torch.arange(i, min(i + BATCH, n), device="cuda"))
            logit, v, base, c, _ = net(s)
            pred.append(v)
            shadow.append(base)
            loss.append(-(s["pi"] * logit.log_softmax(1)).sum(1))
            rank.append(contrast(c)[1])
        pred, shadow = torch.cat(pred), torch.cat(shadow)
        end = b["end"]
        ok = bool(end.any()) and ledger[lane]["k"] > 0

        def mse(y):
            return float((y[end] - b["z"][end]).square().mean()) if ok else None

        lanes[lane] = dict(
            mse=mse(pred),
            disabled_mse=mse(shadow),
            ce=float(torch.cat(loss).mean()),
            rank=float(torch.cat(rank).mean()),
            sensitivity=float(abs(pred - shadow).mean()),
        )
    x = {
        k: average(lanes, k)
        for k in ("mse", "disabled_mse", "ce", "rank", "sensitivity")
    }
    x["no_c4"] = average(lanes, "mse", ("connect4",))
    x["common5"] = average(lanes, "mse", ("chess", "go"))
    x["common4"] = average(lanes, "mse", ("chess", "go", "connect4"))
    x["lanes"] = lanes
    return x


@torch.inference_mode()
def bench(net, db):
    b = db["gomoku15_omok"]["test"]
    t = take(b, torch.arange(32, device="cuda") % len(b["X"]))
    ts = []
    for i in range(35):
        torch.cuda.synchronize()
        start = time.perf_counter()
        net(t)
        torch.cuda.synchronize()
        if i >= 5:
            ts.append(1000 * (time.perf_counter() - start))
    return np.percentile(ts, [50, 95]).tolist()


def train(panel, seed, src, moment, db, ledger):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Reader(moment).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    with torch.no_grad():
        v = net(take(db["tictactoe"]["test"], torch.arange(2, device="cuda")))
        parity = float((v[2] - v[4]).abs().max())
        assert parity <= 1e-6
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    for epoch in range(EPOCHS):
        jobs = []
        for lane, g in db.items():
            idx = rng.permutation(len(g[src]["X"]))
            jobs.extend((lane, idx[k : k + BATCH]) for k in range(0, len(idx), BATCH))
        rng.shuffle(jobs)
        terms = []
        for lane, idx in jobs:
            b = take(db[lane][src], torch.as_tensor(idx, device="cuda"))
            logits, pred, *_ = net(b)
            loss = (
                -(b["pi"] * logits.log_softmax(1)).sum(1)
                + (pred - b["z"]).square() * b["end"]
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            terms.append(loss.detach())
        losses.append(float(torch.stack(terms).mean()))
    torch.cuda.synchronize()
    dt = time.perf_counter() - start
    path = RUN / f"fit_{panel}_{seed}_{src}_{int(moment)}.pt"
    torch.save(
        dict(
            cfg=dict(
                width=WIDTH,
                depth=2,
                K=16,
                source=src,
                seed=seed,
                panel=panel,
                moment=moment,
            ),
            model_state_dict=net.state_dict(),
        ),
        path,
    )
    row = dict(
        panel=panel,
        seed=seed,
        source=src,
        moment=moment,
        initial_gap=parity,
        steps=len(jobs) * EPOCHS,
        train_seconds=dt,
        losses=losses,
        file=path.name,
        sha256=digest(path),
        total_params=sum(p.numel() for p in net.parameters()),
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        **measure(net, db, ledger),
        b32_ms=bench(net, db),
    )
    print(
        panel,
        seed,
        src,
        moment,
        round(dt, 3),
        *[round(row[k], 6) for k in ("mse", "ce", "sensitivity", "common4")],
        flush=True,
    )
    return row


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    record = dict(
        torch=torch.__version__, device=torch.cuda.get_device_name(), counts={}, runs=[]
    )
    for p in range(2):
        db, ledger = data(p)
        print("panel", p, ledger, flush=True)
        record["counts"][p] = ledger
        for seed in SEEDS:
            arms = [
                ("fixed", False),
                ("signed", True),
                ("fixed", True),
                ("signed", False),
            ]
            for src, m in arms if (p + seed) % 2 else arms[::-1]:
                record["runs"].append(train(p, seed, src, m, db, ledger))
                record["reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
                record["allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
                dst = D / "training.json"
                tmp = RUN / "training.tmp"
                tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
                tmp.replace(dst)
        del db


if __name__ == "__main__":
    main()
