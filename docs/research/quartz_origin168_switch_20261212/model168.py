"""Origin168: reflected and ordinary capsule Transformer, same parameters."""

import sys, gzip, json, time, math, random
from generate168 import D, RUN, FAMILY, digest

sys.path[:0] = [
    str(next(D.parent.glob("quartz_origin166_coevol*"))),
    str(next(D.parent.glob("quartz_origin167_gate*"))),
]
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import qcn_rt166 as Q
from qcn_rt167 import spatial_tokens, decode_chess_action


class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.x = nn.Linear(40, 64)
        self.g = nn.Linear(16, 64)
        self.conv = nn.Conv2d(64, 64, 3, padding=1, groups=64)
        self.norm = nn.LayerNorm(64)

    def forward(self, X, E, G, mask):
        r, c = E
        h = self.x(X) + self.g(G)[:, None, :]
        z = self.conv(h.transpose(1, 2).reshape(-1, 64, r, c))
        return self.norm(h + F.gelu(z.flatten(2).transpose(1, 2)))


def reflect(c, m):
    # Exact zero has identity orientation. No additive epsilon distortion.
    x = c - c.mean(1, keepdim=True)
    norm = m.norm(dim=-1, keepdim=True)
    u = m / torch.where(norm > 0, norm, torch.ones_like(norm))
    return m + x - 2 * (x * u).sum(-1, keepdim=True) * u


class Router(nn.Module):
    def __init__(self, tr, reflected):
        super().__init__()
        self.tr, self.reflected = tr, reflected
        self.record = False

    def forward(self, c):
        t = self.tr(c)
        if self.record:
            self.before = c.detach()
        return reflect(c, t.mean(1, keepdim=True)) if self.reflected else t


def make(flag=True):
    net = Q.QcnRtNet("qcn_rt_direct_se", d=64, K=16, n_layers=1, se_mode="local_mod")
    net.stem = Stem()
    net.tr = Router(net.tr, flag)
    return net.cuda()


def batch(rows):
    gs = []
    for item in rows:
        g = Q.parse_item_to_graph(item)
        r, c, n = g["R"], g["C"], g["N"]
        ch, rem = divmod(len(item["planes"]), n)
        assert 0 < ch <= 36 and rem == 0
        src = spatial_tokens(item["planes"], ch, r, c)
        g["X"] = np.pad(src, ((0, 0), (0, 36 - ch)))
        g["X"][:, 36:] = src[:, -4:]
        g["X"][:, ch:36] = 0
        if item["lane"] == "go9_cn":
            g["G"][2] = 7.5 / 9
        if item["lane"] == "chess":
            for j, a in enumerate(item["legal"]):
                g["A_src"][j], g["A_dst"][j], g["A_type"][j] = decode_chess_action(
                    a, item["player"]
                )[:3]
        assert item["legal"] and (not gs or (r, c) == (gs[0]["R"], gs[0]["C"]))
        gs.append(g)
    L = max(len(g["legal"]) for g in gs)

    def pad(a):
        return np.pad(a, (0, L - len(a)))

    ans = {k: np.stack([g[k] for g in gs]) for k in ("X", "G")}
    ans.update(
        {k: np.stack([pad(g[k]) for g in gs]) for k in ("A_src", "A_dst", "A_type")}
    )
    ans["tok_mask"] = np.ones((len(gs), n), bool)
    ans["M"] = np.stack([np.arange(L) < len(g["legal"]) for g in gs])
    if "visit_probs" in rows[0]:
        ps = []
        for a in rows:
            q = dict(a["visit_probs"])
            p = np.asarray([q.get(i, 0.0) for i in a["legal"]], dtype=np.float32)
            assert np.isfinite(p).all() and (p >= 0).all() and p.sum() > 0
            ps.append(pad(p / p.sum()))
        ans["pi"] = np.stack(ps)
        ans["z"] = np.asarray([a["terminal_z"] for a in rows], np.float32)
        ans["end"] = np.asarray([a["finished"] for a in rows], bool)
    return dict(
        E=(r, c), **{k: torch.as_tensor(v, device="cuda") for k, v in ans.items()}
    )


def take(b, i):
    return {k: v if k == "E" else v.index_select(0, i) for k, v in b.items()}


def dataset():
    out = {}
    counts = {}
    for lane in FAMILY:

        def read(mode):
            with gzip.open(RUN / f"{lane}_{mode}.jsonl.gz") as f:
                return [json.loads(l) for l in f]

        def key(x):
            return (x["player"], tuple(x["planes"]), tuple(sorted(x["legal"])))

        a, b, t = [read(m) for m in ("fixed", "event", "test")]
        seen = set(map(key, a + b))
        clean = [x for x in t if key(x) not in seen]
        # Equal value-label and policy counts. Excess terminal labels are hidden.
        n = min(len(a), len(b))
        k = min(n, sum(x["finished"] for x in a), sum(x["finished"] for x in b))

        def select(rows):
            r = random.Random(168)
            r.shuffle(rows)
            z = [x for x in rows if x["finished"]][:k]
            used = {id(x) for x in z}
            return (
                z
                + [dict(x, finished=False) for x in rows if id(x) not in used][: n - k]
            )

        assert clean
        out[lane] = dict(
            fixed=batch(select(a)), event=batch(select(b)), test=batch(clean)
        )
        counts[lane] = dict(
            policy=n,
            value=k,
            excluded=len(t) - len(clean),
            heldout=len(clean),
            labelled=sum(x["finished"] for x in clean),
            terminal_games=[
                len({x["game_id"] for x in g if x["finished"]}) for g in (a, b, t)
            ],
        )
    return out, counts


def contrast(c):
    x = c.double() - c.double().mean(1, keepdim=True)
    g = x @ x.transpose(1, 2)
    s = torch.linalg.svdvals(x).square()
    v = s.sum(1, keepdim=True)
    p = s / v.clamp_min(1e-28)
    rank = torch.exp(-(p * p.clamp_min(1e-28).log()).sum(1)) * (v[:, 0] > 1e-24)
    return g, rank


def macro(lanes, field):
    family = {}
    for lane, r in lanes.items():
        if r[field] is not None:
            family.setdefault(FAMILY[lane], []).append(r[field])
    return float(np.mean([np.mean(v) for v in family.values()]))


@torch.inference_mode()
def validate(net, data, counts):
    net.eval()
    net.tr.record = True
    lanes = {}
    for lane, g in data.items():
        b = g["test"]
        out = net(b)
        c = out["capsules"]
        x, rx = contrast(net.tr.before)
        y, ry = contrast(c)
        mag = x.norm(dim=(1, 2))
        valid = mag > 1e-12
        diff = ((x - y).norm(dim=(1, 2)) / mag.clamp_min(1e-12))[valid]
        m = b["end"]
        mse = (out["value"][m] - b["z"][m]).square().mean().item() if m.any() else None
        ce = -(b["pi"] * out["logits"].log_softmax(-1)).sum(1).mean().item()
        # Remove spatially varying direct action information only.
        zero = dict(
            b,
            A_src=torch.full_like(b["A_src"], -1),
            A_dst=torch.full_like(b["A_dst"], -1),
        )
        flat = net(zero)
        ablate = -(b["pi"] * flat["logits"].log_softmax(-1)).sum(1).mean().item()
        flip = dict(b, **{k: b[k].flip(1) for k in ("A_src", "A_dst", "A_type", "M")})
        assert torch.allclose(
            net(flip)["logits"].flip(1), out["logits"], atol=2e-5, rtol=2e-5
        )
        lanes[lane] = dict(
            mse=mse,
            matched_mse=mse if counts[lane]["value"] else None,
            ce=ce,
            ablated_ce=ablate,
            rank_in=rx.mean().item(),
            rank=ry.mean().item(),
            rank_below6=int((ry < 6).sum()),
            degenerate=int((~valid).sum()),
            max_defect=diff.max().item() if diff.numel() else None,
        )
    net.tr.record = False
    b = data["gomoku15_omok"]["test"]
    b = take(b, torch.arange(32, device="cuda") % len(b["X"]))
    times = []
    for _ in range(70):
        torch.cuda.synchronize()
        t = time.perf_counter()
        net(b)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t))
    return dict(
        lanes=lanes,
        **{
            k: macro(lanes, k)
            for k in ("mse", "matched_mse", "ce", "ablated_ce", "rank")
        },
        latency_ms=np.percentile(times[20:], [50, 95]).tolist(),
        actions=b["M"].shape[1],
        max_defect=max(
            r["max_defect"] for r in lanes.values() if r["max_defect"] is not None
        ),
    )


def main(dataset_fn=dataset, arms=None, prefix=""):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    c = torch.randn(2, 16, 64)
    assert torch.equal(reflect(c, torch.zeros(2, 1, 64)), c - c.mean(1, keepdim=True))
    data, counts = dataset_fn()
    print(counts, flush=True)
    log = dict(
        counts=counts,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        runs=[],
    )
    for seed in (168, 169, 170):
        for flag, source in arms or [
            (True, "event"),
            (True, "fixed"),
            (False, "fixed"),
            (False, "event"),
        ]:
            torch.manual_seed(seed)
            net = make(flag)
            opt = torch.optim.AdamW(net.parameters(), lr=0.001)
            sched = np.random.default_rng(seed)
            torch.cuda.synchronize()
            start = time.perf_counter()
            losses = []
            for epoch in range(5):
                jobs = []
                for lane, g in data.items():
                    ids = sched.permutation(len(g[source]["X"]))
                    jobs.extend((lane, ids[k : k + 32]) for k in range(0, len(ids), 32))
                sched.shuffle(jobs)
                for lane, ids in jobs:
                    b = take(data[lane][source], torch.as_tensor(ids, device="cuda"))
                    r = net(b)
                    val = (r["value"] - b["z"]).square() * b["end"]
                    loss = (
                        -(b["pi"] * r["logits"].log_softmax(-1)).sum(1).mean()
                        + val.mean()
                    )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                losses.append(float(loss.detach()))
            torch.cuda.synchronize()
            secs = time.perf_counter() - start
            path = RUN / f"{prefix}model_{seed}_{int(flag)}_{source}.pt"
            torch.save(net.state_dict(), path)
            metrics = validate(net, data, counts)
            row = dict(
                seed=seed,
                reflected=flag,
                source=source,
                steps=len(jobs) * 5,
                seconds=secs,
                last_batch_loss=losses,
                sha256=digest(path),
                **metrics,
            )
            log["runs"].append(row)
            log["params"] = sum(p.numel() for p in net.parameters())
            log["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
            log["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
            print(
                seed,
                flag,
                source,
                *[
                    row[i]
                    for i in ("mse", "matched_mse", "rank", "latency_ms", "max_defect")
                ],
                flush=True,
            )
            (D / f"{prefix}training.json").write_text(
                json.dumps(log, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
