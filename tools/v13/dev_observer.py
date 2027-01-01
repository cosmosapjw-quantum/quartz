"""CPU-only feedback experiment on frozen dev trajectories. No controller writes."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

from .dev_replay import (
    DEV,
    GAMES,
    MODELS,
    OUT,
    digest,
    encode,
    fingerprint,
    require,
    schedule,
)

DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-v13-dev-20261230"
PIN = "5382325bbe12345cc1119542faaadacc02a3340f6595875a7b5820082f10a225"
KINDS = ("lstm", "plastic_ctm", "cmm_koopman")
ACTIONS = ("CpuFastBlock", "FocusTop2Block", "GpuEval")
FIELDS = (
    "top_before",
    "top_after",
    "value_before",
    "value_after",
    "action",
    "sims",
    "observed",
)


def signals(blocks):
    """Use only through-block information. q denotes just-executed action."""
    require(len(blocks) == 10, "expected ten actual virtual blocks")
    prev = None
    top_ids = set()
    n_flips, n_sims, n_obs, abs_delta = 0, 0, 0, 0.0
    features, targets = [], []
    for t, b in enumerate(blocks, 1):
        u, v = b["value_before"], b["value_after"]
        a, z = b["top_before"], b["top_after"]
        if prev is not None:
            require(prev == (a, u), "discontinuous telemetry")
        require(-1 <= u <= 1 and -1 <= v <= 1 and b["sims"] > 0, "invalid telemetry")
        prev = z, v
        switched = int(a != z)
        delta = (v - u) / 2
        n_flips += switched
        n_obs += int(b["observed"])
        n_sims += b["sims"]
        abs_delta += abs(delta)
        revisit = int(z in top_ids)
        top_ids.add(z)
        features.append(
            [
                u,
                v,
                delta,
                abs(delta),
                switched,
                n_flips / t,
                abs_delta / t,
                b["sims"] / n_sims,
                1 / t,
                math.log1p(t),
                math.log1p(n_sims),
                n_obs / t,
                int(b["observed"]),
                revisit,
                len(top_ids) / t,
                abs(v),
                *[int(b["action"] == act) for act in ACTIONS],
            ]
        )
        require(b["action"] in ACTIONS, "unknown action")
        targets.append([switched, delta])
    return features[:-1], targets[1:]


def collect():
    path = DOC / "results.json"
    require(digest(path) == PIN, "dev results changed")
    published = [
        d for d in json.loads(path.read_text())["diagnostic_runs"] if d["mode"] == "gpu"
    ]
    expected = {r["pairs_sha256"]: r["blocks_sha256"] for r in published}
    require(len(expected) == 5, "expected five GPU traces")
    groups = {}
    counts = Counter()
    for pairs in sorted(OUT.glob("dev-gpu-*/pairs.jsonl")):
        sha = digest(pairs)
        if sha not in expected:
            continue
        files = sorted(pairs.parent.glob("*.blocks"))
        require(
            fingerprint({p.name: digest(p) for p in files}) == expected.pop(sha),
            "trace digest",
        )
        cache = {}
        seen = set()
        for r in map(json.loads, pairs.read_text().splitlines()):
            if r["clock"] != "virtual":
                continue
            require(all(r[k] == v for k, v in DEV.items()), "scope")
            model, lane, j, arm = r["model"], r["lane"], r["j"], r["arm"]
            slot, server = r["slot"], r["server"]
            require(
                model in MODELS
                and lane in GAMES
                and j in range(4)
                and slot in range(4)
                and server == slot % 2
                and schedule(j)[slot] == arm,
                "replay order",
            )
            require(
                r["line"] == 4 + 2 * j + slot // 2
                and r["request"]["seed"] == 2026122050 + j,
                "invalid block pointer",
            )
            file = pairs.parent / f"{model}-{lane}-{server}.blocks"
            if file not in cache:
                cache[file] = file.read_text().splitlines()
            blocks = json.loads(cache[file][r["line"]])
            key = (model, lane, j, arm)
            require((key, server) not in seen, "duplicate occurrence")
            seen.add((key, server))
            telemetry = [{k: b[k] for k in FIELDS} for b in blocks]
            require(
                sum(b["sims"] for b in blocks) == r["response"]["sims_total"],
                "sim mismatch",
            )
            group = (fingerprint([lane, r["request"]["moves"]]), telemetry)
            require(
                groups.setdefault(key, group) == group,
                "non-timing divergence across repeats",
            )
            counts[key] += 1
        require(len(seen) == 288, "partial GPU run")
    require(
        not expected and len(groups) == 144 and set(counts.values()) == {10}, "coverage"
    )
    return groups


# Recurrent cores adapted from Origin166 train_observers166.py, blob 6aeecdfd.
# Only two outputs have labels here. No shipping weights are read or written.
class Feedback(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "lstm":
            self.input = nn.Linear(19, 128)
            self.recurrent = nn.Linear(32, 128, bias=False)
        elif kind == "plastic_ctm":
            self.input = nn.Linear(51, 32)
            self.private = nn.Parameter(torch.randn(32, 4) * 0.25)
            self.shift = nn.Parameter(torch.zeros(32))
            self.register_buffer(
                "decay", torch.linspace(math.log(0.50), math.log(0.95), 32).exp()
            )
            self.register_buffer("partner", (torch.arange(32) * 7 + 3) % 32)
        elif kind == "cmm_koopman":
            self.input = nn.Linear(19, 16)
            self.qkv = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(3)])
        else:
            raise ValueError(kind)
        self.read = nn.Linear(32, 2)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                sd = (
                    0.12
                    if kind == "cmm_koopman"
                    or (kind == "plastic_ctm" and layer is self.read)
                    else 0.10
                )
                nn.init.normal_(layer.weight, std=sd)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        # x[:,t] includes the change just observed. Feedback for t-1 is now known.
        n = x.shape[0]
        h, c = x.new_zeros(n, 32), x.new_zeros(n, 32)
        hist, fast = x.new_zeros(n, 32, 4), x.new_zeros(n, 32, 8)
        stm, ltm = x.new_zeros(n, 4, 16), x.new_zeros(n, 4, 16)
        outputs = []
        for t, row in enumerate(x.unbind(1)):
            if self.kind == "lstm":
                i, f, g, o = (self.input(row) + self.recurrent(h)).chunk(4, dim=1)
                c = f.sigmoid() * c + i.sigmoid() * g.tanh()
                h = o.sigmoid() * c.tanh()
            elif self.kind == "plastic_ctm":
                if t:
                    err = (row[:, 2] - outputs[-1][:, 1].detach()).clamp(-1, 1)
                    fast = (
                        0.85 * fast
                        + 0.10
                        * err[:, None, None]
                        * z.detach()[:, :, None]
                        * phi[:, None, :]
                    )
                    fast = (
                        fast
                        / (2 * fast.flatten(1).norm(dim=1)).clamp_min(1)[:, None, None]
                    )
                phi = row[:, :8] / row[:, :8].norm(dim=1, keepdim=True).clamp_min(1)
                a = self.input(torch.cat([row, h], 1)) + (fast * phi[:, None, :]).sum(2)
                hist = torch.cat([a.unsqueeze(2), hist[:, :, :-1]], 2)
                z = ((hist * self.private).sum(2) + self.shift).tanh()
                h = self.decay * h + (1 - self.decay) * z * z[:, self.partner]
            else:
                enc = (self.input(row) + 0.3 * ltm.mean(1)).tanh()
                stm = torch.cat([enc.unsqueeze(1), stm[:, :-1]], 1)
                q, k, v = self.qkv
                att = ((q(ltm) @ k(stm).transpose(1, 2)) / 4).softmax(-1)
                ltm = (0.85 * ltm + 0.15 * (att @ v(stm))).tanh()
                h = torch.cat([stm.mean(1), ltm.mean(1)], 1)
            raw = self.read(h)
            outputs.append(torch.stack([raw[:, 0].sigmoid(), raw[:, 1].tanh()], 1))
        return torch.stack(outputs, dim=1)


def history_weights(ids):
    counts = Counter(ids)
    return torch.tensor(
        [1 / (len(counts) * counts[i]) for i in ids], dtype=torch.float32
    )


def split(keys, ids, family):
    tr = [i for i, k in enumerate(keys) if GAMES[k[1]] != family]
    te = [i for i, k in enumerate(keys) if GAMES[k[1]] == family]
    require(
        tr and te and not {ids[i] for i in tr}.intersection(ids[i] for i in te),
        "fold leakage",
    )
    return tr, te


def fit(kind, x, y, w):
    # Fixed Origin166 LOFGO schedule. At most 128 trajectories per fold.
    torch.manual_seed(16640)
    net = Feedback(kind)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    for _ in range(65):
        opt.zero_grad(set_to_none=True)
        yhat = net(x)
        losses = F.binary_cross_entropy(yhat[..., 0], y[..., 0], reduction="none")
        losses += (yhat - y).square().sum(2)
        loss = (w * losses.mean(1)).sum()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
    return net.eval()


def stat(x, y, w, test):
    # Train-only, transition-conditioned empirical proportions and mean change.
    mean = (y.mean(1) * w[:, None]).sum(0)
    estimates = []
    for flip in (0, 1):
        mask = w[:, None] * (x[..., 4] == flip)
        estimates.append(
            (y * mask[..., None]).sum((0, 1)) / mask.sum() if mask.sum() else mean
        )
    return torch.stack(estimates)[test[..., 4].long()]


def mixture(predictions, x):
    """Equal prior at every root. At t, the realized event for t-1 is x[t,4]."""
    experts = torch.stack(predictions, dim=2).double()
    require(torch.isfinite(experts).all().item(), "nonfinite expert")
    prob = experts[..., 0]
    require(((prob > 0) & (prob < 1)).all().item(), "strict likelihood required")
    seen = x[:, 1:, 4, None].double()
    log_lik = torch.where(seen.bool(), prob[:, :-1].log(), (-prob[:, :-1]).log1p())
    initial = torch.zeros_like(prob[:, :1])
    weights = torch.cat([initial, log_lik.cumsum(1)], dim=1).softmax(-1)
    return (weights[..., None] * experts).sum(2)


def nll(pred, truth):
    p = pred[..., 0].double()
    return -torch.where(truth[..., 0].bool(), p.log(), (-p).log1p())


def metrics(pred, truth, weights):
    require(
        pred.shape == truth.shape and torch.isfinite(pred).all().item(),
        "prediction failure",
    )
    err = pred - truth
    return dict(
        nats_per_transition=float((weights * nll(pred, truth).mean(1)).sum()),
        brier=float((weights * err[..., 0].square().mean(1)).sum()),
        delta_value_mae=float((weights * 2 * err[..., 1].abs().mean(1)).sum()),
        flip_rate=float((weights * truth[..., 0].mean(1)).sum()),
    )


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    groups = collect()
    keys = sorted(groups)
    ids = [groups[k][0] for k in keys]
    features, targets = zip(*(signals(groups[k][1]) for k in keys))
    x, y = torch.tensor(features), torch.tensor(targets)
    root = OUT / "p01/observer"
    require(root.resolve() == root, "unexpected output directory")
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=root, prefix="observer-"))
    print(out, flush=True)
    result = dict(
        **DEV,
        script_sha256=digest(Path(__file__)),
        archive_manifest_sha256=PIN,
        device="cpu",
        torch=str(torch.__version__),
        training_seed=16640,
        epochs=65,
        held_out="entire_family",
        weighting="equal histories within each family, macro family",
        histories=len(set(ids)),
        series=len(keys),
        transitions=len(keys) * 9,
        virtual_occurrences=len(keys) * 10,
        folds={},
        parameters={},
        checkpoints={},
    )
    records = []
    for family in sorted(set(GAMES.values())):
        tr, te = split(keys, ids, family)
        w = history_weights([ids[i] for i in tr])
        v = history_weights([ids[i] for i in te])
        forecast = {
            "stat_lag": stat(x[tr], y[tr], w, x[te]),
            "stat_unconditional": (y[tr].mean(1) * w[:, None]).sum(0).expand_as(y[te]),
        }
        for kind in KINDS:
            net = fit(kind, x[tr], y[tr], w)
            result["parameters"][kind] = sum(p.numel() for p in net.parameters())
            file = out / f"{family}-{kind}.pt"
            torch.save(
                dict(**DEV, model=net.state_dict(), family=family, kind=kind), file
            )
            restored = Feedback(kind)
            restored.load_state_dict(
                torch.load(file, weights_only=True, map_location="cpu")["model"]
            )
            with torch.no_grad():
                forecast[kind] = net(x[te])
                require(
                    torch.equal(restored(x[te]), forecast[kind]),
                    "checkpoint verification",
                )
                for j in range(1, x.shape[1]):
                    torch.testing.assert_close(net(x[te, :j]), forecast[kind][:, :j])
            result["checkpoints"][file.name] = digest(file)
        # Post-hoc diagnostic added after the primary comparison. Never selects an expert.
        parts = [forecast[k] for k in ("stat_lag", *KINDS)]
        mix = mixture(parts, x[te])
        regret = nll(mix, y[te]).sum(1) - torch.stack(
            [nll(f, y[te]).sum(1) for f in parts]
        ).amin(0)
        require(float(regret.max()) <= math.log(len(parts)) + 1e-10, "log score bound")
        forecast["posthoc_mixture"] = mix
        scores = {k: metrics(pred, y[te], v) for k, pred in forecast.items()}
        result["folds"][family] = dict(
            train_series=len(tr),
            test_series=len(te),
            test_histories=len(set(ids[i] for i in te)),
            scores=scores,
            max_mixture_regret_nats=float(regret.max()),
        )
        for pos, i in enumerate(te):
            records.append(
                dict(
                    **DEV,
                    key=keys[i],
                    history=ids[i],
                    truth=y[i].tolist(),
                    pred={k: p[pos].tolist() for k, p in forecast.items()},
                )
            )
        print(family, {k: round(a["brier"], 5) for k, a in scores.items()}, flush=True)
    folds = result["folds"]
    result["macro"] = {
        k: {
            m: sum(z["scores"][k][m] for z in folds.values()) / len(folds)
            for m in scores[k]
        }
        for k in scores
    }
    result["family_brier_wins_vs_stat_lag"] = {
        k: sum(
            z["scores"][k]["brier"] < z["scores"]["stat_lag"]["brier"]
            for z in folds.values()
        )
        for k in (*KINDS, "posthoc_mixture")
    }
    pred_file = out / "predictions.jsonl"
    pred_file.write_text("".join(encode(r) + "\n" for r in records))
    result["predictions_sha256"] = digest(pred_file)
    report = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    (out / "observer.json").write_text(report)
    print(encode(result["macro"]), flush=True)


if __name__ == "__main__":
    run()
