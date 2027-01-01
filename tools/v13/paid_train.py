"""Post-hoc January Reader training with held-out game-theoretic scoring."""

import hashlib
import json
import math
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from statistics import mean

from . import fusion_reader as f
from .dev_replay import BIN, BINARY, DEV, GAMES, OUT, digest, fingerprint, require

SEEDS = (4109201, 4109202, 4109203)
PLAN = "74f54f26fecdc2156bb4226f2ae0174b674cccfc98f23d46f6e99e0e7c03d0e6"
PANEL = "f44010745d26f0632169d63716393baa32ffa590f8e704bf4232ac44363eabcf"


def score(labels, probs, preds):
    err = []
    soft = []
    losses = []
    vary = 0
    for y, p, v in zip(labels, probs, preds, strict=True):
        require(
            len(y) == len(p) > 0
            and set(y) <= {-1, 0, 1}
            and all(z >= 0 for z in p)
            and math.isclose(sum(p), 1, abs_tol=1e-5)
            and math.isfinite(v),
            "bad probability or oracle",
        )
        best = max(y)
        losses.append(best - y[p.index(max(p))])
        soft.append(sum((best - q) * w for q, w in zip(y, p, strict=True)))
        err.append((v - best) ** 2)
        vary += int(best > min(y))
    return dict(
        n=len(err),
        vary=vary,
        regret=sum(losses),
        miss=sum(e > 0 for e in losses),
        soft=mean(soft),
        mse=mean(err),
    )


def aggregate(rows):
    families = {}
    for c in sorted({GAMES[k] for k in rows}):
        subset = [x for k, x in rows.items() if GAMES[k] == c]
        families[c] = dict(
            regret=mean(x["regret"] / x["n"] for x in subset),
            soft=mean(x["soft"] for x in subset),
            mse=mean(x["mse"] for x in subset),
        )
    return dict(
        lanes=rows,
        families=families,
        macro={
            k: mean(x[k] for x in families.values()) for k in ("regret", "soft", "mse")
        },
        total=sum(x["regret"] for x in rows.values()),
    )


def match(fits):
    require(
        len(fits) == 9
        and {(q["seed"], q["treatment"]) for q in fits}
        == {(s, m) for s in SEEDS for m in f.MODES},
        "missing fit",
    )
    require(
        all(q["verified_reload"] and q["steps"] == 255 for q in fits)
        and len({q["checkpoint"] for q in fits}) == 9,
        "checkpoint",
    )
    for s in SEEDS:
        require(
            len({(q["initial"], q["order"]) for q in fits if q["seed"] == s}) == 1,
            "unmatched",
        )


def exact(learn, train, path, dst):
    seen = set()
    counts = Counter()
    xs = {}
    ys = {}
    kept = {}
    blocked = {
        learn.symmetry_orbit_key_v174(k, r) for k, rows in train.items() for r in rows
    }
    with closing(learn.PlanesEncoder(BIN)) as enc:
        for i, r in enumerate(map(json.loads, path.read_text().splitlines())):
            k = r["lane"]
            state = enc.read(k, r["moves"])
            vals = dict(zip(r["legal"], r["values"], strict=True))
            require(
                not state["finished"]
                and state["player"] == r["player"]
                and len(vals) == len(state["legal"])
                and set(state["legal"]) == vals.keys(),
                "state mismatch",
            )
            key = learn.symmetry_orbit_key_v174(k, state)
            if key in blocked:
                counts["train"] += 1
                continue
            if key in seen:
                counts["repeat"] += 1
                continue
            seen.add(key)
            kept.setdefault(k, []).append(i)
            xs.setdefault(k, []).append(dict(state, lane=k))
            ys.setdefault(k, []).append([vals[a] for a in state["legal"]])
    require(len(xs) == 5 and len(seen) + sum(counts.values()) == 1280, "missing states")
    (dst / "kept.json").write_text(json.dumps(kept))
    batches = {k: learn.build_batch(rows) for k, rows in xs.items()}
    require(all("pi" not in g and "z" not in g for g in batches.values()), "leak")
    return (
        batches,
        ys,
        dict(
            kept=len(seen),
            train=counts["train"],
            repeat=counts["repeat"],
            key=fingerprint(kept),
        ),
    )


def train_reader(learn, source, seed, path):
    # Same optimizer and job construction as dev_learning.fit_masked. Trace actual steps.
    import numpy as np
    import torch
    from .l02_architectures import take

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = dict(mode="matched_mean", use_se=True, use_transformer=True)
    net = learn.ReaderV13(**cfg)
    h = hashlib.sha256()
    for name, val in net.state_dict().items():
        h.update(name.encode())
        h.update(val.contiguous().numpy().tobytes())
    net.cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=learn.LR)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    orders = []
    for epoch in range(learn.EPOCHS):
        jobs = []
        for k, b in source.items():
            idx = rng.permutation(len(b["X"]))
            for i in range(0, len(idx), learn.BATCH_SZ):
                jobs.append((k, idx[i : i + learn.BATCH_SZ]))
        rng.shuffle(jobs)
        for k, ip in jobs:
            bp = take(source[k], torch.as_tensor(ip, device="cuda"))
            logits, pred, *_ = net(bp)
            loss = (
                -(bp["pi"] * logits.log_softmax(1)).sum(1)
                + (pred - bp["z"]).square() * bp["end"]
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            orders.append((epoch, k, ip.tolist()))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    require(sum(len(ip) for _, _, ip in orders) == 3025 * 5, "row budget")
    (path.with_suffix(".order")).write_text(json.dumps(orders))
    torch.save(
        {
            "cfg": dict(**cfg, seed=seed, teacher_free=True),
            "model_state_dict": net.state_dict(),
        },
        path,
    )
    del opt
    rec = dict(
        initial=h.hexdigest(),
        train_s=elapsed,
        order=fingerprint(orders),
        steps=len(orders),
        checkpoint=digest(path),
        peak_mib=torch.cuda.max_memory_reserved() / 2**20,
    )
    return net, cfg, rec


def run(dst):
    import torch
    from . import dev_learning as learn

    plan = dst.parent / "protocol.txt"
    panel = OUT / "jan01/eight/new/panel.jsonl"
    require(
        digest(plan) == PLAN
        and digest(panel) == PANEL
        and digest(BIN) == BINARY
        and torch.cuda.is_available(),
        "inputs",
    )
    dst.mkdir()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train, test, tr, ev = f.panel()
    train[f.LANE].extend(r for r, c in tr)
    require(
        sum(map(len, train.values())) == 3025
        and sum(map(len, test.values())) == 3542
        and len(tr) == 9
        and len(ev) == 6
        and (learn.LR, learn.EPOCHS, learn.BATCH_SZ) == (0.001, 5, 64),
        "design",
    )
    source = {k: learn.build_batch(rows) for k, rows in train.items()}
    ordinary = {k: learn.evaluation_batch(rows) for k, rows in test.items()}
    hard = learn.build_batch([dict(r, visit_probs=c["target"]) for r, c in ev])
    batches, ys, checked = exact(learn, train, panel, dst)
    baseline = source[f.LANE]["pi"].clone()
    gold = learn.build_batch(
        [dict(r, visit_probs=f.policy("proof", r, c)) for r, c in tr]
    )["pi"]
    target = torch.zeros_like(baseline[-9:])
    target[:, : gold.shape[1]] = gold
    require(
        float((baseline[-9:] * target).sum()) == 0 and float(target.sum()) == 9, "proof"
    )
    result = dict(
        **DEV,
        post_hoc=True,
        plan=PLAN,
        source=digest(Path(__file__)),
        cert=f.CERT,
        panel=PANEL,
        training=fingerprint(train),
        test=fingerprint(test),
        training_panel=digest(f.PANEL / "panel.json"),
        binary=BINARY,
        rows=3025,
        ordinary=3542,
        heldout=checked,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        seeds=SEEDS,
        fits=[],
    )
    print("ready", checked, flush=True)
    for i, seed in enumerate(SEEDS):
        for m in f.MODES[i:] + f.MODES[:i]:
            source[f.LANE]["pi"].copy_(baseline)
            if m != "visit":
                source[f.LANE]["pi"][-9:] = target if m == "proof" else 0.0
            path = dst / f"{seed}-{m}.pt"
            trained, cfg, rec = train_reader(learn, source, seed, path)
            first = learn.predictive_metrics(trained, ordinary)
            del trained
            net = learn.ReaderV13(**cfg)
            net.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)[
                    "model_state_dict"
                ],
                strict=True,
            )
            net.cuda().eval()
            second = learn.predictive_metrics(net, ordinary)
            require(
                all(
                    abs(first["lanes"][k][q] - second["lanes"][k][q]) < 1e-6
                    for k in ordinary
                    for q in ("ce", "mse")
                ),
                "reload",
            )
            with torch.inference_mode():
                lp = net(hard)[0].log_softmax(1)
                proof_ce = float(-(lp * hard["pi"]).sum(1).mean())
                hits = int((lp.argmax(1) == hard["pi"].argmax(1)).sum())
                rows = {}
                traces = {}
                for k, b in batches.items():
                    logit, v, *_ = net(b)
                    p = logit.masked_fill(~b["M"], -torch.inf).softmax(1).cpu().tolist()
                    preds = v.cpu().tolist()
                    probs = [px[: len(y)] for px, y in zip(p, ys[k], strict=True)]
                    rows[k] = score(ys[k], probs, preds)
                    traces[k] = dict(p=probs, v=preds, y=ys[k])
            del net
            raw = path.with_suffix(".scores")
            raw.write_text(json.dumps(traces, allow_nan=False))
            rec.update(
                seed=seed,
                treatment=m,
                verified_reload=True,
                general=second,
                proof_ce=proof_ce,
                hits=hits,
                exact=aggregate(rows),
                prediction=digest(raw),
            )
            print(m, seed, rec["steps"], rec["exact"]["macro"], flush=True)
            result["fits"].append(rec)
            (dst / "partial.json").write_text(json.dumps(result, allow_nan=False))
    match(result["fits"])
    (dst / "TRAIN.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))
