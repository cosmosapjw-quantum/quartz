"""Paired same-initialization CLIPR-Net fits on a common CC core plus proof examples."""

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import time
from . import (
    a4_data as a,
    a3_model as prior,
    a3_rescore as real,
    alpha_learn as old,
    joint_heads as h,
    dev_replay as d,
)
from .dev_replay import require, digest, fingerprint
from .paid_train import SEEDS

MODES = ("CC", "PR", "TR")


def metadata():
    return json.loads((a.DOC / "DATA.json").read_text())


def split(learn):
    raw = json.loads((a.DOC / "rows.json").read_text())
    require(fingerprint(raw) == metadata()["panel"], "panel")
    seen = set()
    tr = {k: [] for k in a.LANES}
    ev = {k: [] for k in a.LANES}
    with closing(learn.PlanesEncoder(d.BIN)) as enc:
        for r in raw:
            k = r["lane"]
            m = r["moves"]
            row = enc.read(k, m)
            key = learn.symmetry_orbit_key_v174(k, row)
            require(
                key[2] == r["orbit"]
                and key not in seen
                and row["legal"] == [x[0] for x in r["bounds"]]
                and row["player"] == r["player"],
                "misalignment",
            )
            seen.add(key)
            pi, cert = a.prev.targets(r["visits"], r["bounds"])
            require(
                all(r[f] == v for f, v in cert.items())
                and r["value"] == h.project(r["z"], r["bounds"]),
                "proof",
            )
            state = dict(row, lane=k, ply=len(m), terminal_z=r["value"], finished=True)
            if r["role"] == "train" and 0 <= r["gid"] < 72:
                tr[k].append((state, pi))
            else:
                require(r["role"] == "eval" and 72 <= r["gid"] < 96, "split")
                ev[k].append((state, r))
    require(
        sum(map(len, tr.values())) == metadata()["stats"]["train"]["positive"]
        and sum(map(len, ev.values())) == metadata()["stats"]["eval"]["positive"],
        "counts",
    )
    return tr, ev


def gradient(rows):
    # For a shared forward softmax, g_PR-g_TR = TR - PR on the logits.
    diffs = []
    for _, p in rows:
        keys = set(p["PR"]) | set(p["TR"])
        a, b = p["PR"], p["TR"]
        require(
            {i for i in keys if a.get(i, 0) == max(a.values())}
            == {i for i in keys if b.get(i, 0) == max(b.values())},
            "optimal set",
        )
        diffs.append(sum(abs(float(a.get(i, 0) - b.get(i, 0))) for i in keys))
    return dict(rows=len(rows), changed=sum(v > 0 for v in diffs), l1_sum=sum(diffs))


def challenge(net, learn, ev):
    import torch

    points = []
    for k, rows in ev.items():
        if not rows:
            continue
        b = learn.build_batch([r for r, _ in rows])
        logits, v, *_ = net(b)
        for (r, y), j, probs, value in zip(
            rows,
            logits.argmax(1).tolist(),
            logits.log_softmax(1).tolist(),
            v.tolist(),
            strict=True,
        ):
            i = r["legal"][j]
            best = max(lo for _, lo, _ in y["bounds"])
            lower = dict((u, lo) for u, lo, hi in y["bounds"])[i]
            points.append(
                dict(
                    lane=k,
                    gid=y["gid"],
                    orbit=y["orbit"],
                    action=i,
                    strict=y["strict"],
                    regret=best - lower,
                    hit=i == y["corrected"],
                    best=lower == best,
                    unique=y["survivors"] == 1,
                    value=value,
                    sqerr=(value - y["value"]) ** 2,
                    nll=-probs[r["legal"].index(y["corrected"])]
                    if y["strict"]
                    else None,
                )
            )
    strong = [p for p in points if p["strict"]]
    require(
        len(strong) == metadata()["stats"]["eval"]["strict"]
        and len(points) == metadata()["stats"]["eval"]["positive"]
        and torch.cuda.is_available(),
        "challenge",
    )
    return dict(
        hits=sum(p["hit"] for p in strong),
        best=sum(p["best"] for p in strong),
        unique=sum(p["hit"] and p["unique"] for p in strong),
        nll=mean(p["nll"] for p in strong) if strong else None,
        mse=mean(p["sqerr"] for p in strong),
        points=points,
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
        packed = torch.as_tensor(np.concatenate([ip for _, ip in jobs]), device="cuda")
        offset = 0
        for k, ip in jobs:
            bp = take(source[k], packed.narrow(0, offset, len(ip)))
            offset += len(ip)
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
    require(
        sum(len(ip) for _, _, ip in orders)
        == sum(len(x["X"]) for x in source.values()) * 5,
        "row budget",
    )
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

    require(
        torch.cuda.is_available()
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        and (learn.LR, learn.BATCH_SZ, learn.EPOCHS) == (0.001, 64, 5),
        "fixed CUDA configuration",
    )
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dst.mkdir()
    base = json.loads((old.ROOT / "fit/TRAIN.json").read_text())
    train, test, hard, defenses = h.f.panel()
    train[h.f.LANE].extend(r for r, _ in hard)
    require(
        fingerprint(train) == base["training"]
        and fingerprint(test) == base["test"]
        and digest(d.BIN) == d.BINARY
        and digest(h.verify.PANEL) == base["panel"],
        "frozen",
    )
    cc, labels = old.derive(train, hard)
    require(labels == json.loads((old.ROOT / "fit/labels.json").read_text()), "labels")
    tr, ev = split(learn)
    historic, _ = prior.split(learn)
    frozen = {
        k: rows + [prior.apply_pi(r, p["CC"]) for r, p in historic.get(k, [])]
        for k, rows in cc["CC"].items()
    }
    require(
        fingerprint(frozen)
        == json.loads((a.prev.DOC / "MODEL.json").read_text())["training"],
        "parent",
    )
    combined, data = prior.pack(learn, frozen, tr)
    hashes = {
        m: fingerprint({k: [b["z"].tolist(), b["pi"].tolist()] for k, b in bs.items()})
        for m, bs in data.items()
    }
    require(len(set(hashes.values())) == 3, "intervention")
    ordinary = {k: learn.evaluation_batch(rows) for k, rows in test.items()}
    bb = learn.build_batch([dict(r, visit_probs=c["target"]) for r, c in defenses])
    _, _, checked = h.exact(learn, combined, h.verify.PANEL, dst)
    ids = json.loads((dst / "kept.json").read_text())
    batches, evidence = real.prepare(learn, ids, h.verify.PANEL)
    require(
        fingerprint(evidence)
        == json.loads((a.prev.DOC / "RESCORE.json").read_text())["inputs"],
        "real ply",
    )
    require(checked == base["heldout"], "exact split")
    result = dict(
        **d.DEV,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        source=digest(Path(__file__)),
        panel=metadata()["panel"],
        inputs=fingerprint(evidence),
        grad={k: gradient(rr) for k, rr in tr.items()},
        training=fingerprint(combined),
        test=base["test"],
        rows=sum(map(len, combined.values())),
        heldout=checked,
        loss_hashes=hashes,
        fits=[],
    )
    print("ready", result, flush=True)
    for i, seed in enumerate(SEEDS):
        for m in MODES[i:] + MODES[:i]:
            path = dst / f"{seed}-{m}.pt"
            net, cfg, rec = train_reader(learn, data[m], seed, path)
            fresh = learn.ReaderV13(**cfg)
            fresh.load_state_dict(
                torch.load(path, weights_only=True, map_location="cpu")[
                    "model_state_dict"
                ],
                strict=True,
            )
            require(
                all(
                    torch.equal(v.cpu(), fresh.state_dict()[k])
                    for k, v in net.state_dict().items()
                ),
                "reload",
            )
            del net
            net = fresh.cuda().eval()
            ordinary_result = learn.predictive_metrics(net, ordinary)
            with torch.inference_mode():
                probe = challenge(net, learn, ev)
                oldhits = int((net(bb)[0].argmax(1) == bb["pi"].argmax(1)).sum())
                exact, traces = real.score(net, batches, 1)
            del net, fresh
            raw = path.with_suffix(".scores")
            raw.write_text(d.encode(traces))
            rec.update(
                seed=seed,
                treatment=m,
                loss_hash=hashes[m],
                verified_reload=True,
                general=ordinary_result,
                challenge=probe,
                oldhits=oldhits,
                exact=exact,
                prediction=digest(raw),
            )
            result["fits"].append(rec)
            (dst / "partial.json").write_text(d.encode(result))
            print(
                m, seed, rec["steps"], rec["exact"]["macro"], probe["hits"], flush=True
            )
        group = result["fits"][-3:]
        require(
            len({(r["order"], r["initial"], r["steps"]) for r in group}) == 1
            and group[0]["initial"]
            == next(r["initial"] for r in base["fits"] if r["seed"] == seed),
            "pairing",
        )
    (dst / "MODEL.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    (dst / "partial.json").unlink()


if __name__ == "__main__":
    run(a.ROOT / "signal/fit")
