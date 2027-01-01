"""Matched CUDA proof and opponent controls, profiling and reload verification."""

from collections import Counter
from contextlib import closing
from pathlib import Path
from time import monotonic_ns
import gzip
import json
from . import a6_play as a, a6_proof as p
from .dev_replay import digest, encode, require, fingerprint

ROOT = p.ROOT
DST = ROOT / "mix"


def games(mode):
    contract = a.c.tr.read(ROOT / mode / "plan.json")
    require(
        contract["binary"] == digest(a.binary()) and contract["mode"] == mode, "binary"
    )
    for j, (i, seat, actors, clock) in enumerate(
        a.jobs(mode, bool(contract["stockfish"]))
    ):
        op = contract["ops"][mode][i]
        h = fingerprint([contract, i, seat, actors, clock])
        game = a.f.load(ROOT / mode / f"game{j:03d}.gz", h, op["opening_hash"], seat)
        require(
            game["actors"] == list(actors)
            and game["clock"] == clock
            and game["winner"] in (-1, 0, 1),
            "incomplete",
        )
        yield op, game


def thin(seq, n):
    require(type(n) is int and 0 < n <= len(seq), "paired games need work")
    return [seq[(2 * i + 1) * len(seq) // (2 * n)] for i in range(n)]


def rows_for(g, op, enc, learn):
    import chess

    ids = list(op["indices"])
    board = chess.Board()
    for move in op["moves"]:
        board.push_uci(move)
    items = []
    for t in g["turns"]:
        require(
            t["side"] == (1 if board.turn else -1)
            and t["actor"] == g["actors"][int(t["side"] != g["seat"])],
            "actor",
        )
        if t["actor"] in ("G1", "clone") and t["sims"] > 0:
            row = enc.read("chess", ids)
            require(
                t["orbit"] == learn.symmetry_orbit_key_v174("chess", row)[2]
                and row["player"] == t["side"]
                and t["idx"] in row["legal"]
                and all(k in row["legal"] and 0 <= v <= 1 for k, v in t["pi"])
                and abs(sum(q for _, q in t["pi"]) - 1) < 1e-5,
                "target",
            )
            items.append(
                dict(
                    row,
                    lane="chess",
                    ply=len(ids),
                    finished=True,
                    visit_probs=t["pi"],
                    terminal_z=g["winner"] * t["side"],
                )
            )
        board.push_uci(t["move"])
        ids.append(t["idx"])
    require(
        a.c.outcome(board, enc.read("chess", ids)) == g["winner"], "target terminal"
    )
    return items


def proof(part):
    path = ROOT / "proof" / (part + ".gz")
    meta = a.c.tr.read(ROOT / "proof/PROOF.json")
    require(
        meta["binary"] == digest(a.binary())
        and digest(path) == meta["parts"][part]["raw"],
        "proof binding",
    )
    return json.loads(gzip.decompress(path.read_bytes()))


def build(learn):
    pools = {}
    stats = []
    with closing(learn.PlanesEncoder(a.binary())) as enc:
        for op, g in games("mix"):
            key = (g["index"], g["seat"], g["actors"][1])
            xs = rows_for(g, op, enc, learn)
            pools[key] = xs
            stats.append(
                dict(
                    key=list(key),
                    n=len(xs),
                    wdl=g["winner"] * g["seat"],
                    targets=dict(Counter(str(x["terminal_z"]) for x in xs)),
                )
            )
    data = {"S": [], "M": []}
    counts = Counter()
    for i in range(4):
        for seat in (-1, 1):
            n = min(len(pools[i, seat, op]) for op in ["clone", "sf"])
            for arm in data:
                op = "sf" if arm == "M" and i % 2 == 0 else "clone"
                data[arm].extend(thin(pools[i, seat, op], n))
                counts[arm + "/" + op] += n
    return data, dict(rows=counts, games=stats)


def loss_terms(logits, b, values):
    ce = -(b["pi"] * logits.log_softmax(1)).sum(1)
    mse = (values - b["z"]).square()
    return ce, mse


def metrics(net, test):
    import torch
    from .l02_architectures import take

    net.eval()
    with torch.no_grad():
        result = []
        for ix in torch.arange(len(test["pi"]), device="cuda").split(64):
            b = take(test, ix)
            logits, v, *_ = net(b)
            ce, mse = loss_terms(logits, b, v)
            logp = logits.log_softmax(1)
            mask = b["pi"] > 0
            hit = mask.gather(1, logits.argmax(1, keepdim=True)).flatten()
            result.append(
                torch.stack(
                    [
                        ce,
                        mse,
                        v,
                        (logp.exp() * mask).sum(1),
                        hit.float(),
                        -(logp.exp() * logp).sum(1),
                    ],
                    1,
                )
            )
        r = torch.cat(result)
        require(torch.isfinite(r).all().item(), "nonfinite metric")
        return dict(
            zip(
                ["ce", "mse", "mean_value", "mate_mass", "top1", "entropy"],
                r.mean(0).tolist(),
                strict=True,
            )
        )


def fit(arm, rows, natural, base, learn, test):
    import torch
    from .l02_architectures import take

    torch.manual_seed(p.SEED)
    net = learn.ReaderV13()
    net.load_state_dict(base["model_state_dict"], strict=True)
    net.cuda()
    before = metrics(net, test)
    net.train()
    optim = torch.optim.AdamW(net.parameters(), lr=learn.LR)
    batch = learn.build_batch(rows)
    order = torch.randperm(len(rows), device="cuda")
    losses = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = monotonic_ns()
    for ix in order.split(learn.BATCH_SZ):
        b = take(batch, ix)
        logits, v, *_ = net(b)
        ce, mse = loss_terms(logits, b, v)
        vals = ce + mse
        if arm == "M0":
            vals = vals * (ix < natural)
        loss = vals.mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        losses.append(loss.item())
    torch.cuda.synchronize()
    dt = monotonic_ns() - start
    peak = torch.cuda.max_memory_allocated()
    scores = metrics(net, test)
    path = DST / (arm + ".pt")
    state = net.state_dict()
    changed = sum(
        not torch.equal(t.cpu(), base["model_state_dict"][k]) for k, t in state.items()
    )
    require(changed > 0, "unchanged")
    torch.save(dict(model_state_dict=state, cfg=base["cfg"]), path)
    torch.save(
        dict(
            optimizer=optim.state_dict(),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
            order=order,
            epoch=1,
            model=digest(path),
            rows=fingerprint(rows),
        ),
        DST / (arm + ".resume"),
    )
    restored = learn.ReaderV13().cuda()
    restored.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"],
        strict=True,
    )
    require(
        scores == metrics(restored, test)
        and all(torch.equal(z, restored.state_dict()[k]) for k, z in state.items()),
        "reload",
    )
    return dict(
        sha=digest(path),
        resume=digest(DST / (arm + ".resume")),
        seconds=dt * 1e-9,
        allocated_bytes=peak,
        losses=losses,
        changed=changed,
        tensors=len(state),
        nparams=sum(t.numel() for t in net.parameters()),
        width=net.width,
        order=fingerprint(order.tolist()),
        rows=fingerprint(rows),
        before=before,
        heldout=scores,
    )


def main():
    import torch
    from . import dev_learning as learn

    a.c.tr.configure()
    torch.set_num_threads(1)
    data, stats = build(learn)
    x = proof("train")
    y = proof("test")

    def key(r):
        return learn.symmetry_orbit_key_v174("chess", r)[2]

    require(
        not set(map(key, x + data["M"] + data["S"])) & set(map(key, y)), "proof split"
    )
    test = learn.build_batch(y)
    path, h = a.bases()["G1"]
    init = torch.load(path, map_location="cpu", weights_only=True)
    report = dict(
        source=digest(Path(__file__)),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        seed=p.SEED,
        base=h,
        natural=len(data["M"]),
        proof=len(x),
        holdout=len(y),
        stats=stats,
        arms={},
    )
    for arm in ("M", "S", "M0"):
        rows = data[arm[0]] + x
        r = fit(arm, rows, len(data["M"]), init, learn, test)
        report["arms"][arm] = r
        print(arm, r, flush=True)
    arms = report["arms"]
    require(
        len({r["order"] for r in arms.values()}) == 1
        and arms["M"]["rows"] == arms["M0"]["rows"],
        "matched",
    )
    (DST / "FIT.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    (DST / "rows.gz").write_bytes(gzip.compress(encode(data).encode(), mtime=0))


if __name__ == "__main__":
    main()
