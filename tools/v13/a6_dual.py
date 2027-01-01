"""Exploratory sign-paired repair. Every reply is verified independently."""

from contextlib import closing
import gzip
import json
from pathlib import Path
from . import a6_fit as f, a6_proof as p, a6_play as a
from .dev_replay import fingerprint, require, encode, digest

DST = p.ROOT / "dual"


def predecessor(x, enc, rules):
    import chess

    b = chess.Board()
    ids = []
    moves = x["moves"][:-1]
    for j, s in enumerate(moves):
        b.push_uci(s)
        ids.append({s: k for k, s in rules.read("chess", moves[:j]).items()}[s])
    r = enc.read("chess", ids)
    require(a.c.outcome(b, r) is None, "live")
    table = rules.read("chess", moves)
    a.c.legal(b, table, r["legal"])
    cert = []
    for idx, s in sorted(table.items()):
        b.push_uci(s)
        after = enc.read("chess", ids + [idx])
        if a.c.outcome(b, after) is not None or not (m := p.mates(b)):
            return
        child = rules.read("chess", moves + [s])
        a.c.legal(b, child, after["legal"])
        j = {s: k for k, s in child.items()}[m[0]]
        b.push_uci(m[0])
        require(
            b.is_checkmate()
            and a.c.outcome(b, enc.read("chess", ids + [idx, j])) == -r["player"],
            "loss witness",
        )
        cert.append([s, m[0]])
        b.pop()
        b.pop()
    require(cert and len(cert) == len(table), "universal")
    # This placeholder is masked out of the policy loss for every negative.
    return dict(
        r,
        lane="chess",
        ply=len(ids),
        terminal_z=-1,
        finished=True,
        visit_probs=[[i, 1 / len(table)] for i in table],
    ), dict(moves=moves, defenses=cert)


def certify():
    from . import dev_learning as l

    w = json.loads((p.ROOT / "proof/witness.json").read_text())
    data = {}
    catalog = {}
    seen = set()
    with (
        closing(l.PlanesEncoder(a.binary())) as enc,
        a.c.LegalProbe(a.binary()) as rules,
    ):
        for mode, examples in w.items():
            rows = []
            catalog[mode] = []
            for x, pos in zip(examples, f.proof(mode), strict=True):
                got = predecessor(x, enc, rules)
                if got:
                    neg, cert = got
                    for row in (pos, neg):
                        h = l.symmetry_orbit_key_v174("chess", row)[2]
                        require(h not in seen, "pair leak")
                        seen.add(h)
                    catalog[mode].append(cert)
                    rows.extend([pos, neg])
            data[mode] = rows
            print(mode, len(rows), flush=True)
    (DST / "pairs.json").write_text(encode(catalog))
    (DST / "data.gz").write_bytes(gzip.compress(encode(data).encode(), mtime=0))


def train(net, b, order, optimizer):
    import torch
    from .l02_architectures import take

    net.train()
    losses = []
    for ix in order.split(64):
        part = take(b, ix)
        logits, val, *_ = net(part)
        ce, mse = f.loss_terms(logits, part, val)
        loss = (part["policy"] * ce + mse).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    return losses


def make(learn, natural, pairs):
    import torch

    require(
        len(pairs) > 0
        and len(pairs) % 2 == 0
        and all(r["terminal_z"] == (-1) ** j for j, r in enumerate(pairs)),
        "alternating proofs",
    )
    b = learn.build_batch(natural + pairs)
    b["policy"] = torch.ones_like(b["z"])
    b["policy"][len(natural) + 1 :: 2] = 0
    return b


def run():
    import torch
    from . import dev_learning as l
    from .l02_architectures import take

    a.c.tr.configure()
    torch.set_num_threads(1)
    torch.manual_seed(p.SEED)
    raw = json.loads(gzip.decompress((DST / "data.gz").read_bytes()))
    natural = json.loads(gzip.decompress((f.DST / "rows.gz").read_bytes()))["M"]
    b = make(l, natural, raw["train"])
    order = torch.randperm(len(b["z"]), device="cuda")
    refs = dict(
        G1=a.bases()["G1"][0], **{k: f.DST / (k + ".pt") for k in ("M", "S", "M0")}
    )
    init = torch.load(refs["G1"], map_location="cpu", weights_only=True)
    net = l.ReaderV13().cuda()
    net.load_state_dict(init["model_state_dict"])
    opt = torch.optim.AdamW(net.parameters(), lr=l.LR)
    losses = train(net, b, order, opt)
    path = DST / "D.pt"
    torch.save(dict(model_state_dict=net.state_dict(), cfg=init["cfg"]), path)
    torch.save(
        dict(
            optimizer=opt.state_dict(),
            order=order,
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
            epoch=1,
            model=digest(path),
        ),
        DST / "D.resume",
    )
    refs["D"] = path
    y = l.build_batch(raw["test"])
    all_mates = l.build_batch(f.proof("test"))
    report = {}
    for name, file in refs.items():
        net.load_state_dict(
            torch.load(file, weights_only=True, map_location="cpu")["model_state_dict"],
            strict=True,
        )
        net.eval()
        with torch.no_grad():
            _, v, *_ = net(y)
            pos, neg = v[::2], v[1::2]
            report[name] = dict(
                sha=digest(file),
                mean_pos=pos.mean().item(),
                mean_neg=neg.mean().item(),
                ordering=(pos > neg).sum().item(),
                mse=(v - y["z"]).square().mean().item(),
                signs=((v * y["z"]) > 0).sum().item(),
                mate=f.metrics(net, all_mates),
                paired_ce=f.metrics(
                    net, take(y, torch.arange(0, len(v), 2, device="cuda"))
                )["ce"],
            )
        print(name, report[name], flush=True)
    summary = dict(
        models=report,
        losses=losses,
        train_pairs=len(raw["train"]) // 2,
        test_pairs=len(raw["test"]) // 2,
        pairs=digest(DST / "pairs.json"),
        data=digest(DST / "data.gz"),
        order=fingerprint(order.tolist()),
        source=digest(Path(__file__)),
    )
    (DST / "DUAL.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    import sys

    if "certify" in sys.argv:
        certify()
    else:
        run()
