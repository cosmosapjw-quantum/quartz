"""Cold-start the latest attested child versus its parent across both clocks."""

import gzip
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
from unittest.mock import patch
from . import a6_cycle as q, a6_play as a, a6_proof as p, a6_report as r
from .dev_replay import require, digest, fingerprint


def latest():
    ledger = a.c.tr.read(p.DOC / "CYCLE.json")
    root = Path(os.environ["B2"]) / "alpha06-sessions/readiness01"
    assets = {}
    for k, key in [(1, "parent"), (2, "child")]:
        model = root / f"round-{k:05}/model.pt"
        h = ledger["results"][k - 1]["summary"]["fit"]["candidate"]
        require(digest(model) == h, "weight")
        assets[key] = (model, h)
    return root, assets


def main():
    import torch
    from . import dev_learning as learn

    torch.set_num_threads(1)
    a.c.tr.configure()
    root, assets = latest()
    binary = q.wire()
    dst = p.ROOT / "field"
    weights = {k: h for k, (_, h) in assets.items()}
    groups = dict(virtual=[], wall=[])
    pgn = []
    previous = set()
    for i in (1, 2):
        for hashes in json.loads(
            gzip.decompress((root / f"round-{i:05}/exposure.gz").read_bytes())
        ):
            previous.update(hashes)
    with (
        patch.object(a, "binary", q.wire),
        closing(learn.PlanesEncoder(binary)) as enc,
        a.c.LegalProbe(binary) as rules,
        ExitStack() as st,
    ):
        ops = learn.opening_pools(enc, binary, ["chess"], "L04_alpha06_field01")[
            "eval"
        ]["chess"]
        srv, obs = a.setup(st, enc, assets)
        schedule = dict(
            weights=weights,
            ops=ops,
            clock=["virtual", "wall"],
            observer=obs,
            binary=digest(binary),
            source=digest(Path(__file__)),
        )
        q.put(dst / "schedule.json", schedule)
        for i, op in enumerate(ops):
            for clock in list(groups) if i % 2 else list(groups)[::-1]:
                for seat in (-1, 1) if i % 2 else (1, -1):
                    path = dst / f"{clock}-{i}-{seat}.gz"
                    h = fingerprint([schedule, i, seat, clock])
                    if not path.exists():
                        g = a.run(
                            op,
                            i,
                            seat,
                            ("child", "parent"),
                            clock,
                            enc,
                            rules,
                            srv,
                            weights,
                            obs,
                        )
                        a.f.store(path, dict(game=g, hash=fingerprint(g), protocol=h))
                    g = a.f.load(path, h, op["opening_hash"], seat)
                    require(g["winner"] is not None, "unresolved")
                    pgn.append(r.replay(g, op, "replication"))
                    groups[clock].append(g)
                    print(i, clock, seat, g["winner"], len(g["moves"]), flush=True)
    out = dict(protocol=fingerprint(schedule), weights=weights)
    for label, gs in groups.items():
        key = fingerprint([schedule, label])
        overlap = sum(t["orbit"] in previous for g in gs for t in g["turns"])
        out[label] = dict(
            **r.stats(gs),
            overlap=overlap,
            rating=a.c.elo.rate(
                [r.row(g, key, weights) for g in gs],
                game="chess",
                protocol=key,
                anchor=weights["parent"],
                candidate=weights["child"],
            )
            if not overlap
            else None,
        )
    (dst / "field.pgn").write_text("".join(pgn).rstrip() + "\n")
    (dst / "FIELD.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
