"""A7 study. Hardware-specific supervised runs; no checkpoint selection."""

from contextlib import closing
import gzip
import json
import math
import os
from pathlib import Path
import random

from . import a6_cycle as q, a6_play as a, a6_proof as p, a6_fit as f, a6_dual as d
from .dev_replay import digest, require, encode

ROOT = Path(os.getenv("R7", ".")) / "study"
OLD = Path(os.getenv("B2", ".")) / "alpha06-sessions/readiness01"
C2 = OLD / "round-00002"
C3 = OLD / "round-00003"


def read(file):
    return json.loads(
        gzip.decompress(file.read_bytes())
        if file.suffix == ".gz"
        else file.read_bytes()
    )


def match(by):
    m, s = by["M"], by["S"]
    require(m["sf"] and m["clone"] and s["clone"], "opponent data")
    n = min(len(m["sf"]) + len(m["clone"]), len(s["clone"]))
    mix = f.thin(m["clone"] + m["sf"], n)
    return {"M": mix, "S": f.thin(s["clone"], n)}


def sign(v):
    require(v and len(v) % 2 == 0 and all(math.isfinite(x) for x in v), "finite pairs")
    y = [x * (-1) ** i for i, x in enumerate(v)]
    return dict(
        correct=sum(x > 0 for x in y),
        ordered=sum(a > b for a, b in zip(v[::2], v[1::2])),
        mse=math.fsum((x - 1) ** 2 for x in y) / len(v),
    )


def orbit(x):
    from .dev_learning import symmetry_orbit_key_v174

    return symmetry_orbit_key_v174("chess", x)[2]


def heldout(*, dest=ROOT, seed="quartz/a7/sealed/paired/v1", forbidden=(), engine=None):
    """New signed probes, independent of all model outputs."""
    import chess
    from . import dev_learning as l

    rng = random.Random(seed)
    prior = read(p.ROOT / "proof/witness.json")
    seen = {x["position"] for batch in prior.values() for x in batch}
    used = {h for vals in read(C3 / "exposure.gz") for h in vals}
    used.update(forbidden)
    exe = engine or q.wire()
    dest.mkdir(exist_ok=True)
    rows, certs = [], []
    with closing(l.PlanesEncoder(exe)) as enc, a.c.LegalProbe(exe) as rules:
        for t in range(5000):
            x = p.sample(rng)
            if not x or x["position"] in seen or not x["moves"]:
                continue
            b = chess.Board()
            for m in x["moves"][:-1]:
                b.push_uci(m)
            if b.epd() in seen:
                continue
            # A counterexample suffices to skip universal verification.
            for move in list(b.legal_moves):
                b.push(move)
                works = not b.is_game_over() and p.mates(b)
                b.pop()
                if not works:
                    break
            else:
                neg, proof = d.predecessor(x, enc, rules)
                pos = p.certify(x, enc, rules)
                keys = {orbit(pos), orbit(neg)}
                if len(keys) != 2 or keys & used:
                    continue
                seen.update([x["position"], b.epd()])
                used.update(keys)
                rows.extend((pos, neg))
                certs.append(dict(x, loss=proof))
                if len(certs) == 64:
                    break
    require(len(certs) == 64, "insufficient pairs")
    q.put(
        dest / "witness.json",
        dict(
            trials=t + 1,
            pairs=certs,
            source=digest(Path(__file__)),
            engine=digest(exe),
        ),
    )
    (dest / "pairs.gz").write_bytes(gzip.compress(encode(rows).encode(), mtime=0))
    print("HELDOUT", t + 1, len(rows), digest(dest / "pairs.gz"), flush=True)
