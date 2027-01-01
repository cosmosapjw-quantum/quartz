"""Preregister the paired, equally timed alpha.2 transfer panel."""

from contextlib import closing
import json
from pathlib import Path

from . import dev_replay as d

ROOT = d.OUT / "alpha02/play"
FIT = ROOT.parent / "learn/fit"
DOC = Path(__file__).resolve().parents[2] / "docs/research/quartz-alpha2-20270101"
PROTOCOL = DOC / "PLAY_PROTOCOL.md"
PLAN = DOC / "PLAY_PLAN.json"
SEEDS = (4109201, 4109202, 4109203)
MODELS = ("OO", "CC", "PR")
NATIVE = ("othello6", "othello8", "gravity_connect4", "hex5", "gomoku7")
STAGE = "L03_dev_alpha02_20270101"


def read(p):
    return json.loads(p.read_text())


def search(k, rank):
    d.require(k in d.GAMES and rank in range(3), "opening")
    return 6500000 + 10000 * list(d.GAMES).index(k) + 1000 * rank


def schedule(seed, k, rank):
    rev = (SEEDS.index(seed) + list(d.GAMES).index(k) + rank) % 2
    modes = ("proof", "veto") if k in NATIVE else ("raw",)
    arms = [(m, gate) for m in MODELS for gate in modes]
    seats = (1, -1)
    return [
        (m, g, seat)
        for m, g in (arms[::-1] if rev else arms)
        for seat in (seats[::-1] if rev else seats)
    ]


def training():
    from . import fusion_reader as f

    train, test, tr, ev = f.panel()
    train[f.LANE].extend(r for r, _ in tr)
    return train, test, ev


def prepare():
    from . import (
        dev_learning as l,
        fusion_reader as f,
        jan_arena as j,
        online_arena,
        future_head,
        joint_heads_play,
        proto_heads,
    )

    d.require(d.digest(d.BIN) == d.BINARY, "rules")
    train, test, ev = training()
    jan, _ = j.preflight()
    earlier = [jan] + [
        read(m.ROOT / "design.json")
        for m in (online_arena, future_head, joint_heads_play, proto_heads)
    ]
    auth = read(f.PANEL / "inputs.json")
    ops = {}
    excludes = {}
    with closing(l.PlanesEncoder(d.BIN)) as enc:
        pools = l.opening_pools(enc, d.BIN, l.ALL_LANES, STAGE)
        for k in d.GAMES:
            prior = {o["opening_hash"] for bank in auth.values() for o in bank[k]}
            prior.update(o["opening_hash"] for z in earlier for o in z["ops"][k])
            prior.update(l.symmetry_orbit_key_v174(k, x)[2] for x in train[k] + test[k])
            if k == f.LANE:
                prior.update(l.symmetry_orbit_key_v174(k, r)[2] for r, _ in ev)
            ops[k] = [
                op
                for op in pools["eval"][k] + pools["train"][k]
                if op["opening_hash"] not in prior
            ][:3]
            d.require(len({o["opening_hash"] for o in ops[k]}) == 3, "no openings")
            excludes[k] = dict(count=len(prior), sha=d.fingerprint(sorted(prior)))
    return dict(
        **d.DEV,
        binary=d.BINARY,
        protocol=d.digest(PROTOCOL),
        generator=d.digest(Path(__file__)),
        training=d.fingerprint(train),
        evaluation=d.fingerprint(test),
        seeds=list(SEEDS),
        models=list(MODELS),
        lanes=list(d.GAMES),
        gated=list(NATIVE),
        stage=STAGE,
        ops=ops,
        excludes=excludes,
        games=sum(
            len(schedule(s, k, j)) for k in d.GAMES for j in range(3) for s in SEEDS
        ),
    )


if __name__ == "__main__":
    data = prepare()
    if not PLAN.exists():
        with PLAN.open("x") as fp:
            fp.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
    d.require(read(PLAN) == data and data["games"] == 756, "design drift")
    print("scheduled", data["games"], d.digest(PLAN))
