"""Paired GPU replay of the TT allocation candidate. One server per model and lane."""

from pathlib import Path
from contextlib import closing
import os
import json
from . import dev_replay as d
from .dev_equal import Meter, NATIVE

KEYS = "75cdb23cc65570af8f381cdf99ac387ac53e8d381452accc216a7d502355208e"
BINS = [
    "d46b52639f6ecc89b15cd12a8c7c4fe599c6c06ca5ede8a8d7bab4522a73b2b1",
    "cd00c43841ad8200d94b32e4aa9d937c603118d4e0f138d9ecb72f7ad5b7f250",
]


def fixtures():
    p = d.OUT / "jan01/charge/tmppstsuqau/joined.jsonl"
    d.require(d.digest(p) == KEYS, "seed archive")
    data = {}
    for r in map(json.loads, p.read_text().splitlines()):
        key = (r["model"], r["lane"], r["arm"], r["j"])
        req = r["request"]
        d.require(req == data.setdefault(key, req), "key drift")
    d.require(len(data) == 144, "coverage")
    return data


def one(session, s, req):
    srv, gs = (
        (session.rc_srv, session.rc_gs) if s == 0 else (session.ref_srv, session.ref_gs)
    )
    session._reset_game(srv)
    gs.worker.start(NATIVE)
    pos, e = len(gs.batch_sizes), gs.expired_skips
    got = srv.send(req, timeout_ms=12000)
    rec = gs.worker.finish(gs.batch_sizes[pos:])
    return dict(
        response=got["response"],
        rtt_ns=got["rtt_ns"],
        work=rec,
        skips=gs.expired_skips - e,
    )


def run():
    from .arena_adapter import PairedArenaSession
    from .worker_v13 import load_checkpoint_file
    import torch

    root = Path(os.environ["O"]) / "memgpu/live"
    root.mkdir()
    paths = [
        Path(os.environ["BIN"]),
        Path(os.environ["B3"]) / "target/release/mcts_demo",
    ]
    d.require(
        [d.digest(p) for p in paths] == BINS and torch.cuda.is_available(),
        "environment",
    )
    d.require(
        not any(k.startswith(("QUARTZ", "Q170")) for k in os.environ),
        "external override",
    )
    assets = d.load_assets()
    data = fixtures()
    ledger = root / "moves.jsonl"
    with ledger.open("x") as log:
        for mi, model in enumerate(d.MODELS):
            net = load_checkpoint_file(d.ASSETS / "models" / d.MODELS[model])
            for li, lane in enumerate(d.GAMES):
                observer = f"obs_lofgo_no_{d.GAMES[lane]}_plastic_ctm.bin"
                for phase in range(2):
                    swap = (mi + li + phase) % 2
                    with closing(
                        PairedArenaSession(
                            lane=lane,
                            rc_bin=paths[swap],
                            ref_bin=paths[1 - swap],
                            ref_protocol="v13",
                            ckpt_path=d.ASSETS / "models" / d.MODELS[model],
                            obs_path=d.ASSETS / "observers" / observer,
                            shared_model=net,
                            warmup_requests=4,
                        )
                    ) as a:
                        d.require(
                            a.ckpt_sha == assets["models"][d.MODELS[model]]
                            and a.obs_sha == assets["observers"][observer],
                            "identity",
                        )
                        for gs in (a.rc_gs, a.ref_gs):
                            gs.worker = Meter(gs.worker)
                        for j in range(4):
                            for arm in (d.A, d.B):
                                req = data[model, lane, arm, j]
                                order = (
                                    [0, 1, 1, 0]
                                    if (j + (arm == d.B)) % 2 == 0
                                    else [1, 0, 0, 1]
                                )
                                for clock in (
                                    ["virtual", "wall"]
                                    if phase == 0
                                    else ["wall", "virtual"]
                                ):
                                    q = (
                                        req
                                        if clock == "wall"
                                        else d.request(
                                            lane,
                                            req["moves"],
                                            arm,
                                            req["seed"],
                                            True,
                                            "virtual",
                                        )
                                    )
                                    for slot, s in enumerate(order):
                                        row = one(a, s, q)
                                        row.update(
                                            model=model,
                                            lane=lane,
                                            j=j,
                                            arm=arm,
                                            phase=phase,
                                            server=s,
                                            version=s ^ swap,
                                            slot=slot,
                                            clock=clock,
                                            request=q,
                                        )
                                        log.write(d.encode(row) + "\n")
                                        log.flush()
                print(model, lane, flush=True)
            del net
    d.require([d.digest(p) for p in paths] == BINS, "binary drift")
    (root / "manifest.json").write_text(
        json.dumps(
            dict(
                **d.DEV,
                binaries=BINS,
                source=d.digest(Path(__file__)),
                raw=d.digest(ledger),
                fixture=KEYS,
                gpu=torch.cuda.get_device_name(),
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
