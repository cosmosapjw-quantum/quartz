"""Return the three frozen ReaderV13 arms to MCTS, with an independent seat crossover."""

from contextlib import ExitStack, closing
from pathlib import Path
import gzip
import json
import sys
import tempfile
from . import deep_train as t
from .dev_replay import (
    A,
    B,
    ASSETS,
    BIN,
    BINARY,
    DEV,
    GAMES,
    digest,
    encode,
    load_assets,
    require,
)


def check_panel(games, ops, seed):
    expected = {
        (lane, mode, seat)
        for lane in GAMES
        for mode in ("mask", "proof")
        for seat in (1, -1)
    }
    require(
        len(games) == len(expected)
        and {(g["lane"], g["treatment"], g["q_seat"]) for g in games} == expected,
        "incomplete crossover",
    )
    require(
        all(
            g["seed"] == seed
            and g["opening"] == ops[g["lane"]][t.SEEDS.index(seed)]["opening_hash"]
            and g["result"] in ("W", "D", "L", "C")
            for g in games
        ),
        "panel drift",
    )


def load(folder):
    design = json.loads((folder / "design.json").read_text())
    data = json.loads((folder / "training.json").read_text())
    require(
        data["design_sha"] == digest(folder / "design.json")
        and all(data[k] == v for k, v in design.items()),
        "design drift",
    )
    require(
        data["seeds"] == list(t.SEEDS)
        and data["source"] == digest(Path(t.__file__))
        and data["binary"] == BINARY == digest(BIN)
        and data["panel"] == digest(t.f.PANEL / "panel.json")
        and data["cert"] == t.f.CERT == digest(t.f.DOC / "cert.json"),
        "changed inputs",
    )
    t.check_fits(data["fits"], data["training"])
    return data


def run(folder, seed):
    import torch
    from . import dev_return as r
    from . import dev_learning as l

    data = load(folder)
    require(
        data["trainer"] == digest(Path(l.__file__)) and torch.cuda.is_available(),
        "CUDA runner",
    )
    out = Path(tempfile.mkdtemp(dir=t.DEST, prefix=f"arena-{seed}-"))
    print(out, flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    inv = load_assets()
    shas = {
        fit["treatment"]: fit["ckpt_sha256"]
        for fit in data["fits"]
        if fit["seed"] == seed
    }
    paths = {mode: folder / f"{mode}-{seed}.pt" for mode in t.MODES}
    nets = {mode: r.load_network(paths[mode], seed, shas[mode]) for mode in t.MODES}
    games, bindings = [], []
    with closing(l.PlanesEncoder(BIN)) as enc, l.rules(BIN) as replay:
        for li, lane in enumerate(l.ALL_LANES):
            op = data["ops"][lane][t.SEEDS.index(seed)]
            # Held-out archive used for graph validation only. No update or in-game warm start.
            with gzip.open(t.f.PANEL / (lane + ".jsonl.gz"), "rt") as f:
                p = next(p for p in map(json.loads, f) if p["role"] == "eval")
                probe = p["games"][0]["rows"][0]
            obs = ASSETS / "observers" / f"obs_lofgo_no_{GAMES[lane]}_plastic_ctm.bin"
            obs_sha = inv["observers"][obs.name]
            order = data["contrasts"][:: 1 if (li + seed) % 2 else -1]
            for candidate in order:
                modes = {A: candidate, B: "visit"}
                with ExitStack() as st:
                    tmp = Path(
                        st.enter_context(tempfile.TemporaryDirectory(prefix="deep260-"))
                    )
                    svc = {
                        a: r.configure(
                            st,
                            lane,
                            probe,
                            nets[m],
                            paths[m],
                            shas[m],
                            obs,
                            obs_sha,
                            tmp / f"{a}.sock",
                        )
                        for a, m in modes.items()
                    }
                    with gzip.open(out / f"{candidate}-{lane}.jsonl.gz", "xt") as log:
                        for seat in (1, -1):
                            rec = r.play(
                                enc,
                                replay,
                                lane,
                                op,
                                seed,
                                seat,
                                svc,
                                {a: shas[m] for a, m in modes.items()},
                                obs_sha,
                                log,
                            )
                            rec["treatment"] = candidate
                            games.append(rec)
                            print(
                                seed,
                                lane,
                                candidate,
                                seat,
                                rec["result"],
                                rec["turns"],
                                flush=True,
                            )
                            with (out / "results.jsonl").open("a") as g:
                                g.write(encode(rec) + "\n")
                    for arm, (_, server, diff) in svc.items():
                        require(
                            not server.expired_skips and not server.slow_peer_drops,
                            "incomplete GPU batch",
                        )
                        bindings.append(
                            dict(
                                lane=lane,
                                seed=seed,
                                treatment=candidate,
                                arm=arm,
                                reader=modes[arm],
                                sha=shas[modes[arm]],
                                obs=obs_sha,
                                graph_max_abs=diff,
                                calls=len(server.batch_sizes),
                                states=sum(server.batch_sizes),
                            )
                        )
                del svc
            torch.cuda.empty_cache()
    check_panel(games, data["ops"], seed)
    raw = {p.name: digest(p) for p in out.iterdir()}
    require(len(raw) == 19, "missing raw files")
    report = dict(
        **DEV,
        source=digest(Path(__file__)),
        arena=digest(Path(r.__file__)),
        training=digest(folder / "training.json"),
        seed=seed,
        games=games,
        bindings=bindings,
        raw=raw,
        peak_vram_mib=torch.cuda.max_memory_reserved() / 1024**2,
    )
    (out / "play.json").write_text(encode(report))


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
