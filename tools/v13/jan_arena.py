"""Complete the two missing opening ranks per seed for mask versus visit.
CUDA only in 'run'. Fixed original checkpoints, search randomization and controller.
Each seat pair is committed atomically. An interrupted pair remains diagnostic only.
"""

from contextlib import ExitStack, closing
from pathlib import Path
import gzip
import json
import os
import sys
import tempfile
import fcntl

from . import deep_train as t
from . import deep_train_play as p
from .dev_replay import (
    A,
    B,
    ASSETS,
    BIN,
    BINARY,
    DEV,
    GAMES,
    OUT,
    digest,
    encode,
    load_assets,
    require,
)

ROOT = OUT / "jan01/arena"
TRAIN = t.DEST / "train-lai61zkx"
OLD = (
    "arena-301260001-n4c4pfiv",
    "arena-301260002-c83dspk4",
    "arena-301260003-lab1z5z4",
)
PREV = (
    Path(__file__).resolve().parents[2]
    / "docs/research/quartz-deeper-20261230/train.json"
)
PIN = "505da16363b943e339019fc51af8fb47f00d04d9332e9945c42ae30ea4436c2d"
MODES = {A: "mask", B: "visit"}


def schedule():
    return [
        (s, k, (i + d) % 3)
        for i, s in enumerate(t.SEEDS)
        for m, k in enumerate(GAMES)
        for d in ((1, 2) if (i + m) % 2 == 0 else (2, 1))
    ]


def preflight():
    from . import dev_learning as l
    from . import dev_return as r

    require(digest(PREV) == PIN, "prior changed")
    prev = json.loads(PREV.read_text())
    data = p.load(TRAIN)
    require(
        data == prev["training"]
        and prev["train_sha"] == digest(TRAIN / "training.json")
        and data["trainer"] == digest(Path(l.__file__))
        and prev["arena_source"] == digest(Path(r.__file__))
        and prev["play_source"] == digest(Path(p.__file__)),
        "archive incompatible",
    )
    for row in data["fits"]:
        require(
            digest(TRAIN / f"{row['treatment']}-{row['seed']}.pt")
            == row["ckpt_sha256"],
            "model drift",
        )
    for seed, folder, archive in zip(t.SEEDS, OLD, prev["archives"], strict=True):
        base = t.DEST / folder
        require(
            archive["seed"] == seed and digest(base / "play.json") == archive["sha"],
            "diagonal identity",
        )
        rec = json.loads((base / "play.json").read_text())
        p.check_panel(rec["games"], data["ops"], seed)
        for name, h in rec["raw"].items():
            require(
                Path(name).name == name and digest(base / name) == h,
                "diagonal raw drift",
            )
    require(
        all(len({op["opening_hash"] for op in data["ops"][k]}) == 3 for k in GAMES),
        "duplicate opening",
    )
    return data, prev


def descriptor(data, seed, lane, j):
    require((seed, lane, j) in schedule(), "off diagonal only")
    return dict(
        **DEV,
        prior=PIN,
        binary=BINARY,
        seed=seed,
        lane=lane,
        rank=j,
        opening=data["ops"][lane][j]["opening_hash"],
        runner=digest(Path(__file__)),
    )


def loaded(root, name, contract):
    dest = root / (name + ".json")
    if not dest.exists():
        return None
    rec = json.loads(dest.read_text())
    require(
        rec.get("contract") == contract and isinstance(rec.get("file"), str),
        "foreign pair",
    )
    stream = root / rec["file"]
    require(
        stream.parent == root
        and not stream.is_symlink()
        and digest(stream) == rec["sha"],
        "raw mismatch",
    )
    games = rec["games"]
    require(
        [g["q_seat"] for g in games] == [1, -1]
        and all(
            all(g[k] == contract[k] for k in ("seed", "lane", "opening"))
            and g["result"] in ("W", "D", "L", "C")
            and g["treatment"] == "mask"
            for g in games
        ),
        "pair identity",
    )
    return rec


def run():
    import torch
    from . import dev_learning as l
    from . import dev_return as r

    data, _ = preflight()
    require(torch.cuda.is_available(), "CUDA required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    inventory = load_assets()
    gpu = torch.cuda.get_device_name()
    with closing(l.PlanesEncoder(BIN)) as enc, l.rules(BIN) as replay:
        for seed in t.SEEDS:
            paths = {arm: TRAIN / f"{mode}-{seed}.pt" for arm, mode in MODES.items()}
            hashes = {arm: digest(f) for arm, f in paths.items()}
            nets = {
                arm: r.load_network(path, seed, hashes[arm])
                for arm, path in paths.items()
            }
            for s, lane, j in schedule():
                if s != seed:
                    continue
                contract = descriptor(data, seed, lane, j)
                name = f"{seed}-{lane}-{j}"
                if loaded(ROOT, name, contract):
                    continue
                op = data["ops"][lane][j]
                with gzip.open(t.f.PANEL / (lane + ".jsonl.gz"), "rt") as f:
                    probe = next(p for p in map(json.loads, f) if p["role"] == "eval")[
                        "games"
                    ][0]["rows"][0]
                obs = (
                    ASSETS / "observers" / f"obs_lofgo_no_{GAMES[lane]}_plastic_ctm.bin"
                )
                obs_sha = inventory["observers"][obs.name]
                games = []
                bindings = []
                with ExitStack() as st:
                    tmp = Path(
                        st.enter_context(tempfile.TemporaryDirectory(prefix="ja27-"))
                    )
                    services = {
                        a: r.configure(
                            st,
                            lane,
                            probe,
                            nets[a],
                            paths[a],
                            hashes[a],
                            obs,
                            obs_sha,
                            tmp / f"{a}.sock",
                        )
                        for a in MODES
                    }
                    with (
                        tempfile.NamedTemporaryFile(
                            dir=ROOT,
                            prefix=name + "-",
                            suffix=".jsonl.gz",
                            delete=False,
                        ) as file,
                        gzip.open(file, "wt") as log,
                    ):
                        for seat in (1, -1):
                            game = r.play(
                                enc,
                                replay,
                                lane,
                                op,
                                seed,
                                seat,
                                services,
                                hashes,
                                obs_sha,
                                log,
                            )
                            games.append(dict(**game, treatment="mask"))
                    for arm, (_, server, diff) in services.items():
                        require(
                            not server.expired_skips and not server.slow_peer_drops,
                            "worker dropped",
                        )
                        bindings.append(
                            dict(
                                arm=arm,
                                reader=MODES[arm],
                                sha=hashes[arm],
                                obs=obs_sha,
                                graph_max_abs=diff,
                                calls=len(server.batch_sizes),
                                states=sum(server.batch_sizes),
                            )
                        )
                del services
                stream = Path(file.name)
                record = dict(
                    contract=contract,
                    bindings=bindings,
                    games=games,
                    gpu=gpu,
                    peak_mib=torch.cuda.max_memory_reserved() / 1024**2,
                    file=stream.name,
                    sha=digest(stream),
                )
                with tempfile.NamedTemporaryFile(
                    dir=ROOT, mode="w", delete=False
                ) as out:
                    out.write(encode(record) + "\n")
                os.replace(out.name, ROOT / (name + ".json"))
                loaded(ROOT, name, contract)
                print(name, *(g["result"] for g in games), flush=True)
                torch.cuda.empty_cache()
            del nets
    print("complete", len(schedule()), flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    if sys.argv[1:] == ["run"]:
        with (ROOT / ".running").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run()
    elif sys.argv[1:] == ["verify"]:
        data, _ = preflight()
        print(
            "verified; cells left",
            sum(
                loaded(ROOT, f"{s}-{k}-{j}", descriptor(data, s, k, j)) is None
                for s, k, j in schedule()
            ),
        )
    else:
        raise SystemExit("run | verify")
