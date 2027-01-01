"""Return the nine fixed paid-study ReaderV13 models to paired native play."""

from contextlib import closing, ExitStack
import fcntl
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile

from . import deep_train as t, jan_arena as j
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
    require,
    load_assets,
    fingerprint,
)

ROOT = OUT / "online01/arena"
TRAIN = OUT / "paid01/train/run"
PREV = (
    Path(__file__).resolve().parents[2]
    / "docs/research/quartz-paid-20270101/TRAIN.json"
)
PIN = "ba026ccfd7b164481b56185247d4612b88c8c0cc001372acfc164232868371b1"
PROTOCOL = "a2a5a15ecaa03d0d8f0bb37d0f9adf5e64211a089930598500996b5e6146b62a"
SEEDS = (4109201, 4109202, 4109203)
TREATMENTS = ("mask", "proof")


def search_seed(k, j):
    require(k in GAMES and j in range(3), "unknown opening")
    return 6100000 + 10000 * list(GAMES).index(k) + 1000 * j


def schedule():
    return [
        (s, k, j, m)
        for i, s in enumerate(SEEDS)
        for lane_index, k in enumerate(GAMES)
        for m in (TREATMENTS if (lane_index + i) % 2 == 0 else TREATMENTS[::-1])
        for j in range(3)
    ]


def preflight():
    from . import dev_learning as learn

    require(
        digest(BIN) == BINARY
        and digest(PREV) == PIN
        and digest(ROOT / "protocol.txt") == PROTOCOL,
        "anchor",
    )
    prev = json.loads(PREV.read_text())
    raw = json.loads((TRAIN / "TRAIN.json").read_text())
    require(
        {k: prev[k] for k in raw} == raw
        and len(raw["fits"]) == 9
        and raw["binary"] == BINARY,
        "manifest",
    )
    ckpts = {}
    for row in raw["fits"]:
        name = f"{row['seed']}-{row['treatment']}.pt"
        require(
            digest(TRAIN / name) == row["checkpoint"] and row["verified_reload"],
            "weights",
        )
        ckpts[name] = row["checkpoint"]
    require(len(set(ckpts.values())) == 9, "distinct models")
    train, test, tr, ev = t.f.panel()
    train[t.f.LANE].extend(r for r, c in tr)
    require(
        fingerprint(train) == raw["training"] and fingerprint(test) == raw["test"],
        "training",
    )
    old, _ = j.preflight()
    auth = json.loads((t.f.PANEL / "inputs.json").read_text())
    ops = {}
    with closing(learn.PlanesEncoder(BIN)) as enc:
        pools = learn.opening_pools(
            enc, BIN, learn.ALL_LANES, "L02_dev_online_20270101"
        )
        for k in GAMES:
            prior = {o["opening_hash"] for bank in auth.values() for o in bank[k]}
            prior.update(o["opening_hash"] for o in old["ops"][k])
            prior.update(
                learn.symmetry_orbit_key_v174(k, a)[2] for a in train[k] + test[k]
            )
            if k == t.f.LANE:
                prior.update(learn.symmetry_orbit_key_v174(k, r)[2] for r, c in ev)
            ops[k] = t.select_openings(pools["eval"][k] + pools["train"][k], prior)
    return dict(
        **DEV,
        binary=BINARY,
        training=raw["training"],
        protocol=PROTOCOL,
        checkpoints=ckpts,
        prior=PIN,
        ops=ops,
    )


def descriptor(data, s, k, j, m):
    require((s, k, j, m) in schedule(), "schedule")
    return dict(
        **DEV,
        seed=search_seed(k, j),
        training_seed=s,
        lane=k,
        rank=j,
        treatment=m,
        opening=data["ops"][k][j]["opening_hash"],
        design=fingerprint(data),
        runner=digest(Path(__file__)),
    )


def loaded(name, contract):
    dest = ROOT / (name + ".json")
    if not dest.exists():
        return None
    z = json.loads(dest.read_text())
    path = ROOT / z["file"]
    require(
        z["contract"] == contract
        and path.parent == ROOT
        and not path.is_symlink()
        and digest(path) == z["sha"],
        "pair binding",
    )
    require(
        [x["q_seat"] for x in z["games"]] == [1, -1]
        and all(
            x["result"] in ("W", "D", "L", "C")
            and all(
                x[key] == contract[key]
                for key in (
                    "lane",
                    "opening",
                    "seed",
                    "training_seed",
                    "treatment",
                    "rank",
                )
            )
            for x in z["games"]
        ),
        "pair",
    )
    return z


def run(data):
    import torch
    from . import dev_learning as learn, dev_return as r

    require(torch.cuda.is_available(), "CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    inventory = load_assets()
    with closing(learn.PlanesEncoder(BIN)) as enc, learn.rules(BIN) as replay:
        for seed in SEEDS:
            files = {m: TRAIN / f"{seed}-{m}.pt" for m in (*TREATMENTS, "visit")}
            nets = {
                m: r.load_network(f, seed, data["checkpoints"][f.name])
                for m, f in files.items()
            }
            for k in GAMES:
                with gzip.open(t.f.PANEL / (k + ".jsonl.gz"), "rt") as f:
                    probe = next(p for p in map(json.loads, f) if p["role"] == "eval")[
                        "games"
                    ][0]["rows"][0]
                obs = ASSETS / "observers" / f"obs_lofgo_no_{GAMES[k]}_plastic_ctm.bin"
                obs_sha = inventory["observers"][obs.name]
                for m in (
                    TREATMENTS
                    if (list(GAMES).index(k) + SEEDS.index(seed)) % 2 == 0
                    else TREATMENTS[::-1]
                ):
                    modes = {A: m, B: "visit"}
                    shas = {
                        a: data["checkpoints"][files[u].name] for a, u in modes.items()
                    }
                    with ExitStack() as st:
                        tmp = Path(
                            st.enter_context(
                                tempfile.TemporaryDirectory(prefix="online-")
                            )
                        )
                        services = {
                            a: r.configure(
                                st,
                                k,
                                probe,
                                nets[u],
                                files[u],
                                shas[a],
                                obs,
                                obs_sha,
                                tmp / f"{a}.sock",
                            )
                            for a, u in modes.items()
                        }
                        for rank, op in enumerate(data["ops"][k]):
                            name = f"{seed}-{k}-{rank}-{m}"
                            contract = descriptor(data, seed, k, rank, m)
                            if loaded(name, contract):
                                continue
                            games = []
                            offset = {
                                a: len(srv.batch_sizes)
                                for a, (_, srv, _) in services.items()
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
                                        k,
                                        op,
                                        search_seed(k, rank),
                                        seat,
                                        services,
                                        shas,
                                        obs_sha,
                                        log,
                                    )
                                    games.append(
                                        dict(
                                            **game,
                                            treatment=m,
                                            training_seed=seed,
                                            rank=rank,
                                        )
                                    )
                            bindings = []
                            for a, (_, srv, diff) in services.items():
                                require(
                                    not srv.expired_skips and not srv.slow_peer_drops,
                                    "worker",
                                )
                                calls = srv.batch_sizes[offset[a] :]
                                bindings.append(
                                    dict(
                                        arm=a,
                                        reader=modes[a],
                                        sha=shas[a],
                                        obs=obs_sha,
                                        graph_max_abs=diff,
                                        calls=len(calls),
                                        states=sum(calls),
                                    )
                                )
                            stream = Path(file.name)
                            record = dict(
                                contract=contract,
                                bindings=bindings,
                                games=games,
                                gpu=torch.cuda.get_device_name(),
                                peak_mib=torch.cuda.max_memory_reserved() / 2**20,
                                file=stream.name,
                                sha=digest(stream),
                            )
                            with tempfile.NamedTemporaryFile(
                                dir=ROOT, mode="w", delete=False
                            ) as out:
                                out.write(encode(record) + "\n")
                            os.replace(out.name, ROOT / (name + ".json"))
                            loaded(name, contract)
                            print(name, *(g["result"] for g in games), flush=True)
                    del services
                    torch.cuda.empty_cache()
            del nets


if __name__ == "__main__":
    require(sys.argv[1:] in (["run"], ["prepare"]), "prepare | run")
    with (ROOT / ".running").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        design = preflight()
        path = ROOT / "design.json"
        if path.exists():
            require(design == json.loads(path.read_text()), "design")
        else:
            path.write_text(encode(design))
        if sys.argv[1:] == ["run"]:
            run(design)
