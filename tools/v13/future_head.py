"""Cross policy and value outputs using two frozen ReaderV13 models per search."""

from threading import Lock
import numpy as np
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

ROOT = OUT / "mid01/head"
TRAIN = OUT / "paid01/train/run"
PREV = (
    Path(__file__).resolve().parents[2]
    / "docs/research/quartz-paid-20270101/TRAIN.json"
)
PIN = "ba026ccfd7b164481b56185247d4612b88c8c0cc001372acfc164232868371b1"
PROTOCOL = "d0457f32083b46475948d3fe6dbcad73935c85e74cfb8c476aba9cc2b7ebc84d"
SEEDS = (4109201, 4109202, 4109203)
TREATMENTS = ("OO", "CO", "OC", "CC")


def search_seed(k, j):
    require(k in GAMES and j in range(2), "unknown opening")
    return 6200000 + 10000 * list(GAMES).index(k) + 1000 * j


def schedule():
    return [
        (s, k, j, m)
        for i, s in enumerate(SEEDS)
        for lane_index, k in enumerate(GAMES)
        for m in (TREATMENTS if (lane_index + i) % 2 == 0 else TREATMENTS[::-1])
        for j in range(2)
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
    from . import online_arena

    old, _ = j.preflight()
    recent = online_arena.preflight()
    require(
        recent == json.loads((online_arena.ROOT / "design.json").read_text()),
        "earlier openings",
    )
    auth = json.loads((t.f.PANEL / "inputs.json").read_text())
    ops = {}
    with closing(learn.PlanesEncoder(BIN)) as enc:
        pools = learn.opening_pools(enc, BIN, learn.ALL_LANES, "L03_dev_cross_20270101")
        for k in GAMES:
            prior = {o["opening_hash"] for bank in auth.values() for o in bank[k]}
            prior.update(o["opening_hash"] for o in old["ops"][k])
            prior.update(
                learn.symmetry_orbit_key_v174(k, a)[2] for a in train[k] + test[k]
            )
            if k == t.f.LANE:
                prior.update(learn.symmetry_orbit_key_v174(k, r)[2] for r, c in ev)
            prior.update(o["opening_hash"] for o in recent["ops"][k])
            ops[k] = [
                o
                for o in pools["eval"][k] + pools["train"][k]
                if o["opening_hash"] not in prior
            ][:2]
            require(len({x["opening_hash"] for x in ops[k]}) == 2, "fresh opens")
    return dict(
        **DEV,
        binary=BINARY,
        training=raw["training"],
        protocol=PROTOCOL,
        checkpoints=ckpts,
        prior=PIN,
        ops=ops,
        previous=fingerprint(recent),
        route={
            str(seed): {m: fingerprint(binding(seed, m, ckpts)) for m in TREATMENTS}
            for seed in SEEDS
        },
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


def binding(seed, m, ckpts):
    require(m in TREATMENTS and seed in SEEDS, "invalid crossing")
    return dict(
        seed=seed,
        policy=m[0],
        value=m[1],
        O=ckpts[f"{seed}-visit.pt"],
        C=ckpts[f"{seed}-proof.pt"],
        source=digest(Path(__file__)),
    )


def mix(m, x, y):
    require(
        m in TREATMENTS and x.shape == y.shape and x.ndim == 2 and x.shape[1] > 1,
        "bad crossing",
    )
    z = (x if m[0] == "O" else y).copy()
    z[:, 0] = (x if m[1] == "O" else y)[:, 0]
    return z


class Cross:
    def __init__(self, mode, workers, lock):
        self.mode, self.workers, self.lock = mode, workers, lock
        self.lane_id, self.n, self.ch = workers[0].lane_id, workers[0].n, workers[0].ch

    def run_rows(self, rows, vectorized=True):
        with self.lock:
            x, p, g = self.workers[0].run_rows(rows, vectorized)
            y, q, h = self.workers[1].run_rows(rows, vectorized)
            return mix(self.mode, x, y), p + q, g + h


def configure(stack, k, workers, diff, lock, m, path, sha, obs, obs_sha, sock):
    from . import dev_return as r

    require(digest(path) == sha, "binding")
    worker = Cross(m, workers, lock)
    srv = stack.enter_context(
        closing(r.SocketGpuServerV13(worker, str(sock), int(sha[:16], 16), sha))
    )
    client = stack.enter_context(
        closing(
            r.PersistentServerV13(
                BIN, env={"QUARTZ173_PROD": "1", "Q170_CACHE_FAST": "1"}
            )
        )
    )
    cfg = client.send(
        dict(
            cmd="configure_prod",
            lane=k,
            gpu_spec=f"bin_io_fast_unix:{sock}",
            observer_path=str(obs),
            evaluator_path=str(path),
            require_evaluator=True,
            clear_cache=True,
        )
    )["response"]
    require(
        cfg.get("configured")
        and cfg["evaluator_sha256"] == sha
        and cfg["observer_sha256"] == obs_sha
        and cfg["weights_digest"] == int(sha[:16], 16),
        "server bindings",
    )
    return client, srv, diff


def create_workers(k, probe, nets):
    import torch
    from . import dev_return as r

    out = []
    with torch.inference_mode():
        diff = 0.0
        for m in ("visit", "proof"):
            net = nets[m]
            w = r.Worker170(net, k, probe, batch_tiers=r.DEFAULT_BATCH_TIERS_173)
            logits, value, *_ = net.reader(r.build_batch([probe]))
            direct = (
                torch.cat([value[:, None], logits.softmax(1)], dim=1)[0].cpu().numpy()
            )
            actual = w.run_rows([probe])[0][0, : len(direct)]
            delta = float(np.max(np.abs(actual - direct)))
            require(np.isfinite(delta) and delta < 1e-4, "graph")
            out.append(w)
            diff = max(delta, diff)
    return out, diff, Lock()


def run(data):
    import torch
    from . import dev_learning as learn, dev_return as r

    require(torch.cuda.is_available(), "CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    inventory = load_assets()
    with closing(learn.PlanesEncoder(BIN)) as enc, learn.rules(BIN) as replay:
        for seed in SEEDS:
            files = {m: TRAIN / f"{seed}-{m}.pt" for m in ("proof", "visit")}
            nets = {
                m: r.load_network(f, seed, data["checkpoints"][f.name])
                for m, f in files.items()
            }
            specs = {}
            for m in TREATMENTS:
                path = ROOT / f"{seed}-{m}.spec"
                spec = encode(binding(seed, m, data["checkpoints"]))
                if not path.exists():
                    path.write_text(spec)
                require(
                    path.read_text() == spec
                    and digest(path) == data["route"][str(seed)][m],
                    "route",
                )
                specs[m] = path
            for k in GAMES:
                with gzip.open(t.f.PANEL / (k + ".jsonl.gz"), "rt") as f:
                    probe = next(p for p in map(json.loads, f) if p["role"] == "eval")[
                        "games"
                    ][0]["rows"][0]
                obs = ASSETS / "observers" / f"obs_lofgo_no_{GAMES[k]}_plastic_ctm.bin"
                obs_sha = inventory["observers"][obs.name]
                workers, diff, lock = create_workers(k, probe, nets)
                for m in (
                    TREATMENTS
                    if (list(GAMES).index(k) + SEEDS.index(seed)) % 2 == 0
                    else TREATMENTS[::-1]
                ):
                    modes = {A: m, B: "OO"}
                    shas = {a: data["route"][str(seed)][u] for a, u in modes.items()}
                    with ExitStack() as st:
                        tmp = Path(
                            st.enter_context(
                                tempfile.TemporaryDirectory(prefix="online-")
                            )
                        )
                        services = {
                            a: configure(
                                st,
                                k,
                                workers,
                                diff,
                                lock,
                                u,
                                specs[u],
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
                del workers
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
