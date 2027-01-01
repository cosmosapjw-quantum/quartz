"""Score every distinct first move under one frozen opposite-reader continuation."""

from contextlib import closing
import gzip
import gc
import json
import os
from pathlib import Path
import sys
from . import future_mid as m, future_search as s
from .dev_replay import digest, require
from .paid_memgpu_audit import meter


def actions(root, wall, certified, legal):
    values = {x["actual"]["chosen_idx"] for x in root["end"].values()}
    values.update(x["response"]["chosen_idx"] for x in wall)
    if certified is not None:
        values.add(certified)
    require(values and values <= set(legal), "outside legal")
    return sorted(values)


def score(player, winner):
    require(player in (-1, 1) and winner in (-1, 0, 1), "utility")
    return (1 + player * winner) / 2


def manifest(group):
    name = group.upper() + ".json"
    if s.HOST and group.lower() in ("roots", "wall", "follow", "routed"):
        name = "CPU_" + name
    return m.REPORT / name


def read(group, model, k):
    raw = json.loads((manifest(group)).read_text())
    fn = (
        m.ROOT
        / group
        / ("cpu" if s.HOST else "v2" if group == "roots" else "measured")
        / f"{model}-{k}.jsonl"
    )
    require(
        raw["panel"] == digest(m.REPORT / "PANEL.json")
        and raw["files"][fn.name] == digest(fn),
        "data",
    )
    records = list(map(json.loads, fn.read_text().splitlines()))
    if group == "roots":
        require([r["i"] for r in records] == list(range(m.N)), "root ids")
        return records
    out = [[] for _ in range(m.N)]
    for r in records:
        out[r["i"]].append(r)
    require(
        all(
            len(z) == 2 * len(m.WALL)
            and {(r["phase"], r["mode"]) for r in z}
            == {(j, a) for j in (0, 1) for a in m.WALL}
            for z in out
        ),
        "wall ids",
    )
    return out


def batch(panel, model, k):
    roots = read("roots", model, k)
    wall = read("wall", model, k)
    cert = json.loads((m.REPORT / "COST_MID.json").read_text())["lanes"][k]
    for x, r, w, z in zip(panel[k], roots, wall, cert, strict=True):
        require(
            x["orbit"] == z["orbit"]
            and x["seed"] == z["seed"] == r["seed"]
            and x["i"] == z["i"] == r["i"]
            and all(b["seed"] == x["seed"] for b in w),
            "identity",
        )
        act = actions(r, w, z["chosen_idx"], x["legal"])
        yield x, r, w, z, act


def rollout(sess, enc, k, x, first):
    path = x["moves"] + [first]
    replies = []
    while len(replies) < 128:
        state = enc.read(k, path)
        if state["finished"]:
            return dict(
                i=x["i"], first=first, winner=state["outcome_p1"], turns=replies
            )
        seed = 100 * x["seed"] + len(replies)
        req = s.d.request(k, path, s.d.A, seed, True, "virtual")
        req["virtual_clock_blocks"] = 3
        got = s.gpu.one(sess, 1, req)
        z = got["response"]
        require(
            "error" not in z
            and z["observer_sha256"] == sess.obs_sha
            and z["evaluator_sha256"] == sess.ckpt_sha
            and z["controller_mode"] == s.d.A
            and z["clock"] == "virtual"
            and z["chosen_idx"] in state["legal"],
            str(z)[:260],
        )
        work = got["work"]
        require(
            z["gpu_blocks"] == len(work["requests"])
            and work["uniform_rows"] == 0
            and not got["skips"],
            "GPU meter",
        )
        if work["requests"]:
            meter(work)
        replies.append(
            [
                seed,
                state["player"],
                z["chosen_idx"],
                z["sims_total"],
                z["gpu_blocks"],
                work["real_rows"],
                work["slots"],
                z["next_is_terminal"],
                z["next_outcome_p1"],
            ]
        )
        path.append(z["chosen_idx"])
    raise ValueError("unterminated")


def run(dest, rank=0, count=1):
    require(0 <= rank < count <= m.N, "partition")
    import torch

    dev = s.device()
    from .worker_v13 import load_checkpoint_file
    from .dev_learning import PlanesEncoder

    torch.set_num_threads(1)
    base = Path(os.environ["BIN"])
    require(
        (s.HOST or torch.cuda.is_available())
        and digest(base) == s.BASE
        and not any(k.startswith(("Q170", "QUARTZ")) for k in os.environ),
        "environment",
    )
    inv = s.d.load_assets()
    panel = m.load()
    report = dict(
        **s.d.DEV,
        inputs={k: digest(manifest(k)) for k in ["PANEL", "ROOTS", "WALL", "COST_MID"]},
        source=digest(Path(__file__)),
        binary=digest(base),
        device=dev,
        logs={},
        rank=rank,
        count=count,
    )
    dest.mkdir()
    with closing(PlanesEncoder(s.d.BIN)) as enc:
        for model, other in zip(m.MODELS, m.MODELS[::-1], strict=True):
            checkpoint = s.d.MODELS[other]
            shared = load_checkpoint_file(s.d.ASSETS / "models" / checkpoint)
            for k in m.LANES:
                name = f"{model}-{k}.jsonl.gz"
                path = dest / name
                with (
                    closing(s.session(k, other, shared, inv, base, base)) as sess,
                    gzip.open(path, "xt") as f,
                ):
                    sess.ref_gs.worker = s.Meter(sess.ref_gs.worker)
                    games = turns = 0
                    for x, _, _, _, act in batch(panel, model, k):
                        if x["i"] % count != rank:
                            continue
                        for a in act:
                            r = rollout(sess, enc, k, x, a)
                            games += 1
                            turns += len(r["turns"])
                            f.write(s.d.encode(r) + "\n")
                    report["logs"][name] = dict(
                        model=other,
                        sha=sess.ckpt_sha,
                        observer=sess.obs_sha,
                        games=games,
                        turns=turns,
                    )
                report["logs"][name]["raw"] = digest(path)
                print(name, games, turns, flush=True)
                del sess
                gc.collect()
            del shared
    report["peak_mib"] = None if s.HOST else torch.cuda.max_memory_reserved() / 2**20
    (dest / "FOLLOW.json").write_text(json.dumps(report, indent=2) + "\n")


def merge(dest, count):
    require(0 < count <= m.N, "shard count")
    logs = {}
    for i in range(count):
        folder = dest / str(i)
        j = json.loads((folder / "FOLLOW.json").read_text())
        require(
            j["source"] == digest(Path(__file__))
            and j["rank"] == i
            and j["count"] == count,
            "run",
        )
        for name, meta in j.pop("logs").items():
            require(digest(folder / name) == meta["raw"], "row file")
            logs.setdefault(name, []).append(meta)
        j.pop("rank")
        if i == 0:
            base = j
        require(j == base, "shard drift")
    require(len(logs) == len(m.MODELS) * len(m.LANES), "coverage")
    base["logs"] = {}
    for name, rows in logs.items():
        require(
            len(rows) == count
            and all(
                all(x[k] == rows[0][k] for k in ("model", "sha", "observer"))
                for x in rows
            ),
            "mixed readers",
        )
        with (dest / name).open("xb") as f:
            for i in range(count):
                f.write((dest / str(i) / name).read_bytes())
        base["logs"][name] = dict(
            rows[0],
            raw=digest(dest / name),
            games=sum(x["games"] for x in rows),
            turns=sum(x["turns"] for x in rows),
        )
    (dest / "FOLLOW.json").write_text(json.dumps(base, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        run(Path(sys.argv[1]), *map(int, sys.argv[2:]))
